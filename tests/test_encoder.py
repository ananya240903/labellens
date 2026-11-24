"""Encoder tests. They use a tiny randomly-initialised DeBERTa-v2 and a toy
tokenizer built in memory, so they need no download and run on CPU in seconds."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import DebertaV2Config, DebertaV2Model, PreTrainedTokenizerFast  # noqa: E402

from labellens.models import encoder as E  # noqa: E402

WORDS = ["sugar", "palm", "oil", "emulsifier", "flavouring", "wheat", "flour", "water", "yeast", "salt",
         "milk", "e322", "colour", "rice", "citric", "acid", "potato", "cocoa"]


@pytest.fixture(scope="module")
def tokenizer():
    vocab = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", ",", "(", ")"] + WORDS)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    # Put [CLS] first, as real encoders do; the model pools that position.
    # (Must be set before wrapping: the wrapper copies the tokenizer.)
    from tokenizers.processors import TemplateProcessing
    tok.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]",
                                   cls_token="[CLS]", sep_token="[SEP]")


def tiny_model(tasks=("nova", "nutriscore"), seed=0):
    torch.manual_seed(seed)
    config = DebertaV2Config(
        vocab_size=40, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
        relative_attention=True, position_buckets=16, pos_att_type=["p2c", "c2p"], norm_rel_ebd="layer_norm",
        share_att_key=True, max_relative_positions=-1, position_biased_input=False,
    )
    return E.TwoHeadClassifier(DebertaV2Model(config), 32, list(tasks), dropout=0.0)


def toy_frame(n=64):
    junk, plain = "sugar , palm oil , emulsifier ( e322 ) , flavouring", "wheat flour , water , yeast , salt"
    rows = [(junk, 4, "e") if i % 2 else (plain, 3, "a") for i in range(n)]
    df = pd.DataFrame(rows, columns=["text", "nova_group", "nutriscore_grade"])
    df["text_raw"] = df["text"].str.upper()
    return df


def test_class_weights_favour_rare_classes_and_average_one():
    labels = np.array([0] * 900 + [1] * 90 + [2] * 10)
    w = E.class_weights(labels, 3, power=0.5)
    assert w[2] > w[1] > w[0]
    assert float(w.mean()) == pytest.approx(1.0)
    assert float(w[2] / w[0]) == pytest.approx((900 / 10) ** 0.5, rel=1e-4)
    assert torch.allclose(E.class_weights(labels, 3, power=0.0), torch.ones(3))


def test_dataset_labels_and_augmentation_switch():
    df = toy_frame(8)
    clean = E.IngredientDataset(df, ["nova", "nutriscore"], augment_prob=0.0)
    text, labels = clean[1]
    assert text == df.text[1]
    assert labels == {"nova": 3, "nutriscore": 4}   # class INDEX: NOVA 4 -> 3, grade e -> 4
    noisy = E.IngredientDataset(df, ["nova"], augment_prob=1.0, seed=3)
    assert any(noisy[i][0] != df.text[i] for i in range(8))
    assert set(noisy[0][1]) == {"nova"}


def test_forward_shapes(tokenizer):
    model = tiny_model()
    ids, mask, y = E.make_collate(tokenizer, 16)([("sugar , salt", {"nova": 0}), ("water", {"nova": 1})])
    out = model(ids, mask)
    assert out["nova"].shape == (2, 4) and out["nutriscore"].shape == (2, 5)
    assert ids.shape == mask.shape and ids.shape[0] == 2
    assert y["nova"].tolist() == [0, 1]


def test_truncation_to_max_length(tokenizer):
    ids, _, _ = E.make_collate(tokenizer, 8)([("sugar , " * 50, {"nova": 0})])
    assert ids.shape[1] == 8


def test_a_few_steps_learn_a_separable_problem(tokenizer):
    df = toy_frame()
    model = tiny_model()
    cfg = {"amp": False, "grad_accum": 1, "max_grad_norm": 1.0, "log_every": 1000,
           "max_length": 16, "eval_batch_size": 32}
    data = E.IngredientDataset(df, model.tasks)
    loader = torch.utils.data.DataLoader(data, batch_size=8, shuffle=True, collate_fn=E.make_collate(tokenizer, 16))
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    scaler = torch.amp.GradScaler(enabled=False)
    loss_fns = {t: torch.nn.CrossEntropyLoss() for t in model.tasks}
    device = torch.device("cpu")
    losses = [E.train_one_epoch(model, loader, opt, sched, scaler, loss_fns, cfg, device, e, lambda m: None)
              for e in range(1, 7)]
    assert losses[-1] < losses[0] * 0.5
    scores = E.validate(model, tokenizer, df, cfg, device)
    assert scores["nova_macro_f1"] == pytest.approx(0.5)   # 2 of 4 classes present, both right
    assert set(scores) == {"nova_macro_f1", "nutriscore_macro_f1", "mean_macro_f1"}


def test_predict_logits_keeps_input_order(tokenizer):
    model = tiny_model()
    texts = ["sugar", "wheat flour , water , yeast , salt , rice , milk", "palm oil", "water , salt"]
    device = torch.device("cpu")
    batched = E.predict_logits(model, tokenizer, texts, 16, 4, device, amp=False)
    one_by_one = np.concatenate(
        [E.predict_logits(model, tokenizer, [t], 16, 1, device, amp=False)["nova"] for t in texts])
    assert np.allclose(batched["nova"], one_by_one, atol=1e-5)


def test_checkpoint_round_trip_and_predictor_interface(tokenizer, tmp_path):
    model = tiny_model(tasks=("nova",))
    cfg = {"model": "tiny", "run": "t", "tasks": ["nova"], "max_length": 16, "eval_batch_size": 4, "amp": False}
    E.save_checkpoint(model, tokenizer, cfg, tmp_path)
    loaded = E.EncoderPredictor.load(tmp_path, device=torch.device("cpu"))
    texts = ["sugar , palm oil", "water"]
    before = E.predict_logits(model, tokenizer, texts, 16, 4, torch.device("cpu"), False)["nova"]
    proba = loaded.predict_proba(texts)
    assert np.allclose(E.softmax(before), proba["nova"], atol=1e-6)
    assert np.allclose(proba["nova"].sum(axis=1), 1.0, atol=1e-6)
    pred = loaded.predict(texts)
    assert pred["nutriscore"] is None            # single-task model
    assert set(pred["nova"]) <= {1, 2, 3, 4}


def test_onnx_export_matches_pytorch(tokenizer, tmp_path):
    pytest.importorskip("onnxruntime")
    from labellens.models.export_onnx import export, parity

    model = tiny_model()
    path = export(model, tokenizer, tmp_path / "model.onnx", max_length=16)
    # Different batch size and lengths than the export sample: checks dynamic axes.
    texts = ["sugar", "wheat flour , water , yeast , salt , milk , rice , cocoa", "palm oil , salt", "water",
             "potato , salt , colour", "milk"]
    report = parity(model, tokenizer, path, texts, max_length=16)
    for task in ("nova", "nutriscore"):
        assert report[task]["max_abs_diff"] < 1e-4
        assert report[task]["same_predictions"]


def test_token_budget_sampler_covers_every_item_once_within_budget():
    rng = np.random.default_rng(0)
    lengths = np.clip(rng.lognormal(4.1, 0.6, 1000).astype(int), 5, 256)
    sampler = E.TokenBudgetBatchSampler(lengths, batch_size=16, max_tokens=2048, seed=1)
    seen = [i for batch in sampler for i in batch]
    assert sorted(seen) == list(range(1000))                      # each item exactly once
    for batch in sampler:
        assert len(batch) <= 16
        assert len(batch) * lengths[batch].max() <= 2048          # padded size within budget
    assert len(sampler) == len(list(sampler))
    # A 256-token item can share a batch with at most 7 others.
    longest = max(sampler.batches, key=lambda b: lengths[b].max())
    assert len(longest) <= 2048 // lengths[longest].max()


def test_token_budget_sampler_reshuffles_each_epoch_but_is_reproducible():
    lengths = np.arange(5, 205)
    a = E.TokenBudgetBatchSampler(lengths, 16, 2048, seed=1)
    b = E.TokenBudgetBatchSampler(lengths, 16, 2048, seed=1)
    assert a.batches == b.batches
    a.set_epoch(2)
    assert a.batches != b.batches


def test_freeze_embeddings_removes_them_from_training():
    model = tiny_model()
    frozen = E.freeze_embeddings(model)
    assert frozen == 40 * 32                                       # vocab x hidden
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == sum(p.numel() for p in model.parameters()) - frozen


def test_token_lengths(tokenizer):
    n = E.token_lengths(tokenizer, ["sugar", "sugar , salt , water", "sugar , " * 50], max_length=8)
    assert n.tolist() == [3, 7, 8]                                 # +2 for [CLS] and [SEP]; truncated at 8


def test_run_configs_resolve():
    aug = E.resolve_run_config("aug")
    assert aug["augment_prob"] == 0.5 and aug["tasks"] == ["nova", "nutriscore"]
    assert E.resolve_run_config("noaug")["augment_prob"] == 0.0
    assert E.resolve_run_config("nova_only")["tasks"] == ["nova"]
    xlmr = E.resolve_run_config("xlmr")
    assert xlmr["batch_size"] * xlmr["grad_accum"] == aug["batch_size"] * aug["grad_accum"]
    with pytest.raises(KeyError):
        E.resolve_run_config("nope")
