"""Main model: a transformer encoder with two classification heads.

    text -> tokenizer -> encoder -> [CLS] vector -> NOVA head       (4 classes)
                                                 -> Nutri-Score head (5 classes)

Both heads share one encoder (multi-task learning); the loss is the sum of the
two cross-entropies.

Run:  python -m labellens.models.encoder --run aug
      python -m labellens.models.encoder --run aug --limit 200     (smoke test)

The same `train()` function is called by notebooks/train_colab.ipynb.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from labellens.data.augment import apply_noise
from labellens.data.clean import normalise
from labellens.eval.metrics import NOVA_CLASSES, NUTRISCORE_CLASSES, classification_metrics
from labellens.utils import REPO_ROOT, load_config, write_result

TASK_CLASSES = {"nova": NOVA_CLASSES, "nutriscore": NUTRISCORE_CLASSES}
TASK_COLUMNS = {"nova": "nova_group", "nutriscore": "nutriscore_grade"}


# --- model -----------------------------------------------------------------


class TwoHeadClassifier(nn.Module):
    """Pretrained encoder + one linear head per task."""

    def __init__(self, backbone: nn.Module, hidden_size: int, tasks: list[str], dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.tasks = list(tasks)
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({t: nn.Linear(hidden_size, len(TASK_CLASSES[t])) for t in self.tasks})

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # The first token ([CLS] / <s>) summarises the sequence.
        pooled = self.dropout(hidden[:, 0])
        return {t: head(pooled) for t, head in self.heads.items()}


def freeze_embeddings(model: "TwoHeadClassifier") -> int:
    """Stop training the token-embedding table; returns how many parameters that is.

    Why this exists: AdamW keeps 3 extra numbers per trainable parameter (gradient
    and two moment estimates). xlm-roberta-base has a 250k-word vocabulary, so its
    embedding table is 192M of 278M parameters and training all of it needs more
    than 4 GB before any activations. Freezing the table makes it fit.
    """
    table = model.backbone.get_input_embeddings()
    for p in table.parameters():
        p.requires_grad = False
    return sum(p.numel() for p in table.parameters())


def build_model(model_name: str, tasks: list[str], pretrained: bool = True) -> TwoHeadClassifier:
    config = AutoConfig.from_pretrained(model_name)
    backbone = AutoModel.from_pretrained(model_name) if pretrained else AutoModel.from_config(config)
    # The published deberta-v3-small weights are stored in half precision (fp16)
    # and recent transformers versions keep that dtype on load. Training needs
    # float32 master weights; mixed precision then casts to fp16 only inside
    # autocast. Without this, GradScaler fails with "unscale FP16 gradients".
    backbone = backbone.float()
    return TwoHeadClassifier(backbone, config.hidden_size, tasks)


# --- data ------------------------------------------------------------------


class IngredientDataset(Dataset):
    """Yields (text, labels). With augment_prob > 0, a string is OCR-noised with
    that probability each time it is drawn, so every epoch sees different noise.
    Noise goes on the RAW text and the normaliser runs afterwards, exactly as in
    production (photo -> OCR -> normalise -> model)."""

    def __init__(self, df, tasks: list[str], augment_prob: float = 0.0, seed: int = 0):
        self.text = df["text"].tolist()
        self.text_raw = df["text_raw"].tolist()
        self.labels = {
            t: np.array([TASK_CLASSES[t].index(v) for v in df[TASK_COLUMNS[t]]], dtype=np.int64) for t in tasks
        }
        self.augment_prob = augment_prob
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.text)

    def __getitem__(self, i: int):
        text = self.text[i]
        if self.augment_prob > 0 and self.rng.random() < self.augment_prob:
            text = normalise(apply_noise(self.text_raw[i], self.rng))
        return text, {t: int(y[i]) for t, y in self.labels.items()}


def make_collate(tokenizer, max_length: int):
    """Tokenise a batch and pad it to its own longest item (dynamic padding):
    short batches stay short, which is much faster than always padding to 256."""

    def collate(batch):
        texts, labels = zip(*batch)
        enc = tokenizer(list(texts), truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        y = {t: torch.tensor([lab[t] for lab in labels]) for t in labels[0]}
        return enc["input_ids"], enc["attention_mask"], y

    return collate


class TokenBudgetBatchSampler(torch.utils.data.Sampler):
    """Batches of similar-length texts, capped by padded size.

    Why: memory per batch grows with  batch_size x longest_item. On a 4 GB GPU,
    16 x 256 tokens does not fit, but most labels are ~60 tokens. So:
      * group texts of similar length (little padding wasted), and
      * close a batch when  items x longest_item  would exceed `max_tokens`
        (or at `batch_size` items).
    Short labels train 16 at a time; long ones in smaller batches.

    Randomness is kept: indices are shuffled, cut into chunks of 50 batches,
    sorted by length only inside each chunk, and the batch order is shuffled.
    """

    def __init__(self, lengths, batch_size: int, max_tokens: int, seed: int, chunk_batches: int = 50):
        self.lengths = np.asarray(lengths)
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.seed = seed
        self.chunk = batch_size * chunk_batches
        self.set_epoch(1)

    def set_epoch(self, epoch: int) -> None:
        rng = np.random.default_rng(self.seed + epoch)
        order = rng.permutation(len(self.lengths))
        batches = []
        for start in range(0, len(order), self.chunk):
            chunk = order[start:start + self.chunk]
            chunk = chunk[np.argsort(-self.lengths[chunk], kind="stable")]  # longest first
            current, longest = [], 0
            for i in chunk:
                new_longest = max(longest, int(self.lengths[i]))
                full = len(current) == self.batch_size or (len(current) + 1) * new_longest > self.max_tokens
                if current and full:
                    batches.append(current)
                    current, new_longest = [], int(self.lengths[i])
                current.append(int(i))
                longest = new_longest
            if current:
                batches.append(current)
        self.batches = [batches[j] for j in rng.permutation(len(batches))]

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


def token_lengths(tokenizer, texts: list[str], max_length: int, chunk: int = 20_000) -> np.ndarray:
    """Number of tokens per text (after truncation)."""
    out = []
    for start in range(0, len(texts), chunk):
        enc = tokenizer(texts[start:start + chunk], truncation=True, max_length=max_length)
        out.extend(len(ids) for ids in enc["input_ids"])
    return np.array(out)


def class_weights(labels: np.ndarray, n_classes: int, power: float) -> torch.Tensor:
    """Loss weight per class = (1 / frequency) ^ power, scaled to average 1.

    power = 1 is full inverse-frequency weighting; with NOVA 2 at 0.3% of the data
    that would weight it ~250x and make training unstable. power = 0.5 (square
    root) lifts rare classes without letting them dominate.
    """
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    weights = (1.0 / np.maximum(counts, 1.0)) ** power
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


# --- inference -------------------------------------------------------------


@torch.no_grad()
def predict_logits(model, tokenizer, texts: list[str], max_length: int, batch_size: int, device, amp: bool) -> dict:
    """Logits for a list of texts, as numpy arrays keyed by task."""
    model.eval()
    # Sort by length so each batch pads little; restore the order afterwards.
    order = np.argsort([len(t) for t in texts])
    out = {t: [] for t in model.tasks}
    for start in range(0, len(texts), batch_size):
        idx = order[start:start + batch_size]
        enc = tokenizer([texts[i] for i in idx], truncation=True, max_length=max_length,
                        padding=True, return_tensors="pt").to(device)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = model(enc["input_ids"], enc["attention_mask"])
        for t in model.tasks:
            out[t].append(logits[t].float().cpu().numpy())
    inverse = np.argsort(order)
    return {t: np.concatenate(v)[inverse] for t, v in out.items()}


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class EncoderPredictor:
    """Wraps a trained checkpoint behind the project-wide model interface
    (predict / predict_proba), so run_eval treats it like any baseline."""

    def __init__(self, model, tokenizer, cfg: dict, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.name = f"M1 encoder ({cfg['model']}, run '{cfg.get('run', '?')}')"

    @classmethod
    def load(cls, directory: str | Path, device=None) -> "EncoderPredictor":
        directory = Path(directory)
        cfg = json.loads((directory / "train_config.json").read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(directory)
        # Architecture from the saved config (no download), then our weights.
        # .float(): the saved config remembers the hub checkpoint's fp16 dtype
        # (see build_model); our saved weights are float32.
        backbone = AutoModel.from_config(AutoConfig.from_pretrained(directory)).float()
        model = TwoHeadClassifier(backbone, backbone.config.hidden_size, cfg["tasks"])
        model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu"))
        return cls(model, tokenizer, cfg, device)

    def predict_proba(self, texts) -> dict:
        logits = predict_logits(self.model, self.tokenizer, list(texts), self.cfg["max_length"],
                                self.cfg["eval_batch_size"], self.device, self.cfg["amp"])
        return {t: softmax(logits[t]) if t in logits else None for t in TASK_CLASSES}

    def predict(self, texts) -> dict:
        proba = self.predict_proba(texts)
        return {
            t: None if p is None else np.asarray(TASK_CLASSES[t])[p.argmax(axis=1)]
            for t, p in proba.items()
        }


def save_checkpoint(model: TwoHeadClassifier, tokenizer, cfg: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), directory / "model.pt")
    model.backbone.config.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    (directory / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


# --- training --------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def validate(model, tokenizer, df, cfg: dict, device) -> dict:
    logits = predict_logits(model, tokenizer, df["text"].tolist(), cfg["max_length"],
                            cfg["eval_batch_size"], device, cfg["amp"])
    scores = {}
    for t in model.tasks:
        pred = np.asarray(TASK_CLASSES[t])[logits[t].argmax(axis=1)]
        scores[f"{t}_macro_f1"] = classification_metrics(df[TASK_COLUMNS[t]].to_numpy(), pred, TASK_CLASSES[t])["macro_f1"]
    # Model selection uses the mean over the tasks being trained.
    scores["mean_macro_f1"] = float(np.mean([scores[f"{t}_macro_f1"] for t in model.tasks]))
    return scores


def train_one_epoch(model, loader, optimizer, scheduler, scaler, loss_fns, cfg, device, epoch, log,
                    start_step: int = 0, running: float = 0.0, on_step=None) -> float:
    """One pass over `loader`. Returns the mean training loss.

    start_step / running: when resuming mid-epoch, `loader` holds only the
    batches not yet seen; these carry on the step count and the loss sum.
    on_step(step, running): called after every step (used to save resume state).
    """
    model.train()
    use_amp = cfg["amp"] and device.type == "cuda"
    accum = cfg["grad_accum"]
    start = time.time()
    total = start_step + len(loader)
    optimizer.zero_grad(set_to_none=True)
    for step, (input_ids, attention_mask, labels) in enumerate(loader, start=start_step + 1):
        input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(input_ids, attention_mask)
        # Loss in full precision (float32): cheap, and avoids fp16 overflow.
        loss = sum(loss_fns[t](logits[t].float(), labels[t].to(device)) for t in model.tasks)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at epoch {epoch} step {step}; try amp: false")
        scaler.scale(loss / accum).backward()
        if step % accum == 0 or step == total:
            scaler.unscale_(optimizer)  # so clipping sees the true gradient size
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
        running += loss.item()
        if step % cfg["log_every"] == 0 or step == total:
            mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0
            rate = (step - start_step) / (time.time() - start)
            log(f"epoch {epoch} step {step}/{total} loss {running / step:.4f} "
                f"{rate:.1f} it/s peak GPU {mem:.0f} MiB")
        if on_step is not None:
            on_step(step, running)
    return running / max(total, 1)


def resolve_run_config(run: str, config_file: str = "train_deberta.yaml") -> dict:
    raw = load_config(config_file)
    if run not in raw["runs"]:
        raise KeyError(f"run '{run}' not in {config_file}; choose from {list(raw['runs'])}")
    return {**raw["defaults"], **(raw["runs"][run] or {}), "run": run}


def train(run: str, limit: int | None = None, out_root: Path | None = None, epochs: int | None = None,
          resume: bool = False, save_every_steps: int | None = None) -> dict:
    """Train one configured run, evaluate it, and write results/encoder_<run>.json.

    The full training state is saved to <out_dir>/resume.pt every
    `save_every_steps` steps and after every epoch. If the process dies (laptop
    sleeps, power cut), `resume=True` continues from the last save instead of
    starting again.
    """
    # Imported here: run_eval imports this module's siblings, and this keeps
    # `import labellens.models.encoder` light for the API.
    from labellens.eval.run_eval import evaluate, load_eval_sets, load_split, robustness_summary

    cfg = resolve_run_config(run)
    if epochs:
        cfg["epochs"] = epochs
    if save_every_steps:
        cfg["save_every_steps"] = save_every_steps
    data_cfg = load_config("data.yaml")
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    suffix = "_smoke" if limit else ""
    out_dir = (out_root or REPO_ROOT / "models") / f"encoder_{run}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"

    def log(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(f"run={run} device={device} " + (torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"))
    log(f"config: {cfg}")

    train_df = load_split(data_cfg, "train", limit)
    val_df = load_split(data_cfg, "val", limit)
    tasks = cfg["tasks"]

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    model = build_model(cfg["model"], tasks).to(device)
    if cfg["freeze_embeddings"]:
        log(f"froze {freeze_embeddings(model) / 1e6:.0f}M embedding parameters")
    dataset = IngredientDataset(train_df, tasks, cfg["augment_prob"], cfg["seed"])
    loss_fns = {
        t: nn.CrossEntropyLoss(
            weight=class_weights(dataset.labels[t], len(TASK_CLASSES[t]), cfg["class_weight_power"]).to(device)
        )
        for t in tasks
    }
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scaler = torch.amp.GradScaler(enabled=cfg["amp"] and device.type == "cuda")

    # Token counts drive the batching. OCR noise usually makes a text longer in
    # tokens (broken words split into more pieces), so augmented runs add a margin.
    lengths = token_lengths(tokenizer, dataset.text, cfg["max_length"])
    if cfg["augment_prob"] > 0:
        lengths = np.minimum(np.ceil(lengths * cfg["augment_length_margin"]), cfg["max_length"]).astype(int)
    log(f"token lengths: median {int(np.median(lengths))}, 95th pct {int(np.percentile(lengths, 95))}, "
        f"at max_length {float(np.mean(lengths >= cfg['max_length'])):.3f}")

    def make_scheduler(epochs_left: int):
        # The learning-rate schedule is sized from the epoch-1 batch count
        # (later epochs differ by a few batches; that does not matter).
        first = TokenBudgetBatchSampler(lengths, cfg["batch_size"], cfg["max_tokens_per_batch"], cfg["seed"])
        total_steps = epochs_left * (len(first) // cfg["grad_accum"] + 1)
        return get_linear_schedule_with_warmup(optimizer, int(cfg["warmup_ratio"] * total_steps), total_steps)

    history, best = [], -1.0
    epoch, start_step, running = 1, 0, 0.0
    elapsed_before, resumed_from = 0.0, []
    scheduler = make_scheduler(cfg["epochs"])
    resume_path = out_dir / "resume.pt"

    if resume and resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        # Batch settings may have been changed by an out-of-memory retry.
        for key in ("batch_size", "max_tokens_per_batch", "grad_accum"):
            cfg[key] = state["batch_cfg"][key]
        scheduler = make_scheduler(state["scheduler_epochs"])
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        dataset.rng.setstate(state["augment_rng"])
        history, best = state["history"], state["best"]
        epoch, start_step, running = state["epoch"], state["step"], state["running"]
        elapsed_before, resumed_from = state["elapsed"], state["resumed_from"] + [{"epoch": epoch, "step": start_step}]
        log(f"RESUMED from {resume_path}: epoch {epoch}, step {start_step}")
    elif resume:
        log("--resume given but no resume.pt found; starting from scratch")

    started = time.time()
    scheduler_epochs = cfg["epochs"]

    def save_state(at_epoch: int, at_step: int, running_loss: float) -> None:
        """Everything needed to continue exactly where we are. Written to a temp
        file first so a crash mid-write cannot corrupt the previous save."""
        tmp = out_dir / "resume.tmp"
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "augment_rng": dataset.rng.getstate(),
            "epoch": at_epoch, "step": at_step, "running": running_loss,
            "history": history, "best": best,
            "elapsed": elapsed_before + time.time() - started,
            "resumed_from": resumed_from,
            "scheduler_epochs": scheduler_epochs,
            "batch_cfg": {k: cfg[k] for k in ("batch_size", "max_tokens_per_batch", "grad_accum")},
        }, tmp)
        tmp.replace(resume_path)

    while epoch <= cfg["epochs"]:
        sampler = TokenBudgetBatchSampler(lengths, cfg["batch_size"], cfg["max_tokens_per_batch"], cfg["seed"])
        sampler.set_epoch(epoch)
        # The batch order for an epoch is fixed by the seed, so after a resume
        # we can drop exactly the batches that were already trained on.
        sampler.batches = sampler.batches[start_step:]
        loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=make_collate(tokenizer, cfg["max_length"]))

        def on_step(step: int, running_loss: float, _epoch: int = epoch) -> None:
            # Only at a step where the optimiser has just stepped (no half-
            # accumulated gradients to lose).
            if step % cfg["save_every_steps"] == 0 and step % cfg["grad_accum"] == 0:
                save_state(_epoch, step, running_loss)

        try:
            loss = train_one_epoch(model, loader, optimizer, scheduler, scaler, loss_fns, cfg, device, epoch, log,
                                   start_step=start_step, running=running, on_step=on_step)
        except torch.cuda.OutOfMemoryError:
            # Out of GPU memory: halve the batch, double accumulation (same
            # effective batch size) and redo this epoch.
            if cfg["batch_size"] == 1:
                raise
            torch.cuda.empty_cache()
            cfg["batch_size"] //= 2
            cfg["max_tokens_per_batch"] //= 2
            cfg["grad_accum"] *= 2
            scheduler_epochs = cfg["epochs"] - epoch + 1
            scheduler = make_scheduler(scheduler_epochs)
            start_step, running = 0, 0.0
            log(f"OUT OF MEMORY -> batch_size={cfg['batch_size']} grad_accum={cfg['grad_accum']}; redoing epoch {epoch}")
            continue

        scores = validate(model, tokenizer, val_df, cfg, device)
        peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0
        history.append({"epoch": epoch, "train_loss": loss, **scores, "peak_gpu_mib": round(peak)})
        log(f"epoch {epoch} done: train_loss {loss:.4f} val {scores}")
        if scores["mean_macro_f1"] > best:  # keep the best epoch by validation score
            best = scores["mean_macro_f1"]
            save_checkpoint(model, tokenizer, cfg, out_dir)
            log(f"saved best checkpoint to {out_dir}")
        epoch += 1
        start_step, running = 0, 0.0
        save_state(epoch, 0, 0.0)  # a resume now starts at the next epoch
    train_seconds = elapsed_before + time.time() - started
    resume_path.unlink(missing_ok=True)  # finished: the 1.7 GB resume file is no longer needed

    # Final evaluation with the best checkpoint, on the same three test
    # conditions as the baselines.
    predictor = EncoderPredictor.load(out_dir, device)
    sets, eval_info = load_eval_sets(data_cfg, limit)
    per_set = evaluate(predictor, sets)
    result = {
        "run": run,
        "limit": limit,
        "name": predictor.name,
        "train_rows": int(len(train_df)),
        "train_seconds": round(train_seconds, 1),
        # Points where an interrupted run was continued (empty = ran straight through).
        "resumed_from": resumed_from,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "peak_gpu_mib": max((h["peak_gpu_mib"] for h in history), default=0),
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "history": history,
        "best_val_mean_macro_f1": best,
        "eval": eval_info,
        "robustness": robustness_summary(per_set),
        "sets": per_set,
    }
    path = write_result(f"encoder_{run}{suffix}.json", result, config={"train": cfg, "data": data_cfg})
    for name, r in per_set.items():
        nova = f"{r['nova']['macro_f1']:.3f}" if r["nova"] else "n/a"
        ns = f"{r['nutriscore']['macro_f1']:.3f}" if r["nutriscore"] else "n/a"
        log(f"TEST {name:6s} NOVA macro-F1 {nova}  Nutri-Score macro-F1 {ns}")
    log(f"wrote {path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", required=True, help="a key under `runs` in configs/train_deberta.yaml")
    parser.add_argument("--limit", type=int, default=None, help="rows per split, for a smoke test")
    parser.add_argument("--epochs", type=int, default=None, help="override the configured epochs")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted run from its last saved state")
    parser.add_argument("--save-every", type=int, default=None, help="override save_every_steps")
    args = parser.parse_args()
    train(args.run, args.limit, epochs=args.epochs, resume=args.resume, save_every_steps=args.save_every)


if __name__ == "__main__":
    main()
