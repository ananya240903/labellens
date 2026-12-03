"""B3: zero-shot LLM baseline - "why not just ask an LLM?"

The LLM gets the ingredient list and a description of NOVA and Nutri-Score,
with no training and no examples (zero-shot), and must answer in JSON. It is
scored on a fixed 500-product subset of the test split, next to the encoder
and the baselines on exactly the same products, on clean and OCR-noised text.

Provider-neutral: the model and server come from environment variables, and
a provider is any class with  complete(system, user) -> str.  Only Ollama
(open-source models run locally, free) is implemented; adding a hosted API
means adding one class to PROVIDERS.

    LABELLENS_LLM_PROVIDER   default "ollama"
    LABELLENS_LLM_MODEL      default "qwen3:4b"
    OLLAMA_HOST              default "http://localhost:11434"

Every answer is cached on disk (data/llm_cache/), keyed by model, prompt and
text, so a re-run - or a crash half-way - never calls the model twice for the
same question.

Run:  python -m labellens.models.llm_zero_shot
      python -m labellens.models.llm_zero_shot --limit 20       (smoke test)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from labellens.eval.metrics import NOVA_CLASSES, NUTRISCORE_CLASSES
from labellens.utils import REPO_ROOT

PROMPT_VERSION = "v2"  # bump when either prompt changes; part of the cache key

SYSTEM_PROMPT = """You classify packaged foods from their ingredient list.

1. NOVA group (how processed the food is), following Monteiro et al. 2019:
   1 = unprocessed or minimally processed: one food or a few whole foods, nothing added
       (milk, rice, plain nuts, frozen vegetables, plain flour).
   2 = processed culinary ingredient: a substance extracted from a food and used for
       cooking (oil, butter, sugar, salt, honey).
   3 = processed food: a group 1 food with salt, sugar or oil added, or canned, cured,
       fermented or smoked; usually 2-5 ingredients (cheese, bread, salted nuts, pickles).
   4 = ultra-processed: contains any ingredient not used in home cooking - flavourings,
       colours, emulsifiers, sweeteners, thickeners, flavour enhancers, glazing agents,
       maltodextrin, glucose or fructose syrup, invert sugar, hydrogenated or
       interesterified oil, protein isolates, modified starch.
   Preservatives, acids, antioxidants and added vitamins alone do not make a food group 4.

2. Nutri-Score grade (a = healthiest ... e = least healthy). It is normally computed
   from the nutrition table, which you do not have; estimate it from the ingredients,
   their order (ingredients are listed by weight) and any percentages given.

The text may contain OCR errors. Answer with JSON only."""

# The JSON schema the answer must follow. Ollama enforces it during decoding
# ("structured outputs"), so the reply always parses.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "nova": {"type": "integer", "enum": NOVA_CLASSES},
        "nutriscore": {"type": "string", "enum": NUTRISCORE_CLASSES},
    },
    "required": ["nova", "nutriscore"],
}


def user_prompt(ingredients: str) -> str:
    # No example values here ("nova": 1-4 ...): small models copy the first value
    # they see (v1 did this). The JSON schema already fixes the format.
    return f"Ingredients: {ingredients}\n\nClassify this product: NOVA group and Nutri-Score grade."


# --- providers --------------------------------------------------------------


class OllamaProvider:
    """Open-source models served locally by Ollama (https://ollama.com).
    Uses its HTTP API directly with urllib, so no extra Python package is needed."""

    name = "ollama"

    def __init__(self, model: str, host: str | None = None, think: bool = False, timeout: float = 300,
                 num_ctx: int | None = None):
        self.model = model
        # Context window in tokens. Ollama's default (4096) reserves enough memory
        # that qwen3:4b no longer fits a 4 GB GPU and a third of it runs on the CPU.
        # Prompts here are ~500 tokens (median), so 2048 is enough; prompt length is
        # recorded per answer so any list that came close to the limit is counted.
        self.num_ctx = num_ctx or int(os.environ.get("LABELLENS_LLM_NUM_CTX", "2048"))
        self.last_prompt_tokens: int | None = None
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        # Qwen3 can "think" before answering. Off by default: on a 4 GB laptop GPU
        # it makes each answer ~10x slower; recorded in the results either way.
        self.think = think
        self.timeout = timeout

    def complete(self, system: str, user: str, schema: dict | None = None, max_tokens: int | None = None) -> str:
        """schema / max_tokens default to the zero-shot classifier's; the
        "Ask about this label" feature (labellens.api.ask) passes its own."""
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "format": schema or ANSWER_SCHEMA,
            "think": self.think,
            "stream": False,
            # Greedy decoding and a fixed seed: the same question gets the same answer.
            "options": {"temperature": 0, "seed": 42,
                        "num_predict": max_tokens or (64 if not self.think else 2048),
                        "num_ctx": self.num_ctx},
        }
        request = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            reply = json.loads(response.read())
        self.last_prompt_tokens = reply.get("prompt_eval_count")
        return reply["message"]["content"]

    def available(self, timeout: float = 2) -> bool:
        """Is the server up and the model downloaded? Quick, for health checks."""
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=timeout) as r:
                names = {m.get("name") for m in json.loads(r.read()).get("models", [])}
        except (urllib.error.URLError, OSError, ValueError):
            return False
        return self.model in names or f"{self.model}:latest" in names

    def describe(self) -> dict:
        info = {"provider": self.name, "model": self.model, "think": self.think, "num_ctx": self.num_ctx}
        try:
            with urllib.request.urlopen(urllib.request.Request(
                    f"{self.host}/api/show", data=json.dumps({"model": self.model}).encode("utf-8"),
                    headers={"Content-Type": "application/json"}), timeout=30) as r:
                details = json.loads(r.read()).get("details", {})
            info.update({k: details.get(k) for k in ("parameter_size", "quantization_level", "family")})
        except (urllib.error.URLError, OSError):
            pass
        with urllib.request.urlopen(f"{self.host}/api/version", timeout=30) as r:
            info["server_version"] = json.loads(r.read()).get("version")
        return info


PROVIDERS = {"ollama": OllamaProvider}


def provider_from_env(think: bool = False):
    name = os.environ.get("LABELLENS_LLM_PROVIDER", "ollama")
    model = os.environ.get("LABELLENS_LLM_MODEL", "qwen3:4b")
    if name not in PROVIDERS:
        raise SystemExit(f"Unknown LABELLENS_LLM_PROVIDER '{name}'; available: {sorted(PROVIDERS)}")
    return PROVIDERS[name](model, think=think)


# --- the baseline as a model ------------------------------------------------


def parse_answer(text: str) -> tuple[int | None, str | None]:
    """JSON reply -> (nova, nutriscore); None for anything missing or invalid."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None, None
    nova = data.get("nova") if isinstance(data, dict) else None
    grade = data.get("nutriscore") if isinstance(data, dict) else None
    nova = int(nova) if isinstance(nova, (int, str)) and str(nova).strip() in {"1", "2", "3", "4"} else None
    grade = grade.strip().lower() if isinstance(grade, str) and grade.strip().lower() in NUTRISCORE_CLASSES else None
    return nova, grade


class LlmZeroShot:
    """predict(texts) like every other model. Unparseable answers come back as
    None; the evaluation counts them as wrong."""

    def __init__(self, provider, cache_dir: Path | None = None):
        self.provider = provider
        self.name = f"B3 zero-shot LLM ({provider.name}: {provider.model}, think={provider.think})"
        slug = f"{provider.name}_{provider.model}_think{int(provider.think)}".replace(":", "-").replace("/", "-")
        self.cache_dir = (cache_dir or REPO_ROOT / "data" / "llm_cache") / slug
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.calls = 0             # requests actually sent (not served from cache)
        self.call_seconds: list[float] = []
        self.prompt_tokens: list[int] = []  # per answer, when the provider reports it

    def _key(self, text: str) -> str:
        prompt = f"{PROMPT_VERSION}\n{SYSTEM_PROMPT}\n{user_prompt(text)}"
        return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:24]

    def answer(self, text: str) -> dict:
        path = self.cache_dir / f"{self._key(text)}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        start = time.perf_counter()
        try:
            raw, error = self.provider.complete(SYSTEM_PROMPT, user_prompt(text)), None
        except (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError) as e:
            raw, error = None, f"{type(e).__name__}: {e}"
        seconds = time.perf_counter() - start
        record = {"raw": raw, "error": error, "seconds": round(seconds, 3),
                  "prompt_tokens": getattr(self.provider, "last_prompt_tokens", None)}
        if error is None:  # do not cache failures: a re-run should retry them
            path.write_text(json.dumps(record), encoding="utf-8")
        self.calls += 1
        self.call_seconds.append(seconds)
        return record

    def predict(self, texts, progress_every: int = 50) -> dict:
        nova, grades, errors = [], [], 0
        for i, text in enumerate(texts, 1):
            record = self.answer(text)
            n, g = parse_answer(record["raw"]) if record["raw"] else (None, None)
            errors += record["error"] is not None
            if record.get("prompt_tokens"):
                self.prompt_tokens.append(record["prompt_tokens"])
            nova.append(n)
            grades.append(g)
            if progress_every and i % progress_every == 0:
                print(f"    {i}/{len(texts)} answered ({self.calls} model calls, {errors} errors)", flush=True)
        return {"nova": np.array(nova, dtype=object), "nutriscore": np.array(grades, dtype=object)}


# --- the evaluation subset --------------------------------------------------

# Fixed per-group counts. A random 500 would hold ~1 NOVA-2 product (0.2% of
# the test split), so NOVA macro-F1 would hinge on one item. Instead every
# group is represented; NOVA 2 gets all it has if that is fewer than its quota.
SUBSET_QUOTA = {1: 125, 2: 125, 3: 125, 4: 125}


def make_subset(test: pd.DataFrame, seed: int, total: int = 500) -> pd.DataFrame:
    parts, remaining = [], total
    rng = np.random.default_rng(seed)
    for group in sorted(SUBSET_QUOTA):
        rows = test.index[test["nova_group"] == group].to_numpy()
        take = min(SUBSET_QUOTA[group], len(rows))
        parts.append(rng.choice(rows, size=take, replace=False))
        remaining -= take
    if remaining > 0:  # top up from NOVA 4 (the largest group) to reach `total`
        used = set(np.concatenate(parts))
        rows = np.array([i for i in test.index[test["nova_group"] == 4] if i not in used])
        parts.append(rng.choice(rows, size=remaining, replace=False))
    index = np.sort(np.concatenate(parts))
    return test.loc[index]


# --- scoring ----------------------------------------------------------------

UNANSWERED = {"nova": 0, "nutriscore": "none"}  # never a real class, so always wrong


def score(truth, predicted, classes: list, task: str, ordinal: bool = False, n_boot: int = 1000) -> dict:
    """Metrics where a missing answer (None) counts as wrong, plus a bootstrap
    95% interval for macro-F1 (500 items: differences of a few points are noise)."""
    from labellens.eval.metrics import classification_metrics, ordinal_metrics

    # One plain dtype per task (int for NOVA, str for Nutri-Score): scikit-learn
    # refuses object arrays that mix numpy and Python values.
    dtype = int if task == "nova" else str
    truth = np.asarray(truth).astype(dtype)
    answered = np.array([p is not None for p in predicted])
    filled = np.array([UNANSWERED[task] if p is None else p for p in predicted]).astype(dtype)
    result = {"coverage": float(answered.mean()), **classification_metrics(truth, filled, classes)}

    rng = np.random.default_rng(0)
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(truth), len(truth))
        boot.append(classification_metrics(truth[i], filled[i], classes)["macro_f1"])
    result["macro_f1_ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    if ordinal and answered.any():
        result.update({f"{k}_on_answered": v for k, v in
                       ordinal_metrics(truth[answered], filled[answered], classes).items()})
    return result


def evaluate_on(model, sets: dict[str, pd.DataFrame]) -> dict:
    out = {}
    for name, df in sets.items():
        start = time.perf_counter()
        pred = model.predict(list(df["text"]))
        seconds = time.perf_counter() - start
        out[name] = {
            "seconds_total": round(seconds, 2),
            "nova": score(df["nova_group"].tolist(), list(pred["nova"]), NOVA_CLASSES, "nova"),
            "nutriscore": None if pred.get("nutriscore") is None else
            score(df["nutriscore_grade"].tolist(), list(pred["nutriscore"]), NUTRISCORE_CLASSES, "nutriscore",
                  ordinal=True),
        }
    return out


def gpu_name() -> str | None:
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def main() -> None:
    import joblib

    from labellens.eval.run_eval import load_split, make_noisy
    from labellens.models.onnx_predictor import OnnxPredictor
    from labellens.models.rules import RuleBaseline
    from labellens.utils import load_config, write_result

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=None, help="smoke run on the first N subset rows")
    parser.add_argument("--think", action="store_true", help="let the model reason before answering (slow)")
    parser.add_argument("--encoder", default="models/encoder_aug")
    args = parser.parse_args()

    cfg = load_config("data.yaml")
    test = load_split(cfg, "test")
    # Noise the WHOLE test split with the M2 seed, then take the subset rows, so
    # each item's noisy text is identical to the one in results/baselines.json.
    noisy = make_noisy(test, cfg["eval"]["noise_seed"])
    subset = make_subset(test, cfg["split"]["seed"])
    if args.limit:
        subset = subset.head(args.limit)
    sets = {"clean": subset, "noisy": noisy.loc[subset.index]}
    codes = subset["code"].astype(str).tolist()
    print(f"Subset: {len(subset)} products, NOVA {subset['nova_group'].value_counts().sort_index().to_dict()}")

    # The trained models first (CPU), so they do not compete with the LLM for the GPU.
    models_dir = REPO_ROOT / cfg["eval"]["models_dir"]
    others = {
        "m1": OnnxPredictor.load(REPO_ROOT / args.encoder),
        "b1": joblib.load(models_dir / "b1_tfidf_logreg.joblib"),
        "b2": RuleBaseline(),
    }
    results = {}
    for key, model in others.items():
        print(f"  {key}: {model.name}")
        results[key] = {"name": model.name, "sets": evaluate_on(model, sets)}

    provider = provider_from_env(think=args.think)
    llm = LlmZeroShot(provider)
    print(f"  b3: {llm.name}")
    results["b3"] = {"name": llm.name, "sets": evaluate_on(llm, sets)}
    seconds = np.asarray(llm.call_seconds) if llm.call_seconds else None
    results["b3"]["run"] = {
        **provider.describe(),
        "gpu": gpu_name(),
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "model_calls_this_run": llm.calls,
        "seconds_per_call_median": None if seconds is None else round(float(np.median(seconds)), 3),
        "seconds_per_call_p95": None if seconds is None else round(float(np.percentile(seconds, 95)), 3),
        "prompt_tokens_max": max(llm.prompt_tokens) if llm.prompt_tokens else None,
        # Ollama silently drops the start of a prompt longer than num_ctx; count any that got close.
        "prompts_near_context_limit": (sum(t >= provider.num_ctx - 64 for t in llm.prompt_tokens)
                                       if llm.prompt_tokens and hasattr(provider, "num_ctx") else None),
        "api_cost_usd": 0.0,
        "cost_note": "open-source model run locally; no API charges (electricity not counted)",
    }
    for key in ("m1", "b1", "b2"):
        clean = results[key]["sets"]["clean"]
        results[key]["ms_per_item"] = round(1000 * clean["seconds_total"] / len(subset), 2)

    for key, r in results.items():
        for name, s in r["sets"].items():
            ns = f"{s['nutriscore']['macro_f1']:.3f}" if s["nutriscore"] else "  n/a"
            print(f"  {key} {name:5s} NOVA macro-F1 {s['nova']['macro_f1']:.3f} "
                  f"(coverage {s['nova']['coverage']:.2f})  Nutri-Score macro-F1 {ns}")

    path = write_result(
        "llm_zero_shot_smoke.json" if args.limit else "llm_zero_shot.json",
        {"status": "smoke" if args.limit else "final", "limit": args.limit,
         "subset": {"rows": len(subset), "quota_per_nova_group": SUBSET_QUOTA,
                    "nova_support": {str(k): int(v) for k, v in subset["nova_group"].value_counts().sort_index().items()},
                    "nutriscore_support": {k: int(v) for k, v in subset["nutriscore_grade"].value_counts().sort_index().items()},
                    "note": "fixed per-NOVA-group sample of the OFF test split (seed from configs/data.yaml); "
                            "NOVA groups are balanced, so accuracy here is not the accuracy on the real class mix. "
                            "Compare models on macro-F1.",
                    "codes_sha256": hashlib.sha256("\n".join(codes).encode("utf-8")).hexdigest(),
                    "codes": codes},
         "models": results},
        config=cfg,
    )
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
