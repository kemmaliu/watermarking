"""Config, device, model loading and jsonl helpers."""
import copy
import gc
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


# ---- config ---------------------------------------------------------------------------------
def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path, overrides=()) -> dict:
    """YAML config with `inherit: other.yaml` (relative path) and dotted CLI overrides a.b=val."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    if "inherit" in cfg:
        cfg = _deep_merge(load_config(path.parent / cfg.pop("inherit")), cfg)
    for ov in overrides:
        key, val = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


def run_dir(cfg) -> Path:
    d = Path(cfg["output_dir"]) / cfg["exp_name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


# Settings that determine the cached prompts / teacher data / controls in a run dir.
DATA_KEYS = ("seed", "teacher", "student", "watermark", "prompts", "generation")


def _data_settings(cfg) -> dict:
    out = {k: copy.deepcopy(cfg.get(k)) for k in DATA_KEYS}
    if isinstance(out["generation"], dict):
        out["generation"].pop("batch_size", None)  # throughput only
    if isinstance(out["watermark"], dict):
        out["watermark"].setdefault("skip_repeated_context", False)  # runs from before the option existed
    return out


def save_config(cfg, path):
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False))


def check_run_config(cfg):
    """Record the config of a new run dir; refuse to reuse cached outputs made under other settings.

    Stages skip work whose outputs exist, so without this check a rerun with e.g. a different
    watermark.context_width would silently reuse the old teacher data.
    """
    d = run_dir(cfg)
    path = d / "config.yaml"
    if not path.exists():
        if any(d.iterdir()):
            print(f"WARNING: {d} predates config recording; can't verify its cached outputs match this config")
            return
        save_config(cfg, path)
        return
    old, new = _data_settings(yaml.safe_load(path.read_text())), _data_settings(cfg)
    diff = [k for k in DATA_KEYS if old[k] != new[k]]
    if diff:
        raise RuntimeError(f"{d} was made with different {diff} settings (see {path}). "
                           f"Use a new exp_name, or delete the run dir to redo it.")


def sweep_axis(cfg):
    """(metrics column, dir prefix, values) of the swept knob: lambda for train.objective=stat, beta for soft."""
    if cfg["train"].get("objective", "stat") == "soft":
        return "beta", "beta", cfg["betas"]
    return "lambda", "lam", cfg["lambdas"]


def sweep_jobs(cfg) -> list:
    """Cartesian product (watermark, swept value); a SLURM array index selects one entry."""
    return [(wm, float(v)) for wm in cfg["watermarks"] for v in sweep_axis(cfg)[2]]


def student_dir(cfg, wm: str, value: float) -> Path:
    return run_dir(cfg) / "students" / wm / f"{sweep_axis(cfg)[1]}_{value:.2f}"


# ---- runtime --------------------------------------------------------------------------------
def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def free(*objs):
    del objs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def load_lm(name: str, dtype: str, device):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=DTYPES[dtype]).to(device)
    model.eval()
    return model


def key_vocab_size(cfg) -> int:
    """Vocab the watermark key ranges over: shared logit dims of teacher and student.

    (Families sometimes pad the LM head differently, e.g. Qwen2.5-7B vs 0.5B; tokens beyond the
    real tokenizer are never sampled, so truncating to the common prefix is safe.)
    """
    from transformers import AutoConfig

    return min(AutoConfig.from_pretrained(cfg[r]["model"]).vocab_size for r in ("teacher", "student"))


# ---- io -------------------------------------------------------------------------------------
def write_jsonl(path, rows):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.rename(path)  # atomic: a preempted job never leaves a half-written file behind


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.rename(path)
