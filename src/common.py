"""Shared helpers: .env loading, the Decision 1 client, statistics, XGBoost training, and number formatting.

Behavior is unchanged from the development repository, where these lived in ppg_decision_engine.py, paper_stats.py,
results/e_summary.py, paper_artifacts/distillation/train_students.py, and results/v3_macros.py.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
N_BOOT = 2000


def _load_dotenv() -> None:
    """Read KEY=value lines from ROOT/.env into the environment (never overriding what is already set)."""
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)


class DecisionModel:
    """A client for gemini-decision-1 (zero-decoding: questions in, probabilities out). Needs GEMINI_API_KEY."""

    def __init__(self, resolution: str = "low", model: str = "gemini-decision-1"):
        from google import genai

        _load_dotenv()
        if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            raise SystemExit("No API key found. Copy .env.example to .env and set GEMINI_API_KEY.")
        self.resolution = resolution
        self.model = model
        self.client = genai.Client(http_options={"api_version": "v1beta"})


def auroc(y_true, y_score) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y = y_true[order]
    scores = y_score[order]
    distinct = np.where(np.diff(scores))[0]
    idx = np.r_[distinct, y.size - 1]
    tps = np.r_[0, np.cumsum(y)[idx]]
    fps = np.r_[0, (1 + idx) - np.cumsum(y)[idx]]
    tpr = tps / (tps[-1] + 1e-12)
    fpr = fps / (fps[-1] + 1e-12)
    return float(np.trapezoid(tpr, fpr))


def _placements(pos: np.ndarray, neg: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    comp = (pos[:, None] > neg[None, :]).astype(float)
    comp += 0.5 * (pos[:, None] == neg[None, :])
    return float(comp.mean()), comp.mean(axis=1), comp.mean(axis=0)


def delong_test(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> dict:
    """Two-sided DeLong test for paired AUROCs. score_* are higher-is-more-positive."""
    y = np.asarray(y_true).astype(int)
    a = np.asarray(score_a, dtype=float)
    b = np.asarray(score_b, dtype=float)
    pos = y == 1
    if pos.sum() < 2 or (~pos).sum() < 2:
        return {"auc_a": auroc(y, a), "auc_b": auroc(y, b), "z": float("nan"), "p": float("nan")}
    auc_a, va_pos, va_neg = _placements(a[pos], a[~pos])
    auc_b, vb_pos, vb_neg = _placements(b[pos], b[~pos])
    m = float(pos.sum())
    n = float((~pos).sum())
    var_a = np.var(va_pos, ddof=1) / m + np.var(va_neg, ddof=1) / n
    var_b = np.var(vb_pos, ddof=1) / m + np.var(vb_neg, ddof=1) / n
    cov = np.cov(va_pos, vb_pos, ddof=1)[0, 1] / m + np.cov(va_neg, vb_neg, ddof=1)[0, 1] / n
    se = np.sqrt(max(var_a + var_b - 2 * cov, 0.0))
    z = 0.0 if se == 0 else (auc_a - auc_b) / se
    p = float(2 * norm.sf(abs(z)))
    return {"auc_a": auc_a, "auc_b": auc_b, "z": float(z), "p": p}


def bootstrap_ci(
    values_by_group: dict,
    stat_fn,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Resample groups with replacement. stat_fn receives the concatenated resampled groups."""
    keys = list(values_by_group)
    if len(keys) < 2:
        point = float(stat_fn(values_by_group))
        return {"point": point, "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    point = float(stat_fn(values_by_group))
    stats = np.empty(n_boot, dtype=float)
    n = len(keys)
    for i in range(n_boot):
        draw = rng.choice(keys, size=n, replace=True)
        resampled = {f"{k}#{j}": values_by_group[k] for j, k in enumerate(draw)}
        stats[i] = stat_fn(resampled)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return {"point": point, "lo": float(lo), "hi": float(hi)}



def paired_auroc(y, a, b, ids):
    """Bootstrap CI and DeLong p for AUROC(a) - AUROC(b), clustered by ids, with the equivalence wording rule."""
    groups = {pid: {"y": int(yy), "a": float(aa), "b": float(bb)} for pid, yy, aa, bb in zip(ids, y, a, b)}

    def diff(g):
        yy = np.array([v["y"] for v in g.values()])
        return auroc(yy, np.array([v["a"] for v in g.values()])) - auroc(yy, np.array([v["b"] for v in g.values()]))

    ci = bootstrap_ci(groups, diff, n_boot=N_BOOT, seed=0)
    p = float(delong_test(np.asarray(y), np.asarray(a), np.asarray(b))["p"])
    eq = ci["lo"] >= -0.03 and ci["hi"] <= 0.03
    dif = (ci["lo"] > 0 or ci["hi"] < 0) and p < 0.05
    return {**ci, "auroc_a": float(auroc(np.asarray(y), np.asarray(a))), "auroc_b": float(auroc(np.asarray(y), np.asarray(b))),
            "delong_p": p, "status": "equivalent" if eq else ("different" if dif else "inconclusive")}



def holm(pvals):
    order = sorted(pvals, key=lambda k: pvals[k])
    m = len(order)
    adj, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    return adj



def train_xgb(x, y, seed: int):
    """XGBoost, depth 3, with a seeded 85/15 early-stopping split."""
    import xgboost as xgb

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    cut = max(1, int(round(0.85 * len(y))))
    if cut >= len(y):
        cut = len(y) - 1
    tr, va = order[:cut], order[cut:]
    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "max_depth": 3,
        "eta": 0.08,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "lambda": 1.0,
        "seed": seed,
        "nthread": 1,
    }
    rounds = 40 if len(va) < 8 else 300
    booster = xgb.train(
        params,
        xgb.DMatrix(x[tr], label=y[tr]),
        num_boost_round=rounds,
        evals=[(xgb.DMatrix(x[va], label=y[va]), "val")],
        early_stopping_rounds=None if len(va) < 8 else 25,
        verbose_eval=False,
    )
    return booster



def num(x, d=3, sign=False):
    s = f"{abs(x):.{d}f}"
    if x < 0 and float(s) != 0:
        return r"\ensuremath{-}" + s
    return (r"\ensuremath{+}" + s) if sign else s



def pval(p, name="p"):
    if p < 0.001:
        return rf"\ensuremath{{{name}<0.001}}"
    return rf"\ensuremath{{{name}={float(f'{p:.2g}'):g}}}"

