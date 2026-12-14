"""R: a CNN taught by the decision model, with no expert labels. No API calls. Design frozen in ANALYSIS_PLAN.md
(addendum R).

  train    students on teacher soft labels (T8: 8-shot, T0: 0-shot), seeds 0-2, and T8 students fine-tuned on
           100 or 250 expert labels (W subsets); predictions saved for validation, test, and the 2015 VT alarms
  analyze  frozen endpoints (run in a separate process: torch and xgboost do not share one here)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "results"
sys.path.insert(0, str(HERE))
from vt_baselines import PRED, VT, budget_subsets, cnn_input, events, pool

RUNS = PRED / "r_runs"


def teacher(arm, events_):
    if arm == "T8":
        p = {json.loads(l)["event"]: json.loads(l)["p"]["direct"] for l in (HERE / "vt_calls.jsonl").read_text().splitlines() if l.strip()}
    else:
        p = {json.loads(l)["event"]: json.loads(l)["p"]["direct"] for l in (HERE / "y_calls.jsonl").read_text().splitlines()
             if l.strip() and json.loads(l)["pop"] == "vtac"}
    return np.array([p[e] for e in events_], dtype=np.float32)


def train():
    import torch
    from vt_cnn import VTNet, predict_vtnet, train_vtnet
    from x_c2015 import WIN15, alarms, windows_from

    RUNS.mkdir(exist_ok=True)
    p, va, te = pool(), events("val"), events("test")
    x = np.stack([cnn_input(e) for e in p.event])
    x_va = np.stack([cnn_input(e) for e in va.event])
    x_te = np.stack([cnn_input(e) for e in te.event])
    with windows_from(WIN15):
        x_15 = np.stack([cnn_input(e) for e in alarms().event])
    save = lambda path, m: np.savez(path, val=predict_vtnet(m, x_va), test=predict_vtnet(m, x_te), c2015=predict_vtnet(m, x_15))
    for arm in ("T8", "T0"):
        soft = teacher(arm, p.event)
        for s in (0, 1, 2):
            out = RUNS / f"{arm}_s{s}.npz"
            if out.exists():
                continue
            m = train_vtnet(x, soft, s)
            torch.save(m.state_dict(), RUNS / f"{arm}_s{s}.pt")
            save(out, m)
            print(f"student {arm} seed {s}", flush=True)
    y = p.y.to_numpy().astype(np.float32)
    subs = budget_subsets(p.y)
    for n in (100, 250):
        for d in range(5):
            idx = subs[(n, d)]
            for s in (0, 1, 2):
                out = RUNS / f"ft_n{n}_d{d}_s{s}.npz"
                if out.exists():
                    continue
                init = torch.load(RUNS / f"T8_s{s}.pt")
                m = train_vtnet(x[idx], y[idx], s, init=init, lr=1e-4)
                save(out, m)
                print(f"fine-tune n={n} draw={d} seed={s}", flush=True)
    print("train done", flush=True)


def analyze():
    from common import holm
    from common import auroc
    from vt_study import FULL, answers, cluster_multi, lr_fit
    from x_c2015 import alarms
    from z_compare import auroc_ci, best_threshold, score_ci

    p, va, te = pool(), events("val"), events("test")
    y_te, y_va, g = te.y.to_numpy(), va.y.to_numpy(), te.record.to_numpy()
    x15 = alarms()
    y15 = x15.y.to_numpy()
    load = lambda name: [np.load(RUNS / f"{name}_s{s}.npz") for s in (0, 1, 2)]
    mean = lambda runs, k: np.mean([r[k] for r in runs], axis=0)
    cnn_w = [np.load(PRED / "cnn_runs" / f"n{FULL}_d0_s{s}.npz") for s in (0, 1, 2)]
    sc = __import__("pandas").read_csv(HERE / "vt_scores_test.csv").set_index("event").loc[te.event]
    st = {a: load(a) for a in ("T8", "T0")}
    t8_test = sc.DEC0.to_numpy()
    out = {"auroc_test": {}, "auroc_c2015": {}, "challenge": {}}
    for a, runs in st.items():
        out["auroc_test"][f"student_{a}"] = auroc_ci(y_te, mean(runs, "test"), g)
        out["auroc_test"][f"student_{a}_single_seeds"] = [float(auroc(y_te, r["test"])) for r in runs]
        out["auroc_c2015"][f"student_{a}"] = auroc_ci(y15, mean(runs, "c2015"), x15.event.to_numpy())
        out["challenge"][f"student_{a}"] = score_ci(y_te, mean(runs, "test"), best_threshold(y_va, mean(runs, "val")), g)
    out["auroc_test"]["cnn_expert_4052"] = auroc_ci(y_te, mean(cnn_w, "test"), g)
    out["auroc_test"]["teacher_T8"] = auroc_ci(y_te, t8_test, g)
    primary = {"R1_studentT8_minus_cnn_expert": cluster_multi(y_te, mean(st["T8"], "test")[None], mean(cnn_w, "test")[None], g),
               "R2_studentT0_minus_cnn_expert": cluster_multi(y_te, mean(st["T0"], "test")[None], mean(cnn_w, "test")[None], g),
               "R3_studentT8_minus_teacher": cluster_multi(y_te, mean(st["T8"], "test")[None], t8_test[None], g)}
    out["primary"] = primary
    out["holm"] = holm({k: v["boot_p"] for k, v in primary.items()})

    from vt_baselines import BUDGETS, DRAWS, budget_subsets
    a8 = answers()
    a_tr, a_te = np.array([a8[e] for e in p.event]), np.array([a8[e] for e in te.event])
    subs = budget_subsets(p.y)
    y = p.y.to_numpy()
    sec = {}
    for n in (100, 250):
        ft = np.array([np.mean([np.load(RUNS / f"ft_n{n}_d{d}_s{s}.npz")["test"] for s in (0, 1, 2)], axis=0) for d in range(DRAWS)])
        cs = np.array([np.mean([np.load(PRED / "cnn_runs" / f"n{n}_d{d}_s{s}.npz")["test"] for s in (0, 1, 2)], axis=0) for d in range(DRAWS)])
        lr = np.array([lr_fit(a_tr[subs[(n, d)]], y[subs[(n, d)]]).predict_proba(a_te)[:, 1] for d in range(DRAWS)])
        sec[f"finetuned_{n}"] = {"auroc": float(np.mean([auroc(y_te, r) for r in ft])),
                                 "minus_cnn_scratch": cluster_multi(y_te, ft, cs, g),
                                 "minus_ans8_lr": cluster_multi(y_te, ft, lr, g),
                                 "minus_cnn_expert_full": cluster_multi(y_te, ft, mean(cnn_w, "test")[None], g)}
    s8 = mean(st["T8"], "test")
    sec["studentT8_minus_cnn_at_budget"] = {}
    for n in BUDGETS:
        cs = np.array([np.mean([np.load(PRED / "cnn_runs" / f"n{n}_d{d}_s{s}.npz")["test"] for s in (0, 1, 2)], axis=0) for d in range(DRAWS)])
        sec["studentT8_minus_cnn_at_budget"][str(n)] = cluster_multi(y_te, s8[None], cs, g)
    out["secondary"] = sec
    (HERE / "r_distill.json").write_text(json.dumps(out, indent=2, default=float))

    for k, v in out["auroc_test"].items():
        print(f"test {k:28s}", f"{v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]" if isinstance(v, dict) else [round(x, 3) for x in v])
    for k, v in out["auroc_c2015"].items():
        print(f"2015 {k:28s} {v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]")
    for k, v in out["challenge"].items():
        print(f"challenge {k:22s} {v['point']:.1f} [{v['lo']:.1f}, {v['hi']:.1f}]")
    for k, v in primary.items():
        print(f"{k} {v['point']:+.3f} ({v['lo']:+.3f} to {v['hi']:+.3f}) p={v['boot_p']:.3g} {v['status']} Holm p={out['holm'][k]:.3g}")
    for n in (100, 250):
        f = sec[f"finetuned_{n}"]
        print(f"fine-tuned N={n}: {f['auroc']:.3f}; minus CNN scratch {f['minus_cnn_scratch']['point']:+.3f} ({f['minus_cnn_scratch']['status']}); "
              f"minus ans8_lr {f['minus_ans8_lr']['point']:+.3f} ({f['minus_ans8_lr']['status']}); minus CNN expert full "
              f"{f['minus_cnn_expert_full']['point']:+.3f} ({f['minus_cnn_expert_full']['status']})")
    print("student-T8 minus CNN at budget:", {k: f"{v['point']:+.3f} {v['status']}" for k, v in sec["studentT8_minus_cnn_at_budget"].items()})


def exploratory():
    """Exploratory, not pre-registered: the 8-shot student against its teacher on the 2015 VT alarms."""
    import pandas as pd
    from vt_study import cluster_multi
    from x_c2015 import alarms

    x = alarms()
    stu = np.mean([np.load(RUNS / f"T8_s{s}.npz")["c2015"] for s in (0, 1, 2)], axis=0)
    xs = pd.read_csv(HERE / "x_scores.csv").set_index("event").loc[x.event]
    r = cluster_multi(x.y.to_numpy(), stu[None], xs.DEC0.to_numpy()[None], x.event.to_numpy())
    (HERE / "r_external_exploratory.json").write_text(json.dumps({"exploratory_not_preregistered": True,
                                                                   "student_T8_minus_teacher_c2015": r}, indent=1, default=float))
    print(r)


if __name__ == "__main__":
    {"train": train, "analyze": analyze, "exploratory": exploratory}[sys.argv[1]]()
