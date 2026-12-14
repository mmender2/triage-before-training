"""Write paper/macros.tex, prompt.tex, and questions.tex from the saved results. No API calls, no data needed.

Every number in paper/paper.tex comes from here.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "results"
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from common import num, pval

OUT = ROOT / "paper" / "macros.tex"
M = {}
NW = {50: "Fifty", 100: "Hundred", 250: "TwoFifty", 1000: "Thousand", 4052: "Full"}
MW = {"ans_lr": "Ans", "dsp_xgb": "Dsp", "ans_dsp_xgb": "AnsDsp", "cnn": "Cnn", "combo": "Combo"}


def put(name, value):
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(name)
    if name in M:
        raise ValueError(f"duplicate macro {name}")
    M[name] = value


def snum(x, d=3):
    """Signed number; a value that rounds to zero at d places gets one more place so its sign shows."""
    return num(x, d + 1, True) if x != 0 and round(x, d) == 0 else num(x, d, True)


def ci(name, r, d=3):
    put(name, snum(r["point"], d))
    put(name + "Lo", snum(r["lo"], d))
    put(name + "Hi", snum(r["hi"], d))
    put(name + "Status", r["status"])


def pct(x):
    return f"{100 * x:.0f}\\%"


def load(p):
    return json.loads((HERE / p).read_text())


def auc3(name, r):
    put(name, num(r["point"]))
    put(name + "Lo", num(r["lo"]))
    put(name + "Hi", num(r["hi"]))


def collect() -> None:
    """Fill M with every v5 macro. v6_macros.py builds on this."""
    w = load("vt_study.json")
    at, av = w["auroc_test"], w["auroc_val"]
    put("WPool", f"{w['n_pool']:,}".replace(",", "{,}"))
    put("WTest", str(w["n_test"]))
    put("WTestRecords", str(w["test_records"]))
    put("WTestTrue", str(w["test_true"]))
    put("WDec", num(at["DEC0"]))
    put("WDecVal", num(av["DEC0"]))
    for m, mw in MW.items():
        for n, nw in NW.items():
            put(f"W{mw}{nw}", num(at[f"{m}_{n}"]))
    put("WCnnFullVal", num(av["cnn_4052"]))
    import numpy as np
    from common import auroc
    import pandas as pd
    from vt_baselines import PRED
    y_te = pd.read_csv(HERE / "vt_scores_test.csv").y.to_numpy()  # test labels, in events("test") order
    seeds = [float(auroc(y_te, np.load(PRED / "cnn_runs" / f"n4052_d0_s{s}.npz")["test"])) for s in (0, 1, 2)]
    put("WCnnSeedMin", num(min(seeds)))
    put("WCnnSeedMax", num(max(seeds)))
    for key, name in (("W1_dec0_minus_dsp_xgb_full", "WOne"), ("W2_ans_lr_minus_cnn_100", "WTwo"), ("W3_combo_minus_cnn_full", "WThree")):
        ci(name, w["primary"][key])
        put(name + "P", pval(w["primary"][key]["boot_p"]))
        put(name + "Holm", pval(w["holm"][key], r"p_{\mathrm{Holm}}"))
    s = w["secondary"]
    for n, nw in NW.items():
        ci(f"WDecCnn{nw}", s[f"dec0_minus_cnn_{n}"])
        ci(f"WAnsCnn{nw}", s[f"ans_lr_minus_cnn_{n}"])
    ci("WAnsDspCnnFull", s["ans_dsp_xgb_minus_cnn_full"])
    for k, name in (("DEC0", "Dec"), ("ans_lr_4052", "Ans"), ("dsp_xgb_4052", "Dsp"), ("ans_dsp_xgb_4052", "AnsDsp"),
                    ("cnn_4052", "Cnn"), ("combo_4052", "Combo")):
        op = s["operating_points"][k]
        a, b = op["at_max_val_score"], op["at_val_tpr95"]
        put(f"WOp{name}Score", f"{a['score']:.1f}")
        put(f"WOp{name}Tpr", f"{a['tpr']:.2f}")
        put(f"WOp{name}Tnr", f"{a['tnr']:.2f}")
        put(f"WOp{name}Supp", pct(b["tnr"]))
        put(f"WOp{name}SuppLo", pct(b["tnr_ci"][0]))
        put(f"WOp{name}SuppHi", pct(b["tnr_ci"][1]))
        put(f"WOp{name}SuppTpr", f"{b['tpr']:.2f}")
    qa = s["question_auroc_test"]
    ranked = sorted(qa.items(), key=lambda kv: -abs(kv[1] - 0.5))
    for i, (q, v) in enumerate(ranked[:8]):
        tag = "ABCDEFGH"[i]
        put(f"WQ{tag}", "the direct question" if q == "DIRECT" else q.replace("?", ""))
        put(f"WQ{tag}Auroc", num(max(v, 1 - v)))
        put(f"WQ{tag}Dir", "true VT" if v >= 0.5 else "a false alarm")

    x = load("x_c2015.json")
    put("XN", str(x["n"]))
    put("XTrue", str(x["n_true"]))
    for k, name in (("DEC0", "Dec"), ("ans_lr", "Ans"), ("dsp_xgb", "Dsp"), ("ans_dsp_xgb", "AnsDsp"), ("cnn", "Cnn"), ("combo", "Combo")):
        put(f"X{name}", num(x["auroc"][k]["point"]))
        put(f"X{name}Lo", num(x["auroc"][k]["ci"][0]))
        put(f"X{name}Hi", num(x["auroc"][k]["ci"][1]))
        op = x["secondary"]["operating_points"][k]
        a, b = op["at_frozen_max_score_threshold"], op["at_frozen_tpr95_threshold"]
        put(f"XOp{name}Score", f"{a['score']:.1f}")
        put(f"XOp{name}Supp", pct(b["tnr"]))
        put(f"XOp{name}SuppTpr", f"{b['tpr']:.2f}")
    for key, name in (("X1_dec0_minus_cnn", "XOne"), ("X2_dec0_minus_dsp_xgb", "XTwo")):
        ci(name, x["primary"][key])
        put(name + "P", pval(x["primary"][key]["boot_p"]))
        put(name + "Holm", pval(x["holm"][key], r"p_{\mathrm{Holm}}"))
    ci("XComboCnn", x["secondary"]["combo_minus_cnn"])
    put("XCnnRepro", num(x["cnn_refit_vtac_test_auroc"]))

    pl = load("vt_pilot.json")
    put("PilotLow", num(pl["low"]["direct_auroc"]))
    put("PilotHigh", num(pl["high"]["direct_auroc"]))
    put("PilotAnsLow", num(pl["low"]["answers_cv_lr"]))
    put("PilotAnsHigh", num(pl["high"]["answers_cv_lr"]))
    put("PilotTokLow", f"{pl['low']['tokens_per_call']:,.0f}".replace(",", "{,}"))
    put("PilotTokHigh", f"{pl['high']['tokens_per_call']:,.0f}".replace(",", "{,}"))

    yz = load("y_zeroshot.json")
    put("YDec", num(yz["auroc"]["test_0shot"]))
    put("YDecVal", num(yz["auroc"]["val_0shot"]))
    put("YDecX", num(yz["auroc"]["c2015_0shot"]))
    for key, name in (("Y1_0shot_minus_8shot_test", "YOne"), ("Y2_0shot_minus_8shot_c2015", "YTwo"),
                      ("Y3_0shot_minus_dsp_xgb_full_test", "YThree")):
        ci(name, yz["primary"][key])
        put(name + "Holm", pval(yz["holm"][key], r"p_{\mathrm{Holm}}"))
    for n, nw in NW.items():
        b = yz["secondary"]["budgets"][str(n)]
        put(f"YAns{nw}", num(b["ans0_lr"]))
        ci(f"YAnsCnn{nw}", b["ans0_lr_minus_cnn"])
        ci(f"YAnsEight{nw}", b["ans0_lr_minus_ans8_lr"])
    op = yz["secondary"]["operating_points_0shot"]
    a, b = op["at_max_val_score"], op["at_val_tpr95"]
    put("YOpScore", f"{a['score']:.1f}")
    put("YOpTpr", f"{a['tpr']:.2f}")
    put("YOpTnr", f"{a['tnr']:.2f}")
    put("YOpSupp", pct(b["tnr"]))
    put("YOpSuppLo", pct(b["tnr_ci"][0]))
    put("YOpSuppHi", pct(b["tnr_ci"][1]))
    put("YOpSuppTpr", f"{b['tpr']:.2f}")
    put("YTokens", f"{yz['secondary']['input_tokens_per_call']:,.0f}".replace(",", "{,}"))
    put("YCostK", num(yz["secondary"]["dollars_per_1000"], 2))

    z = load("z_compare.json")
    za, zb = z["ZA"], z["ZB"]
    FW = {203: "Five", 406: "Ten", 812: "Twenty", 2030: "Fifty", 4052: "Full"}
    for n, fw in FW.items():
        put(f"ZPI{fw}", f"{z['published']['PI_challenge_score'][str(n)]:.1f}")
        for m, mw in (("ans8_lr", "Ans"), ("ans0_lr", "AnsZero"), ("cnn", "Cnn")):
            r = za[f"{m}_{n}"]
            put(f"Z{mw}{fw}", f"{r['point']:.1f}")
            put(f"Z{mw}{fw}Lo", f"{r['lo']:.1f}")
            put(f"Z{mw}{fw}Hi", f"{r['hi']:.1f}")
            put(f"Z{mw}{fw}Read", r["vs_PI_same_fraction"])
    for k, name in (("DEC0_8shot", "ZDecEight"), ("DEC0_0shot", "ZDecZero")):
        r = za[k]
        put(name, f"{r['point']:.1f}")
        put(name + "Lo", f"{r['lo']:.1f}")
        put(name + "Hi", f"{r['hi']:.1f}")
        for n, fw in FW.items():
            put(f"{name}Vs{fw}", r["vs_PI"][str(n)])
    for k, name in (("DEC8QF", "ZBDecEight"), ("DEC0QF", "ZBDecZero"), ("resnet18", "ZBResnet"), ("vtnet", "ZBVtnet")):
        r = zb[k]
        put(name, num(r["point"]))
        put(name + "Lo", num(r["lo"]))
        put(name + "Hi", num(r["hi"]))
    put("ZBDecEightRead", zb["DEC8QF"]["vs_QualityFM_large"])
    put("ZBDecZeroRead", zb["DEC0QF"]["vs_QualityFM_large"])
    put("ZBBoth", str(zb["n_test_both_channels"]))
    put("ZBDecEightBoth", num(zb["DEC8QF"]["both_channels_subset"]["point"]))
    put("ZQFLarge", num(z["published"]["QualityFM_large_auroc"]))
    put("ZQFResnet", num(z["published"]["QualityFM_resnet18_auroc"]))

    u = load("u_burst.json")
    for pop, pw in (("ppg", "Ppg"), ("fmnist", "Fm")):
        for c, cw in (("BURSTY", "Bursty"), ("BAL", "Bal"), ("SINGLE", "Single")):
            put(f"U{pw}{cw}", num(u[pop]["auroc"][c]))
        ci(f"UOne{pw}", u[pop]["primary"]["U1_single_minus_bursty"])

    calls = [json.loads(l) for l in (HERE / "vt_calls.jsonl").read_text().splitlines() if l.strip()]
    per = sum(c["dollars"] for c in calls) / len(calls)
    put("WTokens", f"{sum(c['input_tokens'] for c in calls) / len(calls):,.0f}".replace(",", "{,}"))
    put("WCostK", num(per * 1000, 2))
    tot = {}
    with (HERE / "cost_ledger.csv").open() as f:
        for row in csv.DictReader(f):
            tot[row["scope"]] = tot.get(row["scope"], 0.0) + float(row["dollars"])
    put("CostPilot", num(tot["vt_pilot"], 2))
    put("CostW", num(tot["vt"], 2))
    put("CostX", num(tot["x"], 2))
    put("CostY", num(tot["y"], 2))
    put("CostZ", num(tot["z"], 2))
    put("CostAll", num(tot["vt_pilot"] + tot["vt"] + tot["x"] + tot["y"] + tot["z"], 2))



def write_text_files():
    from vt_pilot import DIRECT, QUESTIONS, TEXT  # noqa: E402

    tex = lambda t: t.replace("%", "\\%").replace("#", "\\#").replace("&", "\\&")
    (ROOT / "paper" / "questions.tex").write_text(
        "% Generated by src/macros.py from vt_pilot.DIRECT and vt_pilot.QUESTIONS. Do not edit.\n"
        "\\begin{enumerate}\\setlength{\\itemsep}{0pt}\n\\setcounter{enumi}{-1}\n"
        + f"  \\item {tex(DIRECT)} \\emph{{(direct question)}}\n" + "".join(f"  \\item {tex(q)}\n" for q in QUESTIONS) + "\\end{enumerate}\n")
    (ROOT / "paper" / "prompt.tex").write_text("% Generated by src/macros.py from vt_pilot.TEXT. Do not edit.\n``" + tex(TEXT.strip()) + "''\n")


def write_macros(path, source):
    path.write_text(f"% Generated by {source}. Do not edit.\n" + "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in M.items()) + "\n")
    print(f"wrote {len(M)} macros to {path}")



def main() -> None:
    collect()

    # S: other vision models.
    s = load("s_models.json")
    for m, mw in (("gemini-4-hydrogen", "Hyd"), ("gemini-3.5-flash-lite", "Lite"), ("gemma-4-31b-it", "Gemma")):
        for a, aw in (("8shot", "Eight"), ("0shot", "Zero")):
            r = s["models"][f"{m}|{a}"]
            auc3(f"S{mw}{aw}", r)
            ci(f"S{mw}{aw}Diff", r["minus_decision"])
            put(f"S{mw}{aw}Cost", num(r["dollars_per_1000"], 2))
            put(f"S{mw}{aw}Distinct", str(r["distinct_scores"]))
            put(f"S{mw}{aw}Sec", f"{r['median_seconds']:.1f}")
    for k, name in (("S1_hydrogen", "SOne"), ("S2_flash_lite", "STwo"), ("S3_gemma", "SThree")):
        put(name + "Holm", pval(s["holm"][k], r"p_{\mathrm{Holm}}"))

    # T: other alarm types.
    t = load("t_types.json")
    for k, kw in (("Asystole", "Asys"), ("Bradycardia", "Brady"), ("Tachycardia", "Tachy"), ("Ventricular_Flutter_Fib", "VF")):
        r = t["per_type"][k]
        put(f"T{kw}N", str(r["n"]))
        put(f"T{kw}True", str(r["n_true"]))
        put(f"T{kw}Dec", num(r["decision_0shot"]["auroc"]))
        put(f"T{kw}DecLo", num(r["decision_0shot"]["ci"][0]))
        put(f"T{kw}DecHi", num(r["decision_0shot"]["ci"][1]))
        put(f"T{kw}Xgb", num(r["xgb_cv"]["auroc"]))
        ci(f"T{kw}Diff", r["decision_minus_xgb"])
    put("TMeanDec", num(t["mean_auroc_four_types"]["decision_0shot"]))
    put("TMeanXgb", num(t["mean_auroc_four_types"]["xgb_cv"]))
    put("TOneHolm", pval(t["holm"]["T1_asystole"], r"p_{\mathrm{Holm}}"))

    # R: students taught by the decision model.
    r = load("r_distill.json")
    auc3("RStuEight", r["auroc_test"]["student_T8"])
    auc3("RStuZero", r["auroc_test"]["student_T0"])
    auc3("RStuEightX", r["auroc_c2015"]["student_T8"])
    auc3("RStuZeroX", r["auroc_c2015"]["student_T0"])
    for k, name in (("student_T8", "RStuEightScore"), ("student_T0", "RStuZeroScore")):
        c = r["challenge"][k]
        put(name, f"{c['point']:.1f}")
        put(name + "Lo", f"{c['lo']:.1f}")
        put(name + "Hi", f"{c['hi']:.1f}")
    for key, name in (("R1_studentT8_minus_cnn_expert", "ROne"), ("R2_studentT0_minus_cnn_expert", "RTwo"), ("R3_studentT8_minus_teacher", "RThree")):
        ci(name, r["primary"][key])
        put(name + "Holm", pval(r["holm"][key], r"p_{\mathrm{Holm}}"))
    for n, nw in ((100, "Hundred"), (250, "TwoFifty")):
        f = r["secondary"][f"finetuned_{n}"]
        put(f"RFt{nw}", num(f["auroc"]))
        ci(f"RFt{nw}Scratch", f["minus_cnn_scratch"])
        ci(f"RFt{nw}Full", f["minus_cnn_expert_full"])
    for n, nw in (("250", "TwoFifty"), ("1000", "Thousand")):
        ci(f"RStuCnn{nw}", r["secondary"]["studentT8_minus_cnn_at_budget"][n])
    ci("RExtDiff", load("r_external_exploratory.json")["student_T8_minus_teacher_c2015"])

    # P: sensitivity to the examples and the wording.
    p = load("p_sensitivity.json")
    for a in ("C1", "C2", "C3", "PARA", "MIN"):
        aw = {"C1": "COne", "C2": "CTwo", "C3": "CThree", "PARA": "Para", "MIN": "Min"}[a]
        auc3(f"P{aw}", p["arms"][a])
        ci(f"P{aw}Diff", p["arms"][a]["minus_W"])
        put(f"P{aw}Holm", pval(p["holm"][a], r"p_{\mathrm{Holm}}"))
    put("PSd", num(p["example_sets_auroc_sd"]))

    # J: agreement with individual experts.
    j = load("j_agreement.json")
    for k, name in (("J1_all", "JAll"), ("J1_test_only", "JTest")):
        v = j[k]
        put(f"{name}N", f"{v['n']:,}".replace(",", "{,}"))
        put(f"{name}EE", num(v["kappa_expert_expert"], 2))
        put(f"{name}ME", num(v["kappa_model_expert"], 2))
        ci(f"{name}Diff", {"point": v["diff"], "lo": v["lo"], "hi": v["hi"], "status": v["status"]})
    jc = load("j_cnn_exploratory.json")
    put("JCnnME", num(jc["kappa_cnn_expert"], 2))
    put("JCnnEE", num(jc["kappa_expert_expert"], 2))
    put("JUnanN", f"{j['auroc_unanimous']['n']:,}".replace(",", "{,}"))
    put("JUnan", num(j["auroc_unanimous"]["auroc"]))
    put("JDispN", str(j["auroc_disputed"]["n"]))
    put("JDisp", num(j["auroc_disputed"]["auroc"]))

    # H: missed alarms.
    h = load("h_misses.json")
    put("HMissed", str(h["n_missed"]))
    put("HTrue", str(h["n_true"]))

    # N: label selection.
    n = load("n_active.json")
    for kind in ("RAND", "UNC", "STRAT"):
        for k, kw in ((100, "Hundred"), (250, "TwoFifty"), (1000, "Thousand")):
            put(f"N{kind.capitalize()}{kw}", num(n["auroc"][f"{kind}_{k}"]))
    ci("NOne", n["primary"]["N1_UNC_minus_RAND_250"])
    ci("NTwo", n["primary"]["N2_STRAT_minus_RAND_250"])
    ci("NStratHundredDiff", n["secondary"]["STRAT_minus_RAND_100"])

    tot = {}
    with (HERE / "cost_ledger.csv").open() as f:
        for row in csv.DictReader(f):
            tot[row["scope"]] = tot.get(row["scope"], 0.0) + float(row["dollars"])
    for scope, name in (("s", "CostS"), ("t", "CostT"), ("p", "CostP")):
        put(name, num(tot[scope], 2))
    put("CostAllSix", num(sum(tot[k] for k in ("vt_pilot", "vt", "x", "y", "z", "s", "t", "p")), 2))
    put("CostDecisionAll", num(sum(tot[k] for k in ("vt_pilot", "vt", "x", "y", "z", "t", "p")), 2))

    from vt_cnn import VTNet
    put("CnnParams", f"{sum(p.numel() for p in VTNet(4).parameters()):,}".replace(",", "{,}"))

    write_text_files()
    write_macros(OUT, "src/macros.py")


if __name__ == "__main__":
    main()
