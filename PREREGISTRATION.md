# Pre-registration

Every analysis in the paper was planned in writing, and the plan was committed, before any computation touched the data it evaluates. The plans were kept in `ANALYSIS_PLAN.md` in the development repository. This file reproduces them verbatim, with their commits.

The commits live in the development repository, which also holds unrelated earlier work. Its history is available on request. In the plans, a script named `results/<name>.py` is `src/<name>.py` here. Saved network outputs that the plans place under `public_cache/` are in `results/predictions/` here.

## The wording rule

The rule was defined earlier in the same plan and applies to every endpoint below:

> **Wording rule for every claim in the manuscript.** Call a difference **equivalent** only when the whole 2,000-draw subject-level bootstrap 95% CI (seed 0) lies inside ±0.03 AUROC or ±0.5 bpm. Call it **different** only when that CI excludes 0 and the paired test agrees (DeLong for AUROC, Wilcoxon for MAE). Otherwise call it **inconclusive**. Do not write "beats."

For the VTaC analyses, the paired test is the record-cluster bootstrap p-value.

## Commits

| Commit | Time | Plan |
|---|---|---|
| `263e785` | 2026-12-13T16:45:25-06:00 | Validation pilot results (image resolution chosen). No test-split computation. |
| `604db88` | 2026-12-13T16:53:36-06:00 | W: the decision model on VTaC, label budgets, CNN and signal-feature baselines. |
| `fb5515d` | 2026-12-13T19:45:36-06:00 | X: external test on the 2015 Challenge VT alarms. |
| `df45fc1` | 2026-12-13T20:41:30-06:00 | Y: zero prompt examples. |
| `0e49222` | 2026-12-13T21:16:31-06:00 | Z: comparisons with published methods. |
| `5b4097c` | 2026-12-13T23:10:19-06:00 | T: other alarm types with zero labels; S: other vision models. |
| `301cfdc` | 2026-12-14T00:36:42-06:00 | R: CNNs taught by the decision model, and fine-tuning. |
| `cb9941c` | 2026-12-14T00:42:55-06:00 | P: robustness; J: expert agreement; H: missed alarms; N: label selection. |

Each plan's results were committed afterwards, in a separate commit.

## The plans, verbatim

## Addendum 2026-12-13, W: VTaC false VT alarms, frozen before any test-split computation

Max approved a confirmatory study on VTaC v1.1 (PhysioNet, CC BY-SA 4.0): 5,037 ventricular tachycardia alarms labeled true or false by experts, with the official split of 4,060 train, 495 validation, and 482 test alarms. The test split has not been read by any computation. The validation split was used by the pilot (`results/vt_pilot.py`, commit `263e785`) to choose high image resolution. The prompt, the direct question, and the 20 descriptive questions were written before the pilot and are not changed. Scripts: `results/vt_calls.py` (model calls), `results/vt_study_cnn.py` (CNN fits), and `results/vt_study.py` (everything else and the statistics). Stop at $7.

**Inputs.** The real-time setting: the 10 s before alarm onset.
- `vt_render.render` images, Decision 1 at resolution high, one alarm per call.
- The same 8 calibration alarms as the pilot (training split, seed 20261310) in every call. They are excluded from every training set, leaving a pool of 4,052.
- Each call asks the direct question and the 20 descriptive questions. The pilot's high-resolution validation calls are reused for validation.

**Models.**
- DEC0: the direct question's probability, with no fitting. Its only labels are the 8 in the prompt.
- ans_lr: logistic regression (standardized, C = 1) on the 21 answers.
- dsp_xgb: `train_xgb` (seeds 0–2) on the 39 `vt_baselines.dsp_features`.
- cnn: `vt_cnn.train_vtnet` (seeds 0–2) on `vt_baselines.cnn_input`.
- combo: the plain average of the cnn and ans_lr probabilities.
- ans_dsp_xgb, secondary only: `train_xgb` on the answers plus the DSP features.

Seed-mean probabilities are used wherever there are seeds.

**Label budgets.** N = 50, 100, 250, 1,000, and 4,052.
- For N ≤ 1,000 there are 5 subset draws. Each draw is a stratified random sample of the pool at its natural prevalence, using `np.random.default_rng([20261311, draw])`. Subsets are nested within a draw.
- N = 4,052 is the whole pool, a single draw.
- A model's AUROC at a budget is the mean over draws. Predictions are never averaged across draws.

**Statistics.**
- A record-cluster bootstrap on the test split: 2,000 draws, seed 0. Each draw resamples records and computes the mean over subset draws of the AUROC difference.
- The bootstrap p is two-sided. The wording rule is as before.
- Holm over the family of three primaries.

**Primary endpoints, on the test split.**
1. W1: DEC0 minus dsp_xgb at N = 4,052. Does the model with no training match or beat signal features trained on every label?
2. W2: ans_lr minus cnn at N = 100.
3. W3: combo minus cnn at N = 4,052.

**Secondary.**
- Every model at every N, with ans_lr minus cnn and DEC0 minus cnn at each N. These show where the CNN overtakes the model with no training.
- At N = 4,052 and for DEC0, the operating points use thresholds chosen on validation:
  - TPR, TNR, PPV, and the Challenge score, (TP + TN) / (TP + TN + FP + 5 FN), at the threshold that maximizes the validation Challenge score;
  - the share of false alarms suppressed, and the test TPR, at the highest threshold whose validation TPR is at least 0.95.
- The test AUROC of each question.
- The published VTaC test results (rule-based score 67.32; CNN AUROC 0.936; FCN 0.949) are quoted as reference only. They are not paired comparisons.

No other new API call is authorized by this addendum.

## Addendum 2026-12-13, X: external test on the PhysioNet/CinC 2015 VT alarms, frozen before any computation on them

Max approved an external check of W on a different source. Population: all 341 ventricular tachycardia alarms in the public 2015 Challenge training set (ODC-BY; 89 true, 252 false). The hidden 2015 test set is not public. Scripts: `results/x_c2015.py` (conversion, calls, and analysis) and `results/x_cnn.py` (CNN fits). Stop at $1.

**Conversion.** The alarm fires at 300 s in every record. The real-time window is samples 72,500 to 74,999, the 10 s before onset; the rest of the stored window is NaN. Digital values are divided by the header gain (the baseline is 0). RESP is dropped, because VTaC has no such channel. Every other channel is kept, so the images use VTaC's channel set. VTaC and the 2015 data cannot be checked for shared patients.

**Models.** Nothing is tuned on these alarms.
- DEC0 exactly as in W: same prompt, same 8 VTaC calibration alarms, resolution high, one alarm per call, all 21 questions recorded.
- ans_lr, dsp_xgb, and ans_dsp_xgb fitted on the full VTaC pool of 4,052, as in W.
- cnn: `train_vtnet` seeds 0–2 refitted on the full VTaC pool, in a separate process. Its VTaC test AUROC is reported beside W's 0.972 as a reproduction check, since MPS training is not bit-exact.

**Endpoints.** These use `vt_study.cluster_multi`, with each record as its own cluster, 2,000 draws, seed 0, and the same wording rule. Holm over two.
1. X1: DEC0 minus cnn. Does the model with no training transfer as well as a CNN trained on 4,052 VTaC alarms?
2. X2: DEC0 minus dsp_xgb.

**Secondary.**
- The AUROC of every model with a bootstrap CI.
- Operating points at W's frozen VTaC validation thresholds, so nothing is re-chosen: TPR, TNR, and the Challenge score at the max-score threshold, and the share of false alarms suppressed plus the TPR at the val-TPR95 threshold.
- The test AUROC of each question.
- combo minus cnn.

No other new API call is authorized by this addendum.

## Addendum 2026-12-13, Y: the decision model with zero prompt examples, frozen before any 0-shot call

Max asked for a 0-shot arm to show what the eight prompt examples contribute. Script `results/y_zeroshot.py`. Stop at $1.50.

**Arm DEC0-0.** The W call with the calibration section removed. Each call holds the same task text (`vt_pilot.TEXT`), then "TARGET ALARM:" and the target image at resolution high, and the same 21 questions prefixed "Look only at the TARGET ALARM.". One alarm per call. Nothing else changes.

**Populations.**
- VTaC validation (495), test (482), and the training pool (4,052).
- The 341 alarms of the 2015 Challenge set, with images exactly as in X.

**Data reuse, stated up front.** The VTaC test split and the 2015 set were each used once before, in W and X, for other arms. DEC0-0 has nothing to tune; validation is used only to place operating thresholds.

**Primary endpoints.** These use `vt_study.cluster_multi` (record clusters, 2,000 draws, seed 0) with the same wording rule. Holm over three.
1. Y1: AUROC of DEC0-0 minus DEC0 (8-shot), on the VTaC test split.
2. Y2: the same contrast on the 2015 set.
3. Y3: DEC0-0 minus dsp_xgb at N = 4,052, on the VTaC test split.

The 8-shot and dsp_xgb scores are the saved ones in `results/vt_scores_test.csv` and `results/x_scores.csv`.

**Secondary.**
- Validation AUROC of DEC0-0.
- Logistic regression on the 21 0-shot answers ("ans0_lr") at every W label budget and draw, against the saved W CNN fits and against the 8-shot ans_lr.
- Operating points on test, at thresholds chosen on validation as in W.
- The AUROC of each question on test.
- Input tokens per call.

No other new API call is authorized by this addendum.

## Addendum 2026-12-13, Z: comparisons with published VTaC competitors, frozen before any computation

Max approved two comparisons with published work on the official VTaC test split. Neither group released predictions, so these are same-benchmark comparisons, not paired tests. Scripts: `results/z_compare.py` (analysis and calls) and `results/z_cnn.py` (network fits). Stop at $3.

**Published targets, taken from the papers.**
- Papastathopoulos-Katsaros et al., arXiv:2609.08992 ("PI"). Real-time 10-s protocol. Challenge score of the "PLETH + ABP (Phys)" variant: 64.74, 68.90, 73.13, and 78.75 at 5%, 10%, 20%, and 50% of training labels. 85.08 at full labels ("Aug & Phys").
- Guo, Chen, and Ferrario, arXiv:2509.06516 ("QualityFM"). Lead II ECG and PPG, 30-s windows at 300 Hz, min-max normalized. AUROC 0.9099 (Large), 0.9047 (Huge); their ResNet-18 baseline 0.9097.

**Z-A, label efficiency against PI.** No API calls.
- Budgets: N = 203, 406, 812, and 2,030 (5%, 10%, 20%, and 50% of 4,060), plus the full pool of 4,052. Subsets use W's stratified nested procedure and seeds (`np.random.default_rng([20261311, draw])`, 5 draws).
- Models: ans8_lr (W answers) and ans0_lr (Y answers) at each budget; cnn (`train_vtnet`, seeds 0–2) at each new budget, with the W fits reused at 4,052. DEC0 (8-shot) and DEC0-0 (0-shot) are unfitted.
- Each draw's Challenge score is computed on test at the threshold that maximizes the validation Challenge score; the score is the mean over draws. A record-cluster bootstrap (2,000 draws, seed 0) gives its 95% CI.
- Reading, for each of our models against PI's mean at a fraction: "higher" if PI's mean is below our CI, "comparable" if inside it, "lower" if above it.
- Pre-stated comparisons:
  - ZA1: DEC0 (8 labels) against PI at 20% and at 50%.
  - ZA2: ans8_lr against PI at each fraction.
  - ZA3: DEC0-0 (no labels) against PI at 5%.

**Z-B, matched inputs against QualityFM.** About 1,950 calls.
- Window: the 30 s ending at alarm onset. QualityFM does not state the window position; the real-time convention is assumed.
- Images: ECG lead II and PLETH only, drawn as six 10-s rows in time order (II and PLETH for −30 to −20 s, −20 to −10 s, and −10 to 0 s), with the same scaling, filtering, and 0.2-s grid as `vt_render`. A channel that is absent is drawn as a labeled empty row.
- Task text: W's, with its first two sentences replaced by a description of this layout. The text is fixed in the script.
- Arms DEC8-QF and DEC0-QF: the same 8 calibration alarms rendered the same way for 8-shot, none for 0-shot. The same 21 questions, resolution high, one alarm per call, on validation (thresholds only) and test.
- Reproduction anchor: a 1-D ResNet-18 (BasicBlock [2, 2, 2, 2], widths 64–512, stem kernel 7 stride 2) on lead II and PPG. Inputs are resampled to 300 Hz (9,000 samples), min-max normalized per channel, with zeros for a missing channel. It is trained on the full pool with `train_vtnet`'s recipe, seeds 0–2. Our VTNet on the same two channels is secondary.

**Z-B endpoints.** Test AUROC with a record-cluster bootstrap CI, 2,000 draws, seed 0.
1. ZB1, setup check: if our ResNet-18 CI contains 0.9097, the setups are called matched.
2. ZB2: DEC8-QF against QualityFM-Large's 0.9099. "Higher" if the CI is above 0.9099, "comparable" if it contains it, "lower" if it is below.
3. ZB3: DEC0-QF against 0.9099, with the same reading.

Secondary: Challenge scores at validation thresholds, results on the subset with both channels present, and the cost per call.

No other new API call is authorized by this addendum.

## Addendum 2026-12-14, T: other alarm types with zero labels, frozen before any call on them

Max approved testing whether the approach carries to the other four alarm types of the PhysioNet/CinC 2015 Challenge training set without labels. Script `results/t_types.py`. Stop at $1.

**Population.** The 2015 training set, 409 alarms:
- asystole: 122 (22 true);
- extreme bradycardia: 89 (46 true);
- extreme tachycardia: 140 (131 true);
- ventricular flutter/fibrillation: 58 (6 true).

Windows, conversion, and images are as in X: the 10 s before onset, RESP dropped, `vt_render.render`.

**Decision model, 0-shot only.** The few true or false alarms in some types leave none to spare as prompt examples. Each call holds a type-specific task text, "TARGET ALARM:" and the image at resolution high, and one question: "Look only at the TARGET ALARM. Is this a true <name> alarm rather than a false alarm?" One alarm per call.

The task text follows W's layout: what the image shows, the Challenge definition of the alarm, common causes of false alarms, and the role of the pulse channels. It is fixed verbatim in the script. Definitions:
- asystole: no QRS for at least 4 s;
- extreme bradycardia: heart rate below 40 bpm for 5 consecutive beats;
- extreme tachycardia: heart rate above 140 bpm for 17 consecutive beats;
- VF: a fibrillatory, flutter, or oscillatory waveform for at least 4 s.

**Labeled baseline.** XGBoost (`train_xgb`, seeds 0–2) on the 39 `dsp_features`. Within each type, 5-fold stratified cross-validation (seed 0) gives out-of-fold scores, so each alarm is scored by a model trained on about 80% of that type's labels.

**Primary endpoints.** Bootstrap over alarms (2,000 draws, seed 0), with the same wording rule. Holm over two.
1. T1: decision 0-shot AUROC minus XGBoost cross-validated AUROC, asystole.
2. T2: the same, extreme bradycardia.

**Secondary.** Tachycardia and VF, reported with a warning that they have only 9 false and 6 true alarms. The decision 0-shot AUROC with CI for every type. The mean AUROC over the four types. The VT result from Y (0.882), for reference.

No other new API call is authorized by this addendum.

## Addendum 2026-12-14, S: other vision models on the VTaC test split, frozen before any test-split call

Max approved testing whether the VTaC result depends on the decision model. Script `results/s_models.py`. Stop at $20.

**Models.**
- `gemini-4-hydrogen` (thinking LOW);
- `gemini-3.5-flash-lite` (thinking MINIMAL);
- `gemma-4-31b-it`, an open-weight model, at default settings.

All at temperature 0. A connectivity check on one training-split alarm on 2026-12-14 showed:
- every model accepts the image;
- Gemini's default image resolution gives about 1,090 tokens per image, close to the decision model's high resolution;
- Gemma encodes each image in a fixed 262 tokens, which cannot be changed.

**Calls.** Same images, task text, and 8 calibration alarms as W. "TARGET ALARM:" and the image follow, then one instruction: W's direct question plus "Reply with only a JSON object {"p_true_vt": p} where p is your probability from 0 to 1." The 0-shot arm omits the calibration alarms. One alarm per call, on the 482 test alarms only.

Parsing: the first number after "p_true_vt", clipped to [0, 1]. Up to three retries. A reply still unparseable is scored 0.5 and counted.

**Primary endpoints.** These use `vt_study.cluster_multi` (record clusters, 2,000 draws, seed 0) with the same wording rule. Holm over three.
1. S1: AUROC of Hydrogen 8-shot minus the decision model 8-shot (W).
2. S2: the same for Flash-Lite.
3. S3: the same for Gemma.

**Secondary.**
- Each model's 0-shot arm minus the decision model 0-shot (Y).
- Parse failures.
- The share of tied scores.
- Input, output, and thinking tokens, and dollars per 1,000 alarms. Gemma's price is not listed and is recorded as $0.
- Median latency.

No other new API call is authorized by this addendum.

## Addendum 2026-12-14, R: a CNN taught by the decision model, with no expert labels, frozen before any training

Max approved testing the decision model as a label source for an on-device CNN. No API calls: every teacher label already exists. Script `results/r_distill.py`; training and analysis run in separate processes.

**Teachers.** Soft labels for all 4,052 pool alarms. No expert label is used.
- T8: the decision model's 8-shot direct probability (W calls). This uses the 8 expert labels in its prompt.
- T0: the 0-shot direct probability (Y calls). This uses no expert label at all.

**Students.** `vt_cnn.VTNet` on `vt_baselines.cnn_input`, trained with `train_vtnet` (W recipe, seeds 0–2) on the soft labels with binary cross-entropy. Early stopping uses the internal 15% split scored against the teacher labels. Probabilities are averaged over seeds.

**Fine-tuned students (secondary).** Each T8 student, seed s, is fine-tuned with `train_vtnet(init=its weights, lr=1e-4)` on N = 100 and N = 250 expert labels. These are W's subsets, 5 draws each.

**Evaluation.**
- VTaC test AUROC, using record-cluster `cluster_multi` (2,000 draws, seed 0) with the same wording rule.
- External: AUROC on the 341 VT alarms of the 2015 set.
- Challenge score at validation-chosen thresholds. The validation expert labels are used for this threshold only.

**Primary endpoints, VTaC test.** Holm over three.
1. R1: AUROC of student-T8 minus the CNN trained on expert labels (W, 4,052).
2. R2: student-T0 minus the same CNN.
3. R3: student-T8 minus its teacher (the 8-shot decision model).

**Secondary.**
- The fine-tuned students at N = 100 and 250 against W's CNN from scratch and against ans8_lr at the same N.
- Student-T8 against W's CNN at every budget.
- AUROC on the external set.
- Challenge scores.

No API call is authorized by this addendum.

## Addendum 2026-12-14, P, J, H, N: robustness, expert agreement, missed alarms, and label selection, frozen before any computation

Max approved four follow-ups. Each uses the VTaC test split, or the alarms named below, with the same statistics as W (record-cluster bootstrap, 2,000 draws, seed 0). Scripts: `results/p_sensitivity.py`, `results/j_agreement.py`, `results/h_misses.py`, `results/n_active.py`.

**P: sensitivity to the examples and the wording.** About 2,410 calls, stop at $4. Decision 1, resolution high, direct question only, one alarm per call, on the 482 test alarms.
- Arms C1, C2, C3: three new calibration sets. Each has 4 true and 4 false training alarms with a usable PLETH channel, excluding the original 8, drawn with seeds 20261320, 20261321, and 20261322, in true/false alternation. W's task text.
- Arm PARA: a paraphrase of W's task text with the same content, fixed in the script, and the original 8 alarms.
- Arm MIN: only the description of the image (the first two sentences of W's text), with no definition of VT, no false-alarm causes, and no pulse hint. The original 8 alarms.
- Endpoints: each arm's AUROC minus W's 8-shot, with Holm over five. The examples are called robust if C1–C3 are each equivalent (±0.03) to W.
- Secondary: the standard deviation of AUROC over the four example sets.

**J: agreement with individual experts.** No calls. Data: `event_label_per_annotator.csv` (VTaC v1.1), first-round (non-adjudication) TRUE and FALSE labels.
- Alarms: the training pool and the test split (4,534) that have exactly two first-round TRUE/FALSE labels from two different annotators.
- The model's binary call uses the 8-shot direct probability at the threshold that maximizes Cohen's kappa with the final label on the validation split.
- κ_EE is Cohen's kappa between the two experts. κ_ME is Cohen's kappa between the model and an expert, pooled over both experts' labels.
- Endpoint J1: κ_ME minus κ_EE. Equivalent within ±0.05, different if the CI excludes 0, otherwise inconclusive.
- Secondary: J1 on the test split alone; per-annotator kappas for the two main annotators; model AUROC on alarms decided unanimously and on adjudicated alarms.

**H: what the model misses.** No calls. The 8-shot decision model on the test split, at W's frozen validation-TPR95 threshold.
- Missed means a true alarm scored below the threshold; caught means at or above it.
- Missed and caught are compared on: the share adjudicated; the share with PLETH; the share with ABP; the answers to "run of five or more wide QRS", "ECG dominated by noise", "pulses continue regularly", and "QRS narrow throughout"; and the signal features fastest five-beat rate and QRS width proxy.
- Tests: Fisher exact for shares, Mann–Whitney for continuous measures. Descriptive only.
- Figure: the 4 lowest-scoring missed true alarms and the 4 highest-scoring false alarms.

**N: letting the decision model choose which alarms experts label.** No calls.
- Selection on the pool of 4,052, using the 8-shot probability p and no labels:
  - UNC: the N alarms with the largest p(1 − p).
  - STRAT: N/10 alarms drawn at random from each decile of p, 5 draws, seeds [20261330, draw].
  - RAND: W's stratified random subsets, using the existing fits.
- For N = 100, 250, and 1,000, a CNN from scratch (`train_vtnet`, seeds 0–2) is trained on the selected alarms' expert labels.
- Endpoints: N1, UNC minus RAND at 250; N2, STRAT minus RAND at 250. Holm over two.
- Secondary: the other N; and R's fine-tuned T8 student, fine-tuned on UNC-selected alarms instead of random ones, at 100 and 250.

No other new API call is authorized by this addendum.
