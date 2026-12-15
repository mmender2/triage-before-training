# Triage Before Training

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25218303.svg)](https://doi.org/10.5281/zenodo.25218303)

This repository holds the code, results, and paper for **Triage Before Training: A Vision Model Labels ICU Alarms So On-Device Filters Need Few Expert Labels** (Max Mender, 2026). The paper is [`paper/paper.pdf`](paper/paper.pdf).

Most ventricular tachycardia (VT) alarms from ICU bedside monitors are false. Filters that suppress them work well, but they need thousands of expert-labeled alarms. We use a vision model as a **labeler**:

1. A vision model sees eight expert-labeled example alarms.
2. It labels every alarm in the training set, for about $1 per 1,000 alarms.
3. A small CNN, trained only on those labels, runs on the device.

The vision model never runs at the bedside.

## Results

VTaC official test split, 482 alarms. All primary analyses were pre-registered (see [`PREREGISTRATION.md`](PREREGISTRATION.md)).

| Model | Expert labels | Test AUROC |
|---|---|---|
| CNN trained on the decision model's labels | 8 (in the prompt) | 0.951 |
| The same CNN, fine-tuned | 250 + 8 | 0.957, equivalent to the line below |
| CNN trained on expert labels | 4,052 | 0.972 |
| Decision model alone, 8-shot / 0-shot | 8 / 0 | 0.945 / 0.897 |
| Frontier model (Gemini 4 Hydrogen) alone, 0-shot | 0 | 0.959 |

- On 341 external alarms (PhysioNet/CinC 2015), the student CNN scored 0.957.
- The decision model is robust to the choice of examples: three other sets of eight scored 0.941–0.952.
- With no labels at all, it ranks asystole and bradycardia alarms at about 0.92.
- **Limits:** as a single rater it agrees with experts less than experts agree with each other (κ 0.65 against 0.83), and with all labels a purpose-built CNN is still best.

**This is research code. It is not a medical device and is not validated for clinical use.**

## Layout

```
src/        all code (see below)
results/    model call logs (*.jsonl), analysis outputs (*.json, *.csv), cost ledger
results/predictions/   saved CNN outputs and the student weights (*.npz, *.pt)
paper/      paper.tex, generated macros, figures, bibliography, PDF
data/       downloaded by the fetch scripts; not committed
```

| Script | Role |
|---|---|
| `common.py` | shared helpers: Decision 1 client, statistics, XGBoost |
| `vt_fetch.py`, `fetch_c2015.py`, `x_c2015.py convert-all`, `z_compare.py fetch` | data download and conversion |
| `vt_render.py`, `vt_baselines.py`, `vt_cnn.py` | alarm images, signal features, CNN |
| `vt_pilot.py`, `vt_pilot_analyze.py` | validation pilot; holds the prompt and questions |
| `vt_calls.py`, `vt_study_cnn.py`, `vt_study.py` | W: the decision model on VTaC, against expert-label baselines |
| `x_c2015.py`, `x_cnn.py` | X: external test on the 2015 Challenge VT alarms |
| `y_zeroshot.py` | Y: zero prompt examples |
| `z_compare.py`, `z_cnn.py` | Z: comparisons with published methods |
| `s_models.py` | S: other vision models |
| `t_types.py` | T: other alarm types |
| `r_distill.py` | R: CNNs taught by the decision model (the pipeline) |
| `p_sensitivity.py`, `j_agreement.py`, `h_misses.py`, `n_active.py` | robustness, expert agreement, missed alarms, label selection |
| `verify_vt.py` | 47 independent re-checks of the headline numbers and the data |
| `score_alarms.py` | run the student CNN on your own alarms |
| `macros.py`, `make_figures.py` | every number and figure in the paper |

## Run the filter on your own alarms

`src/score_alarms.py` runs the student CNN, trained only on the vision model's labels, on your own alarms. It runs locally on CPU and needs no API key or internet, and no data leaves your machine.

1. Save one `.npz` per alarm with three arrays:
   - `x`: shape (samples, channels), covering at least the 10 s before onset;
   - `names`: the channel names, for example `II`, `V`, `PLETH`, `ABP`;
   - `fs`: the sampling rate in Hz.
2. Optionally, add a `labels.csv` with columns `alarm_id,label`.
3. Run:

```bash
python src/score_alarms.py --alarms my_alarms/ --labels labels.csv --out vt_scores/
```

You get a score per alarm, and keep/suppress decisions at two operating points frozen on VTaC validation (`results/student_thresholds.json`). With labels, you also get AUROC, sensitivity, and the share of false alarms suppressed.

Scoring the VTaC test alarms this way reproduces the paper's AUROC (0.951) exactly. At the operating point frozen for 95% sensitivity, it caught 135 of 137 true VT alarms on VTaC test and suppressed 70% of false alarms (exploratory).

## Reproduce the paper

This needs no API key and no data download.

```bash
pip install -r requirements.txt      # Python 3.12
make paper                           # regenerates paper/macros.tex from results/ and builds the PDF (needs tectonic)
```

## Re-check the results

This needs the data, about 900 MB from PhysioNet.

```bash
make data                            # VTaC v1.1 alarm windows, per-annotator labels, and the 2015 Challenge training set
make verify                          # recomputes the headline numbers with separate code; prints PASS/FAIL
make figures                         # redraws the figures
```

Every analysis script reruns from the committed call logs and predictions without model calls, e.g. `python src/vt_study.py` or `python src/r_distill.py analyze`.

## Rerun the experiments

This needs an API key and costs money. Copy `.env.example` to `.env` and set `GEMINI_API_KEY`. The model calls in the paper cost $25.29 in total (`results/cost_ledger.csv`). The scripts resume from their call logs, so delete or move a log before rerunning from scratch. Models are versioned by their provider, and new calls may not match the committed logs exactly; the committed logs are the record behind the paper.

The order follows the plans in `PREREGISTRATION.md`: the pilot (`vt_pilot.py`), then W, X, Y, Z, S, T, R, and finally P, J, H, N.

## Data and licenses

- **Code:** MIT (see `LICENSE`).
- **VTaC v1.1** (Lehman et al., PhysioNet, [doi:10.13026/jg2e-tf67](https://doi.org/10.13026/jg2e-tf67)): CC BY-SA 4.0. Files in `results/` that contain VTaC alarm identifiers and labels are derived from it and are shared under the same license.
- **PhysioNet/CinC Challenge 2015** (Clifford et al.): ODC-BY 1.0.

No waveforms are stored here; they are downloaded from PhysioNet. `results/u_burst.json`, the batch-effect numbers quoted in the Methods, comes from companion experiments on PPG and Fashion-MNIST that are not part of this repository.

## Citation

```bibtex
@misc{mender2026triage,
  title  = {Triage Before Training: A Vision Model Labels {ICU} Alarms So On-Device Filters Need Few Expert Labels},
  author = {Mender, Max},
  year   = {2026},
  doi    = {10.5281/zenodo.25218303},
  url    = {https://doi.org/10.5281/zenodo.25218303},
  note   = {https://github.com/mmender2/triage-before-training}
}
```
