# IoT Attack Detection on CICIoT2023

EPI Digital School - AI1 mini-project, Topic 2 (IoT / IIoT attack detection). Binary detection (benign vs attack) and 8-class family
classification of IoT flows with a leak-controlled pipeline, four models (logistic regression baseline, Random Forest, LightGBM, XGBoost),
security-specific analysis, SHAP explainability and a latency / compression benchmark.

## Install
Python 3.10+ (developed on 3.14).
```
pip install -r requirements.txt
```
XGBoost uses the GPU when CUDA is available (a one-time probe in `src/train.py` falls back to CPU).

## Data
CICIoT2023 (Neto et al., "CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment", Sensors 23(13), 2023),
pre-split train / validation / test CSVs, about 2.3 GB, not committed. Source page: https://www.unb.ca/cic/datasets/iotdataset-2023.html
Save the files as `data/ciciot/train.csv`, `validation.csv`, `test.csv`.

## Reproduce
```
python src/run.py                  # all steps, about 1.5 h; tables and figures in results/
python src/demo.py                 # live demo: scores sampled flows with the frozen models
python src/report.py               # report.pdf in deliverables/
jupyter notebook notebooks/        # 01_eda_and_baseline.ipynb: EDA and baseline (needs the processed data)
```
Run one file with `python src/run.py train` (prepare, train, evaluate, analysis, report) or one step with e.g. `python src/train.py tune`.
Seed fixed (42). Stage 04 is resumable: delete `results/tuning/` to redo the tuning.

## Protocol
- Provider split (no timestamps in the data, so no time-aware split). Exact duplicates removed inside each split, then validation / test flows also present in train removed (about 29%).
- Scaler, feature selection and resampling fitted on train only; hyper-parameters tuned on validation only (503k-row stratified subsample, random search).
- Test set read once, in `src/evaluate.py`, after the model choice is frozen in `results/chosen.json`.
- Metrics: Precision, Recall, F1, PR-AUC (benign class is informative; attacks are 97% of flows), ROC-AUC, confusion matrices, detection at fixed false-alarm rate.

## Structure
- `data/ciciot/` raw CSVs (not committed) and `processed/` (generated)
- `notebooks/` EDA and baseline notebook
- `src/` code: `data.py`, `models.py`, `metrics.py` (helpers); `prepare.py`, `train.py`, `evaluate.py`, `analysis.py`, `report.py` (steps); `run.py`, `demo.py`
- `results/` metrics, figures and `models/` (generated)
- `deliverables/` report (PDF) and slides (PowerPoint)
- `STUDENT_GUIDE.pptx` requirements checklist and what is left to do
- `PROJECT_EXPLAINED.pptx` walkthrough of the project for the defense (problem, tools, steps, results, likely questions)

Edit `AUTHOR` in `src/report.py` to change the name on the report.

## Ethics / AI usage
Public research dataset only; no attacks were generated and the features contain no personal data. Built with an AI coding assistant (Claude, omp CLI)
for code, experiments and drafting; see the AI-usage declaration in the report. References must be verified by the author.
