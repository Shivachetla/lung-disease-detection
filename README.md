# Lung Disease Prediction

A Flask app that estimates lung disease/cancer risk two ways — a risk-factor
questionnaire (tabular model) and a chest X-ray classifier (CNN) — plus a
**combined assessment** page that fuses both into one verdict.

Overview
--------

- `app.py` — Flask app: home page + three prediction routes (tabular, image, combined).
- `fusion.py` — shared inference helpers: `TabularModel`, `ImageModel`, and the
  late-fusion combiner used by the combined route.
- `train_tabular_model.py` — retrains the tabular model and saves a single
  inference-ready bundle (`tabular_pipeline.pkl`).
- `model_lung.keras` — fine-tuned MobileNet chest X-ray classifier (5 classes).
- `templates/`, `static/` — the UI.
- `work.py` — the original Streamlit prototype. Kept for reference, but it
  still points at the old, unfixed `best_model.pkl` artifact — **use the
  Flask app (`app.py`) going forward**, not this file.

What changed from the original version
----------------------------------------

This revision fixes two real bugs in the original tabular pipeline and adds
a combined/multimodal view:

1. **Scaler was never saved.** Training fit a `StandardScaler` but only
   `joblib.dump`'d the model, so the deployed app fed raw, unscaled slider
   values straight into it. `train_tabular_model.py` now bundles the model,
   scaler, and categorical encoders together in `tabular_pipeline.pkl`.
2. **`Patient Id` was used as a model feature.** It was label-encoded and
   included as an input column, and `work.py` fed it a *new random number
   on every request* (`random.randint(1, 999)`). Worse: this was the single
   biggest predictor the original models found — dropping it drops
   "accuracy" from a reported 96% down to the mid-50s/60s. That 96% was a
   **data leakage artifact**, not real signal; a one-off unique ID cannot
   generalize to a new patient. See "A note on the tabular model's real
   accuracy" below.
3. **New: Combined Assessment page** (`/predict_combined`) runs both models
   on one submission and merges their outputs with a decision-level (late)
   fusion — see `fusion.combine_predictions`.
4. **New: redesigned UI** — all four pages (`/`, `/predict_tabular`,
   `/predict_image`, `/predict_combined`) were rebuilt with a shared design
   system (`static/css/style.css`), live slider labels, a drag-and-drop
   image uploader with preview, and risk-meter result cards.

A note on the tabular model's real accuracy
---------------------------------------------

After removing the `Patient Id` leak, every remaining risk-factor column in
`lung cancer dataset (updated).csv` has **near-zero correlation** with the
`Result` label (`train_tabular_model.py` prints this correlation table on
every run — max |corr| ≈ 0.07). Five-fold cross-validation puts every model
we tried (SVM, Random Forest, XGBoost) at roughly the 55–60% mark, i.e.
close to the 61% majority-class baseline. This is a property of this
specific (likely synthetic) Kaggle dataset, not a bug in this code — no
amount of re-tuning these models recovers the dropped "accuracy," because
the feature-target relationship genuinely isn't there. The training script
now picks among candidates by accuracy *and* by whether their predicted
probabilities actually move in response to different inputs (a model that
always predicts the majority class can "win" on raw accuracy while being
useless in a demo), and the UI should be read with this limitation in mind.

Why "combined" is late fusion, not a jointly-trained network
----------------------------------------------------------------

The risk-factor dataset and the X-ray dataset have no shared patients and
no shared label space (binary cancer risk vs. 5-class disease type) — there
is no way to train one network on paired image+tabular input for the same
person. `/predict_combined` therefore runs the two independent models and
fuses their two output probabilities (a weighted average, default 50/50)
into one risk score — a decision-level/late fusion. This is a legitimate,
published approach for this exact "two unrelated datasets" situation, but
it is not a joint multimodal representation. The UI says so explicitly on
the combined results page.

Quick start
-----------

The original environment on this machine only had Python 3.14 available,
which has no TensorFlow/scikit-learn wheels yet. A `conda` environment
named **`lungapp`** (Python 3.11) was created with everything installed:

```powershell
conda activate lungapp
pip install -r requirements.txt   # already installed in lungapp; re-run after pulling changes
python train_tabular_model.py     # (re)builds tabular_pipeline.pkl — run once
python app.py
```

Then open `http://127.0.0.1:5000/`.

If you're setting this up somewhere else, create your own env the same way:

```bash
conda create -n lungapp python=3.11 -y
conda activate lungapp
pip install -r requirements.txt
python train_tabular_model.py
python app.py
```

Preconditions
-------------

- `model_lung.keras` must be present in the project root (already included).
- `tabular_pipeline.pkl` is generated by `train_tabular_model.py` — run it
  once before starting the app, and re-run it any time
  `lung cancer dataset (updated).csv` changes.
- `best_model.pkl` is the old, unused artifact from the original notebook;
  it's no longer loaded by `app.py` and is kept only for reference.

Privacy and deployment
----------------------

- The dataset contains health-related information — treat it as sensitive
  and remove personally identifiable information before sharing.
- This app is an educational/demo project, not a diagnostic device. Both
  prediction pages and the combined view say so in the UI.
- For production, containerize the app (Docker), pin dependency versions,
  and add monitoring/input validation before exposing it publicly.
