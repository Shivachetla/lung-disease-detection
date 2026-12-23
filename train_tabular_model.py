"""Train the tabular lung-cancer risk model and save one inference-ready bundle.

Fixes two bugs in the original pipeline (see project-final.ipynb / work.py):
  1. The StandardScaler fit during training was never saved, so the Flask/
     Streamlit apps fed unscaled slider values straight into the model.
  2. 'Patient Id' was label-encoded and used as a model feature, so a brand
     new patient's prediction depended on an arbitrary/random ID string.

This script bundles the fitted model, scaler, and categorical encoders into
a single joblib file (`tabular_pipeline.pkl`) so inference code can't drift
out of sync with training again.
"""

import joblib
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

CSV_PATH = "lung cancer dataset (updated).csv"
OUTPUT_PATH = "tabular_pipeline.pkl"

FEATURE_COLUMNS = [
    "Age", "Gender", "Air Pollution", "Alcohol use", "Dust Allergy",
    "OccuPational Hazards", "Genetic Risk", "chronic Lung Disease",
    "Balanced Diet", "Obesity", "Smoking", "Smoking.1", "Passive Smoker",
    "Chest Pain", "Coughing of Blood", "Fatigue", "Weight Loss",
    "Shortness of Breath", "Wheezing", "Swallowing Difficulty",
    "Swallowing Difficulty.1", "Clubbing of Finger Nails", "Frequent Cold",
    "Dry Cough", "Snoring", "Level",
]
CATEGORICAL_COLUMNS = ["Gender", "Level"]


def load_and_clean(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    data = data[FEATURE_COLUMNS + ["Result"]].copy()
    for col in data.columns:
        if is_numeric_dtype(data[col]):
            data[col] = data[col].fillna(data[col].mean())
        else:
            data[col] = data[col].fillna(data[col].mode()[0])
    return data


# A model whose predicted probabilities barely move across different inputs is
# useless in an interactive demo even if its accuracy looks fine (on this
# dataset the risk-factor columns carry almost no real signal -- see the
# correlation printout below -- so a model can "win" on accuracy by
# collapsing to an almost-constant majority-class prediction). Candidates
# with near-zero probability spread are deprioritized in favor of one that
# actually responds to the inputs.
MIN_PROBA_STD = 0.03


def main() -> None:
    data = load_and_clean(CSV_PATH)

    print("Correlation of each risk-factor column with Result (sanity check):")
    correlations = data[FEATURE_COLUMNS + ["Result"]].copy()
    for col in CATEGORICAL_COLUMNS:
        correlations[col] = LabelEncoder().fit_transform(correlations[col])
    print(correlations.corr(numeric_only=True)["Result"].drop("Result").sort_values(key=abs, ascending=False))
    print()

    encoders = {}
    for col in CATEGORICAL_COLUMNS:
        encoder = LabelEncoder()
        data[col] = encoder.fit_transform(data[col])
        encoders[col] = encoder

    X = data[FEATURE_COLUMNS]
    y = data["Result"].astype(int)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    # Fit the scaler on the training split only (the original notebook fit it
    # on the full dataset before splitting, which leaks validation/test
    # statistics into training).
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "SVM": SVC(probability=True, random_state=42),
        "RandomForest": RandomForestClassifier(random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
    }
    param_grid = {
        "SVM": {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]},
        "RandomForest": {"n_estimators": [100, 200], "max_depth": [5, 10]},
        "XGBoost": {"learning_rate": [0.01, 0.1], "n_estimators": [100, 200]},
    }

    candidates = []
    for name, model in models.items():
        grid = GridSearchCV(model, param_grid[name], cv=5, scoring="accuracy")
        grid.fit(X_train_scaled, y_train)
        fitted = grid.best_estimator_
        val_accuracy = accuracy_score(y_val, fitted.predict(X_val_scaled))
        proba_std = float(fitted.predict_proba(X_val_scaled)[:, 1].std())
        print(
            f"{name}: val accuracy = {val_accuracy:.4f}, "
            f"probability std = {proba_std:.4f} (best params: {grid.best_params_})"
        )
        candidates.append({"name": name, "model": fitted, "accuracy": val_accuracy, "proba_std": proba_std})

    responsive = [c for c in candidates if c["proba_std"] >= MIN_PROBA_STD]
    pool = responsive or candidates
    chosen = max(pool, key=lambda c: c["accuracy"])
    best_model, best_name, best_accuracy = chosen["model"], chosen["name"], chosen["accuracy"]
    if not responsive:
        print("\nWarning: every candidate's predictions were nearly constant; "
              "picking the least-degenerate one anyway.")

    y_pred = best_model.predict(X_test_scaled)
    print(f"\nSelected model: {best_name} (validation accuracy {best_accuracy:.4f})")
    print(classification_report(y_test, y_pred))
    print(f"Test accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(
        "\nNote: the risk-factor columns show near-zero correlation with Result "
        "in this dataset (see printout above), so accuracy close to the majority-"
        "class baseline is expected -- it is not a bug in this pipeline."
    )

    bundle = {
        "model": best_model,
        "model_name": best_name,
        "scaler": scaler,
        "encoders": encoders,
        "feature_columns": FEATURE_COLUMNS,
    }
    joblib.dump(bundle, OUTPUT_PATH)
    print(f"\nSaved inference pipeline to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
