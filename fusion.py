"""Inference helpers for the two unimodal models plus a late-fusion combiner.

Important limitation (read before trusting "combined" output): the tabular
risk-factor model and the X-ray image model are trained on two unrelated
datasets with no shared patients and no shared label space. There is no
paired data available to train a single joint network on both modalities
at once. `combine_predictions` below is therefore a decision-level (late)
fusion of two independently trained models, not a learned multimodal
representation -- it combines two opinions, it does not discover cross-modal
patterns. See README.md for the full rationale.
"""

import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model

TABULAR_PIPELINE_PATH = "tabular_pipeline.pkl"
IMAGE_MODEL_PATH = "model_lung.keras"
IMAGE_SIZE = (224, 224)
IMAGE_CLASS_LABELS = [
    "Bacterial Pneumonia",
    "COVID-19",
    "Normal",
    "Tuberculosis",
    "Viral Pneumonia",
]
NORMAL_CLASS_INDEX = IMAGE_CLASS_LABELS.index("Normal")

# Slider fields shown on the tabular form: (dataframe column, HTML field name, min, max)
# Min/max come from the actual training data range for each column.
SLIDER_FIELDS = [
    ("Air Pollution", "air_pollution", 1, 8),
    ("Alcohol use", "alcohol_use", 1, 8),
    ("Dust Allergy", "dust_allergy", 1, 8),
    ("OccuPational Hazards", "occupational_hazards", 1, 8),
    ("Genetic Risk", "genetic_risk", 1, 7),
    ("chronic Lung Disease", "chronic_lung_disease", 1, 7),
    ("Balanced Diet", "balanced_diet", 1, 7),
    ("Obesity", "obesity", 1, 7),
    ("Smoking", "smoking", 1, 8),
    ("Smoking.1", "smoking_history", 1, 8),
    ("Passive Smoker", "passive_smoker", 1, 8),
    ("Chest Pain", "chest_pain", 1, 9),
    ("Coughing of Blood", "coughing_of_blood", 1, 9),
    ("Fatigue", "fatigue", 1, 9),
    ("Weight Loss", "weight_loss", 1, 8),
    ("Shortness of Breath", "shortness_of_breath", 1, 9),
    ("Wheezing", "wheezing", 1, 8),
    ("Swallowing Difficulty", "swallowing_difficulty", 1, 8),
    ("Swallowing Difficulty.1", "swallowing_difficulty_severe", 1, 8),
    ("Clubbing of Finger Nails", "clubbing_of_finger_nails", 1, 9),
    ("Frequent Cold", "frequent_cold", 1, 7),
    ("Dry Cough", "dry_cough", 1, 7),
    ("Snoring", "snoring", 1, 7),
]


def risk_band(score: float) -> str:
    if score < 0.33:
        return "Low"
    if score < 0.66:
        return "Moderate"
    return "High"


def parse_tabular_form(form) -> dict:
    """Build the raw-feature dict a TabularModel expects from a Flask request.form."""
    raw = {
        "Age": float(form["age"]),
        "Gender": form["gender"],
        "Level": form["level"],
    }
    for column, field_name, _lo, _hi in SLIDER_FIELDS:
        raw[column] = float(form[field_name])
    return raw


class TabularModel:
    def __init__(self, path: str = TABULAR_PIPELINE_PATH):
        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.scaler = bundle["scaler"]
        self.encoders = bundle["encoders"]
        self.feature_columns = bundle["feature_columns"]
        self.model_name = bundle.get("model_name", "model")

    def predict(self, raw_inputs: dict) -> dict:
        row = dict(raw_inputs)
        for column, encoder in self.encoders.items():
            row[column] = int(encoder.transform([row[column]])[0])
        frame = pd.DataFrame([row], columns=self.feature_columns)
        scaled = self.scaler.transform(frame)
        probability = self._predict_proba(scaled)
        return {
            "probability": probability,
            "label": "Elevated Lung Cancer Risk" if probability >= 0.5 else "Low Lung Cancer Risk",
            "risk_level": risk_band(probability),
            "model_name": self.model_name,
        }

    def _predict_proba(self, scaled) -> float:
        if hasattr(self.model, "predict_proba"):
            return float(self.model.predict_proba(scaled)[0][1])
        return float(self.model.predict(scaled)[0])


class ImageModel:
    def __init__(self, path: str = IMAGE_MODEL_PATH):
        self.model = load_model(path)

    def predict(self, pil_image) -> dict:
        image = pil_image.convert("RGB").resize(IMAGE_SIZE)
        array = np.expand_dims(np.array(image), axis=0)
        array = preprocess_input(array)
        probs = self.model.predict(array, verbose=0)[0]

        class_probabilities = {
            label: float(prob) for label, prob in zip(IMAGE_CLASS_LABELS, probs)
        }
        top_index = int(np.argmax(probs))
        disease_probability = float(1 - probs[NORMAL_CLASS_INDEX])
        predicted_class = IMAGE_CLASS_LABELS[top_index]
        is_healthy = top_index == NORMAL_CLASS_INDEX

        return {
            "predicted_class": predicted_class,
            "class_probabilities": class_probabilities,
            "disease_probability": disease_probability,
            "label": "Healthy Lungs" if is_healthy else f"Signs of {predicted_class}",
            "risk_level": risk_band(disease_probability),
            "is_healthy": is_healthy,
        }


def combine_predictions(tabular_result: dict, image_result: dict, tabular_weight: float = 0.5) -> dict:
    """Decision-level (late) fusion -- see module docstring for the caveat."""
    image_weight = 1 - tabular_weight
    combined_score = (
        tabular_weight * tabular_result["probability"]
        + image_weight * image_result["disease_probability"]
    )

    flagged_by = []
    if tabular_result["probability"] >= 0.5:
        flagged_by.append("Risk-factor model")
    if image_result["disease_probability"] >= 0.5:
        flagged_by.append("X-ray image model")

    return {
        "combined_score": combined_score,
        "risk_level": risk_band(combined_score),
        "flagged_by": flagged_by,
        "models_agree": len(flagged_by) in (0, 2),
    }
