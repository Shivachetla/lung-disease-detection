from flask import Flask, render_template, request
from PIL import Image

from fusion import SLIDER_FIELDS, ImageModel, TabularModel, combine_predictions, parse_tabular_form

app = Flask(__name__)

tabular_model = TabularModel()
image_model = ImageModel()

GENDER_OPTIONS = ["Male", "Female"]
LEVEL_OPTIONS = ["Low", "Medium", "High"]


def build_form_context(form=None):
    """Default/sticky values for the tabular form fields."""
    values = {field: (form[field] if form else 5) for _, field, _, _ in SLIDER_FIELDS}
    return {
        "slider_fields": SLIDER_FIELDS,
        "gender_options": GENDER_OPTIONS,
        "level_options": LEVEL_OPTIONS,
        "age": form["age"] if form else 45,
        "gender": form["gender"] if form else GENDER_OPTIONS[0],
        "level": form["level"] if form else LEVEL_OPTIONS[1],
        "values": values,
    }


@app.route("/")
def home():
    return render_template("index.html", active="home")


@app.route("/predict_tabular", methods=["GET", "POST"])
def predict_tabular():
    context = build_form_context(request.form if request.method == "POST" else None)
    result = None
    if request.method == "POST":
        raw_inputs = parse_tabular_form(request.form)
        result = tabular_model.predict(raw_inputs)
    return render_template("predict_tabular.html", active="tabular", result=result, **context)


@app.route("/predict_image", methods=["GET", "POST"])
def predict_image():
    result = None
    error = None
    if request.method == "POST":
        file = request.files.get("file")
        if file and file.filename:
            image = Image.open(file)
            result = image_model.predict(image)
        else:
            error = "Please choose an X-ray image to upload."
    return render_template("predict_image.html", active="image", result=result, error=error)


@app.route("/predict_combined", methods=["GET", "POST"])
def predict_combined():
    context = build_form_context(request.form if request.method == "POST" else None)
    tabular_result = None
    image_result = None
    combined_result = None
    error = None

    if request.method == "POST":
        file = request.files.get("file")
        if not file or not file.filename:
            error = "Please upload an X-ray image as well as the risk-factor details."
        else:
            raw_inputs = parse_tabular_form(request.form)
            tabular_result = tabular_model.predict(raw_inputs)
            image = Image.open(file)
            image_result = image_model.predict(image)
            combined_result = combine_predictions(tabular_result, image_result)

    return render_template(
        "predict_combined.html",
        active="combined",
        tabular_result=tabular_result,
        image_result=image_result,
        combined_result=combined_result,
        error=error,
        **context,
    )


if __name__ == "__main__":
    app.run(debug=True)
