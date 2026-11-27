import os
from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
IMG_SIZE = (224, 224)

model = load_model("model/trained_model.keras")

# Load class indices
index_to_class = {}
with open("model/class_indices.txt", "r") as f:
    for line in f:
        idx, label = line.strip().split(":")
        cancer_type, stage = label.split("|")
        index_to_class[int(idx)] = (cancer_type, stage)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return "No file uploaded", 400

    file = request.files['image']
    if file.filename == '':
        return "No selected file", 400

    # Save the file
    image_filename = file.filename
    image_path = os.path.join(UPLOAD_FOLDER, image_filename)
    file.save(image_path)

    # Preprocess image
    img = load_img(image_path, target_size=IMG_SIZE)
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)[0]
    predicted_index = np.argmax(predictions)
    confidence = round(100 * np.max(predictions), 2)
    cancer_type, stage = index_to_class.get(predicted_index, ("Unknown", "Unknown"))

    return render_template(
        'result.html',
        image_filename=image_filename,
        cancer_type=cancer_type.strip(),
        stage=stage.strip(),
        confidence=confidence
    )

if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(debug=True)
