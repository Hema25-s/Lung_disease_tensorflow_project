from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import os
from werkzeug.utils import secure_filename

import os
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "lungs_disease_cnn.keras"
)

print("Model path:", MODEL_PATH)
print("Model exists:", os.path.exists(MODEL_PATH))

model = load_model(MODEL_PATH)
app = Flask(__name__, template_folder='Templates')

# Load trained CNN model
model = load_model('lungs_disease_cnn.keras')
# Skin disease classes based on your folder structure
class_names = [
    'NORMAL',
    'PNEUMONIA'
]

# Upload folder
upload_folder = 'static/uploads'
os.makedirs(upload_folder, exist_ok=True)

app.config['upload_folder'] = upload_folder


@app.route('/', methods=['GET', 'POST'])
def home():

    prediction = None
    image_path = None

    if request.method == 'POST':

        file = request.files['image']

        if file and file.filename:

            filename = secure_filename(file.filename)

            filepath = os.path.join(
                app.config['upload_folder'],
                filename
            )

            file.save(filepath)

            img = Image.open(filepath)

            img = img.resize((128, 128))

            img = np.array(img, dtype=np.float32)

            # Use this if your model was trained with /255 scaling
            img = img / 255.0

            img = img.reshape(1, 128, 128, 1)

            result = model.predict(img, verbose=0)

            print("Class names:", class_names)

            print("Prediction probabilities:", result[0])

            predicted_index = np.argmax(result[0])

            prediction = class_names[predicted_index]

            print("Predicted index:", predicted_index)

            print("Predicted type:", prediction)

            image_path = '/' + filepath.replace('\\', '/')

    return render_template(
        "index.html",
        prediction=prediction,
        image_path=image_path
    )


if __name__ == "__main__":

    app.run(debug=True)




