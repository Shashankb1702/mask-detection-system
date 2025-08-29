import os
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import numpy as np
import cv2
from tensorflow import keras

app = Flask(__name__)

# --- Load Model ---
try:
    model = keras.models.load_model('my_face_mask_model.h5')
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    # Dummy model for testing (not usable for actual prediction)
    model = keras.Sequential([
        keras.layers.Flatten(input_shape=(128, 128, 3)),
        keras.layers.Dense(70, activation='relu'),
        keras.layers.Dense(70, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    print("⚠️ Dummy model created. Please load a real trained model!")

# --- Configuration for file uploads ---
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# --- Routes ---
@app.route('/')
def index():
    return render_template('index.html')  # You must have a 'templates/index.html' file

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            # Load and preprocess the image
            input_img = cv2.imread(filepath)
            if input_img is None:
                return jsonify({'error': 'Invalid image file'}), 400

            input_image_resize = cv2.resize(input_img, (128, 128))
            input_image_resize = input_image_resize / 255.0  # Normalize

            image_reshape = np.reshape(input_image_resize, (1, 128, 128, 3))

            # Prediction
            prediction = model.predict(image_reshape)
            probability = float(prediction[0][0])

            if probability > 0.5:
                prediction_text = "The person is wearing a mask."
            else:
                prediction_text = "The person is NOT wearing a mask."

            # Clean up uploaded file
            os.remove(filepath)

            return jsonify({
                'prediction_text': prediction_text,
                'confidence': probability
            })

        except Exception as e:
            print(f"Prediction error: {e}")
            return jsonify({'error': str(e)}), 500

    return jsonify({'error': 'Invalid file type'}), 400

if __name__ == '__main__':
    app.run(debug=True)
