from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2
import os
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# -----------------------------
# Load model (Functional)
# -----------------------------
inputs = tf.keras.Input(shape=(64, 64, 3))
x = tf.keras.layers.Conv2D(32, (3, 3), activation='relu', name="last_conv")(inputs)
x = tf.keras.layers.MaxPooling2D()(x)
x = tf.keras.layers.Flatten()(x)
x = tf.keras.layers.Dense(128, activation='relu')(x)
outputs = tf.keras.layers.Dense(5, activation='softmax')(x)
model = tf.keras.Model(inputs, outputs)

model.load_weights("model/skin.h5")

CLASS_NAMES = [
    "Actinic Keratosis",
    "Dermatofibroma",
    "Melanoma",
    "Seborrheic Keratosis",
    "Squamous Cell Carcinoma"
]

# -----------------------------
# Grad-CAM function
# -----------------------------
def generate_gradcam(img_array, img_path):
    grad_model = tf.keras.models.Model(
        model.inputs,
        [model.get_layer("last_conv").output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array)
        class_idx = tf.argmax(preds[0])
        loss = preds[:, class_idx]

    grads = tape.gradient(loss, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_out = conv_out[0]
    heatmap = conv_out @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-8
    heatmap = heatmap.numpy()

    # 🔹 Read original image (FULL SIZE)
    original_img = cv2.imread(img_path)
    h, w, _ = original_img.shape

    # 🔹 Resize heatmap to ORIGINAL image size
    heatmap = cv2.resize(heatmap, (w, h))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # 🔹 Overlay on original image
    overlay = cv2.addWeighted(original_img, 0.6, heatmap, 0.4, 0)

    result_path = os.path.join(RESULT_FOLDER, "gradcam.jpg")
    cv2.imwrite(result_path, overlay)

    return "/" + result_path

# -----------------------------
# Routes
# -----------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]
        if file:
            img_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(img_path)
            uploaded_image = "/"+ img_path

            img = image.load_img(img_path, target_size=(64, 64))
            img_array = image.img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            preds = model.predict(img_array)[0]
            class_idx = np.argmax(preds)
            confidence = preds[class_idx] * 100

            gradcam_path = generate_gradcam(img_array, img_path)

            return render_template(
                "index.html",
                prediction=CLASS_NAMES[class_idx],
                confidence=f"{confidence:.2f}",
                gradcam=gradcam_path,
                uploaded_image=uploaded_image
            )

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
