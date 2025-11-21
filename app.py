from flask import Flask, render_template, request, send_from_directory
from ultralytics import YOLO
import os
import cv2
import uuid

# --- Setup Flask ---
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["RESULT_FOLDER"] = "static/results"

# --- Load Model ---
model = YOLO("yolov8n.pt")  # pastikan file ini ada di root folder

# --- Ensure folders exist ---
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["RESULT_FOLDER"], exist_ok=True)

# --- Home Page ---
@app.route("/")
def index():
    return render_template("index.html")

# --- Upload & Predict ---
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return "No file uploaded", 400

    file = request.files["file"]

    if file.filename == "":
        return "No filename", 400

    # Simpan file dengan nama unik
    filename = str(uuid.uuid4()) + ".jpg"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    # Prediksi menggunakan YOLO
    results = model.predict(filepath, save=False)
    annotated_img = results[0].plot()

    # Hitung persentase objek terdeteksi
    total_area = annotated_img.shape[0] * annotated_img.shape[1]
    detected_area = sum([box[2] * box[3] for box in results[0].boxes.xywh.cpu().numpy()])
    percentage = (detected_area / total_area) * 100 if total_area > 0 else 0

    # Simpan hasil gambar
    result_filename = "result_" + filename
    result_path = os.path.join(app.config["RESULT_FOLDER"], result_filename)
    cv2.imwrite(result_path, cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR))

    return render_template(
        "index.html",
        uploaded_image=filepath,
        result_image=result_path,
        percentage=f"{percentage:.2f}%"
    )

# --- Static Image Access ---
@app.route("/static/<path:filename>")
def static_file(filename):
    return send_from_directory("static", filename)

# --- Run Flask (for local debug) ---
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=True)
