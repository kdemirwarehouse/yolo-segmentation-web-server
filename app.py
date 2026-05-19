from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
from ultralytics import YOLO
import os
from werkzeug.utils import secure_filename
import base64

app = Flask(__name__)

# ── Config ──────────────────────────────────────────────
UPLOAD_FOLDER    = "uploads"
ALLOWED_EXTENSIONS = {"png", "jpeg", "jpg", "gif", "bmp"}
MAX_FILE_SIZE    = 10 * 1024 * 1024  # 10 MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("static", exist_ok=True)

app.config["UPLOAD_FOLDER"]      = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

# ── Model ────────────────────────────────────────────────
MODEL_PATH = "weights/yolo11m-seg.pt"
model = YOLO(MODEL_PATH)

np.random.seed(42)
COLORS = np.random.randint(0, 255, (80, 3), dtype="uint8")


# ── Helpers ──────────────────────────────────────────────
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_data(img, model):
    h, w, _ = img.shape
    results  = model.predict(source=img.copy(), save=False, save_txt=False)
    result   = results[0]

    if result.masks is None:
        return [], [], [], [], {}

    class_names = result.names
    seg_contours = []
    for seg in result.masks.xyn:
        seg[:, 0] = seg[:, 0] * w
        seg[:, 1] = seg[:, 1] * h
        seg_contours.append(np.array(seg, dtype=np.int32))

    bboxes    = np.array(result.boxes.xyxy.cpu(), dtype="int")
    class_ids = np.array(result.boxes.cls.cpu(),  dtype="int")
    scores    = np.array(result.boxes.conf.cpu(),  dtype="float").round(2)
    return bboxes, class_ids, seg_contours, scores, class_names


def process_image(img):
    font = cv2.FONT_HERSHEY_SIMPLEX
    boxes, class_ids, seg_contours, scores, class_names = extract_data(img, model)

    if len(boxes) == 0:
        return img, []

    overlay         = img.copy()
    detected_objects = []

    for box, class_id, seg_contour, score in zip(boxes, class_ids, seg_contours, scores):
        xmin, ymin, xmax, ymax = box
        color      = [int(c) for c in COLORS[class_id]]
        class_name = class_names[class_id]
        label      = f"{class_name}:{score}"

        cv2.fillPoly(overlay, [seg_contour], color)
        cv2.polylines(img, [seg_contour], True, color, 2)

        (lw, lh), baseline = cv2.getTextSize(label, font, 0.5, 1)
        label_ymin = max(ymin, lh + 10)

        cv2.rectangle(img,
                      (xmin, label_ymin - lh - 10),
                      (xmin + lw, label_ymin + baseline - 10),
                      color, cv2.FILLED)
        cv2.putText(img, label, (xmin, label_ymin - 5), font, 0.5, (255, 255, 255), 1)

        detected_objects.append({
            "class":      class_name,
            "confidence": float(score),
            "bbox":       [int(xmin), int(ymin), int(xmax), int(ymax)],
        })

    alpha = 0.3
    img   = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    return img, detected_objects


def image_to_base64(img):
    _, buffer    = cv2.imencode(".png", img)
    img_base64   = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/png;base64,{img_base64}"


# ── Routes ───────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_file():
    try:
        if "file" not in request.files:
            return jsonify({"error": "Dosya bulunamadı"}), 400

        file = request.files["file"]

        if file.filename == "":
            return jsonify({"error": "Dosya seçilmedi"}), 400

        if not allowed_file(file.filename):
            return jsonify({"error": "Geçersiz dosya formatı. Sadece resim dosyası kabul edilir."}), 400

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        img = cv2.imread(filepath)
        if img is None:
            os.remove(filepath)
            return jsonify({"error": "Görüntü okunamadı"}), 400

        original_base64          = image_to_base64(img)
        processed_img, detected  = process_image(img)
        processed_base64         = image_to_base64(processed_img)

        os.remove(filepath)

        return jsonify({
            "success":          True,
            "original_image":   original_base64,
            "processed_image":  processed_base64,
            "detected_objects": detected,
            "total_objects":    len(detected),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health_check():
    return jsonify({"status": "healthy", "model_loaded": model is not None})


# ── Entry point ──────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000, use_reloader=False)
