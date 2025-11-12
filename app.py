import os, io, time, json, logging
import numpy as np
from PIL import Image, UnidentifiedImageError, ImageFile
from flask import Flask, request, jsonify
from flask_cors import CORS
# Nếu gọi từ web front-end cần CORS, mở 2 dòng dưới:
# from flask_cors import CORS
import onnxruntime as ort

# ====================== CẤU HÌNH CƠ BẢN ======================
MAX_PAYLOAD_MB = 5
ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp"}
ImageFile.LOAD_TRUNCATED_IMAGES = True

# Thư mục gốc của file app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Fallback cho LOCAL (đường dẫn tương đối trong repo)
DEFAULT_MODEL_PATH  = os.path.join(BASE_DIR, "models", "mobilenetv2-7.onnx")
DEFAULT_LABELS_PATH = os.path.join(BASE_DIR, "labels", "imagenet-simple-labels.json")

# Đọc từ ENV (Docker/Render) hoặc fallback (local)
MODEL_PATH  = os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH)
LABELS_PATH = os.getenv("LABELS_PATH", DEFAULT_LABELS_PATH)

# ============================ LOGGING =========================
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("mobilenetv2-api")

# ============================ FLASK APP =======================
app = Flask(__name__)
CORS(app, resources={
    r"/predict": {"origins": "*"},
    r"/health": {"origins": "*"}
})

app.config["MAX_CONTENT_LENGTH"] = MAX_PAYLOAD_MB * 1024 * 1024
# Nếu cần CORS (gọi từ web):
# CORS(app, resources={r"/predict": {"origins": "*"}, r"/health": {"origins": "*"}})

# ============================ LOAD MODEL ======================
sess_options = ort.SessionOptions()
sess_options.intra_op_num_threads = 1  # chỉnh theo máy/host; 1 là an toàn

# Mặc định CPU; nếu host có CUDA có thể thêm "CUDAExecutionProvider"
ort_sess = ort.InferenceSession(MODEL_PATH, sess_options=sess_options, providers=["CPUExecutionProvider"])
input_name = ort_sess.get_inputs()[0].name

try:
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        LABELS = json.load(f)
except Exception:
    LABELS = None
    logger.warning("Không thể tải nhãn từ LABELS_PATH. Sẽ trả index thay vì tên lớp.")

# Warm-up để giảm độ trễ request đầu tiên
def _warmup():
    dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
    _ = ort_sess.run(None, {input_name: dummy})
_warmup()

# ============================ TIỀN XỬ LÝ =====================
def preprocess_image(file_storage) -> np.ndarray:
    """
    Nhận file upload -> trả tensor NCHW float32 shape (1,3,224,224) [0..1]
    """
    data = file_storage.read()
    file_storage.stream.seek(0)

    mime = file_storage.mimetype or ""
    if mime and mime not in ALLOWED_MIME:
        raise ValueError(f"MIME không hợp lệ: {mime}. Hỗ trợ: {sorted(ALLOWED_MIME)}")

    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except UnidentifiedImageError:
        raise ValueError("Không thể đọc ảnh: định dạng không hợp lệ.")

    img = img.resize((224, 224), Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32) / 255.0  # (H,W,3)
    arr = np.transpose(arr, (2, 0, 1))                # -> (3,224,224)
    arr = np.expand_dims(arr, axis=0)                 # -> (1,3,224,224)
    return arr

def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=1, keepdims=True)

def idx_to_label(i: int) -> str:
    if LABELS and 0 <= i < len(LABELS):
        return LABELS[i]
    return f"class_{i}"

# ============================ ROUTES ==========================
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": True,
        "model_path": MODEL_PATH,
        "providers": ort_sess.get_providers(),
    }), 200

@app.route("/predict", methods=["POST"])
def predict():
    t0 = time.time()
    try:
        if "image" not in request.files:
            return jsonify({"error": "Thiếu trường 'image' (multipart/form-data)."}), 400

        file = request.files["image"]
        if not file or file.filename == "":
            return jsonify({"error": "Không có file ảnh hợp lệ."}), 400

        img = preprocess_image(file)
        logits = ort_sess.run(None, {input_name: img})[0]   # (1, num_classes)
        probs = softmax(logits)

        top5_idx = np.argsort(-probs[0])[:5].tolist()
        top5_scores = probs[0][top5_idx].tolist()
        top5 = [
            {"index": int(i), "label": idx_to_label(i), "score": float(s)}
            for i, s in zip(top5_idx, top5_scores)
        ]

        resp = {
            "top1": top5[0],
            "top5": top5,
            "latency_ms": int((time.time() - t0) * 1000)
        }
        logger.info(f"OK {resp['top1']['label']} ({resp['top1']['score']:.4f}) - {resp['latency_ms']} ms")
        return jsonify(resp), 200

    except ValueError as ve:
        logger.warning(f"BadRequest: {ve}")
        return jsonify({"error": "bad_request", "detail": str(ve)}), 400
    except Exception as e:
        logger.exception("Server error")
        return jsonify({"error": "server_error", "detail": str(e)}), 500

# ============================ MAIN (LOCAL DEV) ===============
if __name__ == "__main__":
    # Local test trên Windows: python app.py
    app.run(host="0.0.0.0", port=5000, debug=False)
