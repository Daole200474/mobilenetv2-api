import os, io, time, json, logging
import numpy as np
from PIL import Image, UnidentifiedImageError, ImageFile
from flask import Flask, request, jsonify
import onnxruntime as ort

# --------- CẤU HÌNH CƠ BẢN ---------
# Giới hạn payload ~5MB để tránh ảnh quá lớn
MAX_PAYLOAD_MB = 5
ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp"}

# Cho phép PIL load ảnh lớn (tránh lỗi truncated)
ImageFile.LOAD_TRUNCATED_IMAGES = True

# Đọc path từ ENV (nếu có) hoặc dùng mặc định của bạn
MODEL_PATH = os.getenv("MODEL_PATH", r"C:\Documents\STUDY\Emerging Technology\mobilenetv2-7.onnx")
LABELS_PATH = os.getenv("LABELS_PATH", r"C:\Documents\STUDY\Emerging Technology\imagenet-simple-labels.json")

# --------- LOGGING ---------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("mobilenetv2-api")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_PAYLOAD_MB * 1024 * 1024  # giới hạn upload

# --------- TẢI MODEL / NHÃN ---------
# Tuỳ chọn: chọn execution providers (CPU mặc định; nếu có CUDA thì thêm "CUDAExecutionProvider")
sess_options = ort.SessionOptions()
sess_options.intra_op_num_threads = 1  # tránh chiếm CPU quá mức, chỉnh theo máy
# sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

ort_sess = ort.InferenceSession(MODEL_PATH, sess_options=sess_options, providers=["CPUExecutionProvider"])
input_name = ort_sess.get_inputs()[0].name

try:
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        LABELS = json.load(f)
except Exception:
    LABELS = None
    logger.warning("Không thể tải nhãn từ LABELS_PATH. Sẽ trả về chỉ số lớp thay vì tên lớp.")

# Warm-up để giảm độ trễ request đầu tiên
def _warmup():
    dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
    _ = ort_sess.run(None, {input_name: dummy})
_warmup()

# --------- HÀM TIỀN XỬ LÝ ---------
def preprocess_image(file_storage) -> np.ndarray:
    """
    Chuyển ảnh (file upload) -> Tensor NCHW float32 (1,3,224,224), chuẩn hoá [0,1]
    """
    # Đọc bytes trước để có thể kiểm MIME và an toàn
    data = file_storage.read()
    file_storage.stream.seek(0)

    # Kiểm MIME nếu header có
    mime = file_storage.mimetype or ""
    if mime and mime not in ALLOWED_MIME:
        raise ValueError(f"MIME không hợp lệ: {mime}. Hỗ trợ: {sorted(ALLOWED_MIME)}")

    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except UnidentifiedImageError:
        raise ValueError("Không thể đọc ảnh: định dạng không hợp lệ.")

    img = img.resize((224, 224), Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32) / 255.0  # (H,W,3) [0,1]
    arr = np.transpose(arr, (2, 0, 1))                # -> (3,224,224)
    arr = np.expand_dims(arr, axis=0)                 # -> (1,3,224,224)
    return arr

def softmax(x: np.ndarray) -> np.ndarray:
    # x shape: (1, num_classes)
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=1, keepdims=True)

# --------- ROUTES ---------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": True,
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

        # Tiền xử lý
        img = preprocess_image(file)

        # Suy luận
        logits = ort_sess.run(None, {input_name: img})[0]   # shape: (1, num_classes)
        probs = softmax(logits)
        top5_idx = np.argsort(-probs[0])[:5].tolist()
        top5_scores = probs[0][top5_idx].tolist()

        def idx_to_label(i):
            if LABELS and 0 <= i < len(LABELS):
                return LABELS[i]
            return f"class_{i}"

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

# --------- CHẠY DEV (không dùng cho production) ---------
if __name__ == "__main__":
    # Debug=False để gần với môi trường thật; khi dev có thể bật True cho auto-reload
    app.run(host="0.0.0.0", port=5000, debug=False)
