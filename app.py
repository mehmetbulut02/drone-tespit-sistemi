import os
import cv2
import numpy as np
import base64
import threading
import time
from flask import Flask, render_template, request, jsonify, Response
import tensorflow as tf
from ultralytics import YOLO

app = Flask(__name__)

# ============================================================
# AYARLAR
# ============================================================
IMAGE_SIZE = 128
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))

CNN_MODEL_PATH  = os.path.join(BASE_DIR, "drone_detection_model_final.h5")
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "yolo_runs", "drone_yolo", "weights", "best.pt")
UPLOAD_FOLDER   = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

# ============================================================
# MODELLERİ YÜKLE
# ============================================================
print("CNN modeli yükleniyor...")
cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
print("CNN modeli hazır.")

print("YOLO modeli yükleniyor...")
yolo_model = YOLO(YOLO_MODEL_PATH)
print("YOLO modeli hazır.")

# ============================================================
# CLAHE FİLTRESİ
# ============================================================
def apply_clahe_filter(img):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)

# ============================================================
# CNN TAHMİN (görsel yükleme için)
# ============================================================
def cnn_predict(img_gray):
    img = cv2.resize(img_gray, (IMAGE_SIZE, IMAGE_SIZE))
    img = apply_clahe_filter(img)
    img = img / 255.0
    img = img.reshape(1, IMAGE_SIZE, IMAGE_SIZE, 1)
    score = float(cnn_model.predict(img, verbose=0)[0][0])
    label = "DRONE TESPIT EDILDI" if score > 0.5 else "Drone Yok"
    return label, score

# ============================================================
# YOLO TAHMİN + BOUNDING BOX ÇİZ
# Hem webcam hem video için kullanılır
# ============================================================
def yolo_predict_frame(frame):
    results = yolo_model(frame, verbose=False, conf=0.25)
    detected = False
    score = 0.0

    for r in results:
        boxes = r.boxes
        for box in boxes:
            detected = True
            conf = float(box.conf[0])
            if conf > score:
                score = conf

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = (0, 0, 255)

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Köşe süslemeleri
            corner = 12
            cv2.line(frame, (x1, y1), (x1 + corner, y1), color, 3)
            cv2.line(frame, (x1, y1), (x1, y1 + corner), color, 3)
            cv2.line(frame, (x2, y1), (x2 - corner, y1), color, 3)
            cv2.line(frame, (x2, y1), (x2, y1 + corner), color, 3)
            cv2.line(frame, (x1, y2), (x1 + corner, y2), color, 3)
            cv2.line(frame, (x1, y2), (x1, y2 - corner), color, 3)
            cv2.line(frame, (x2, y2), (x2 - corner, y2), color, 3)
            cv2.line(frame, (x2, y2), (x2, y2 - corner), color, 3)

            # Etiket
            label_text = f"DRONE {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
            cv2.putText(frame, label_text, (x1 + 4, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Üst bilgi barı
    h, w = frame.shape[:2]
    status_color = (0, 0, 255) if detected else (0, 200, 0)
    status_text  = "⚠ DRONE TESPIT EDILDI" if detected else "✓ Temiz"
    cv2.rectangle(frame, (10, 10), (w - 10, 55), (0, 0, 0), -1)
    cv2.rectangle(frame, (10, 10), (w - 10, 55), status_color, 2)
    cv2.putText(frame, status_text, (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
    cv2.putText(frame, f"Guven: {score:.3f}", (w - 160, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    return frame, detected, score

# ============================================================
# WEBCAM STREAM
# ============================================================
camera = None

def get_camera():
    global camera
    if camera is None:
        camera = cv2.VideoCapture(0)
    return camera

def generate_frames():
    cam = get_camera()
    while True:
        success, frame = cam.read()
        if not success:
            break
        frame, detected, score = yolo_predict_frame(frame)
        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

# ============================================================
# VİDEO İŞLEME
# ============================================================
video_state = {
    'processing': False,
    'frame':      None,
    'progress':   0,
    'total':      0,
    'current':    0,
    'detected':   0,
    'fps':        0,
    'done':       False,
    'error':      None,
}

def process_video_thread(video_path):
    global video_state
    video_state.update({'processing': True, 'done': False, 'error': None,
                        'progress': 0, 'detected': 0, 'current': 0, 'frame': None})

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        video_state['error'] = 'Video açılamadı'
        video_state['processing'] = False
        return

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 25
    video_state['total'] = total
    video_state['fps']   = fps

    SKIP = max(1, int(fps / 8))
    frame_idx = 0
    detected_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        video_state['current']  = frame_idx
        video_state['progress'] = int(frame_idx / total * 100) if total > 0 else 0

        if frame_idx % SKIP == 0:
            frame, detected, score = yolo_predict_frame(frame)

            if detected:
                detected_count += 1
            video_state['detected'] = detected_count

            # İlerleme barı
            h, w = frame.shape[:2]
            bar_w = int((w - 20) * (frame_idx / total)) if total > 0 else 0
            cv2.rectangle(frame, (10, h - 20), (w - 10, h - 6), (40, 40, 40), -1)
            cv2.rectangle(frame, (10, h - 20), (10 + bar_w, h - 6), (0, 180, 0), -1)

            _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            video_state['frame'] = buf.tobytes()

    cap.release()
    try:
        os.remove(video_path)
    except Exception:
        pass

    video_state['processing'] = False
    video_state['done'] = True

def generate_video_frames():
    while video_state['processing'] or (not video_state['done']):
        if video_state['frame'] is not None:
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
                   + video_state['frame'] + b'\r\n')
        time.sleep(0.05)

# ============================================================
# ROTALAR
# ============================================================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict_image', methods=['POST'])
def predict_image():
    if 'file' not in request.files:
        return jsonify({'error': 'Dosya bulunamadı'}), 400
    file = request.files['file']
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img_bgr  = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img_gray = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        return jsonify({'error': 'Görüntü okunamadı'}), 400

    # CNN tahmini
    label, score = cnn_predict(img_gray)

    # YOLO bounding box
    img_yolo, yolo_detected, yolo_score = yolo_predict_frame(img_bgr.copy())

    # Görselleri base64'e çevir
    img_resized  = cv2.resize(img_gray, (IMAGE_SIZE, IMAGE_SIZE))
    img_clahe    = apply_clahe_filter(img_resized)
    _, buf_orig  = cv2.imencode('.jpg', img_resized)
    _, buf_clahe = cv2.imencode('.jpg', img_clahe)
    _, buf_yolo  = cv2.imencode('.jpg', img_yolo)

    return jsonify({
        'label':         label,
        'score':         round(score, 4),
        'detected':      "TESPIT" in label,
        'original':      base64.b64encode(buf_orig.tobytes()).decode('utf-8'),
        'clahe':         base64.b64encode(buf_clahe.tobytes()).decode('utf-8'),
        'yolo_img':      base64.b64encode(buf_yolo.tobytes()).decode('utf-8'),
        'yolo_detected': yolo_detected,
        'yolo_score':    round(yolo_score, 4),
    })

@app.route('/upload_video', methods=['POST'])
def upload_video():
    if 'file' not in request.files:
        return jsonify({'error': 'Dosya bulunamadı'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Dosya seçilmedi'}), 400
    allowed = {'mp4', 'avi', 'mov', 'mkv', 'wmv'}
    ext = file.filename.rsplit('.', 1)[-1].lower()
    if ext not in allowed:
        return jsonify({'error': f'Desteklenmeyen format: {", ".join(allowed)}'}), 400
    if video_state['processing']:
        return jsonify({'error': 'Zaten bir video işleniyor'}), 400
    save_path = os.path.join(UPLOAD_FOLDER, f"video_{int(time.time())}.{ext}")
    file.save(save_path)
    t = threading.Thread(target=process_video_thread, args=(save_path,), daemon=True)
    t.start()
    return jsonify({'status': 'started'})

@app.route('/video_process_feed')
def video_process_feed():
    return Response(generate_video_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_status')
def video_status():
    return jsonify({
        'processing': video_state['processing'],
        'progress':   video_state['progress'],
        'current':    video_state['current'],
        'total':      video_state['total'],
        'detected':   video_state['detected'],
        'done':       video_state['done'],
        'error':      video_state['error'],
    })

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stop_camera', methods=['POST'])
def stop_camera():
    global camera
    if camera:
        camera.release()
        camera = None
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(debug=False, port=5000)