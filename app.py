import streamlit as st
import tempfile
from pathlib import Path
import numpy as np
import cv2
import tensorflow as tf
from ultralytics import YOLO

# -------------------------
# UI Config
# -------------------------
st.set_page_config(page_title="YOLO → ROI → CNN (Huellas)", layout="wide")
st.title("Pipeline: YOLO → ROI → CNN (Theropod / Ornithischian)")

# -------------------------
# Paths
# -------------------------
BASE_DIR = Path(__file__).resolve().parent
DETECTOR_PATH = BASE_DIR / "models" / "best.pt"
CLASSIFIER_PATH = BASE_DIR / "models" / "modelo_huellas_cnn_ganador.keras"

if not DETECTOR_PATH.exists():
    st.error(f"No encuentro el detector en: {DETECTOR_PATH}")
    st.stop()
if not CLASSIFIER_PATH.exists():
    st.error(f"No encuentro el clasificador Keras en: {CLASSIFIER_PATH}")
    st.stop()

# -------------------------
# Load Models (cache)
# -------------------------
@st.cache_resource
def load_detector(path: str):
    return YOLO(path)

@st.cache_resource
def load_classifier(path: str):
    return tf.keras.models.load_model(path)

detector = load_detector(str(DETECTOR_PATH))
clf = load_classifier(str(CLASSIFIER_PATH))

# -------------------------
# Classifier input shape
# -------------------------
in_shape = clf.input_shape
if isinstance(in_shape, list):
    in_shape = in_shape[0]

try:
    H, W, C = int(in_shape[1]), int(in_shape[2]), int(in_shape[3])
except Exception:
    H, W, C = 224, 224, 1

# -------------------------
# Sidebar Controls
# -------------------------
st.sidebar.header("Controles")

run_yolo = st.sidebar.checkbox("1) Ejecutar YOLO (Detección)", value=True)
run_roi  = st.sidebar.checkbox("2) Generar ROI + B/N", value=True)
run_cnn  = st.sidebar.checkbox("3) Ejecutar CNN (Clasificación)", value=True)

st.sidebar.divider()
st.sidebar.subheader("YOLO")
conf_det = st.sidebar.slider("conf", 0.05, 0.95, 0.25, 0.05)
imgsz_det = st.sidebar.select_slider("imgsz", options=[320, 480, 640, 800, 960], value=640)

st.sidebar.divider()
st.sidebar.subheader("ROI")
pad_pct = st.sidebar.slider("Padding ROI (%)", 0, 80, 15, 5) / 100.0
square_crop = st.sidebar.checkbox("ROI cuadrado", value=True)

bn_mode = st.sidebar.selectbox("B/N", ["Grises", "Binario (Otsu)", "Binario (Adaptive)"])
invert = st.sidebar.checkbox("Invertir B/N", value=False)

st.sidebar.divider()
st.sidebar.subheader("CNN (Keras)")
labels = ["Theropod", "Ornithischian"]  # cambia el orden si sale invertido
st.sidebar.write(f"Input esperado: **{H}×{W}×{C}**")

# -------------------------
# Helpers
# -------------------------
def crop_roi(img_bgr, xyxy, pad=0.15, square=True):
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = map(int, xyxy)

    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w - 1))
    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h - 1))

    bw = x2 - x1
    bh = y2 - y1
    if bw <= 2 or bh <= 2:
        return None

    if square:
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        side = int(max(bw, bh) * (1 + 2 * pad))
        x1n = cx - side // 2
        x2n = cx + side // 2
        y1n = cy - side // 2
        y2n = cy + side // 2
    else:
        px = int(bw * pad)
        py = int(bh * pad)
        x1n, x2n = x1 - px, x2 + px
        y1n, y2n = y1 - py, y2 + py

    x1n = max(0, x1n); y1n = max(0, y1n)
    x2n = min(w, x2n); y2n = min(h, y2n)

    return img_bgr[y1n:y2n, x1n:x2n].copy()

def to_bn(roi_bgr, mode="Grises", invert=False):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    if mode == "Grises":
        out = gray
    elif mode == "Binario (Otsu)":
        _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        out = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31, 2
        )

    if invert:
        out = 255 - out
    return out

def classify_roi_keras(bn_img_uint8):
    # resize al tamaño del modelo
    img = cv2.resize(bn_img_uint8, (W, H), interpolation=cv2.INTER_AREA).astype("float32") / 255.0

    if C == 1:
        x = img[None, ..., None]  # (1,H,W,1)
    else:
        img3 = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB).astype("float32") / 255.0
        x = img3[None, ...]  # (1,H,W,3)

    pred = clf.predict(x, verbose=0)[0]
    pred = np.array(pred).reshape(-1)

    # Caso binario sigmoid
    if pred.shape[0] == 1:
        p1 = float(pred[0])
        idx = 1 if p1 >= 0.5 else 0
        prob = p1 if idx == 1 else 1 - p1
        return labels[idx], prob, pred

    idx = int(np.argmax(pred))
    prob = float(pred[idx])
    label = labels[idx] if idx < len(labels) else f"Clase_{idx}"
    return label, prob, pred

# -------------------------
# Upload
# -------------------------
uploaded = st.file_uploader("Sube una imagen (jpg/png)", type=["jpg", "jpeg", "png", "webp"])

if uploaded is None:
    st.info("Sube una imagen para empezar.")
    st.stop()

tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
tmp.write(uploaded.read())
img_path = tmp.name

img_bgr = cv2.imread(img_path)
if img_bgr is None:
    st.error("No pude leer la imagen. Prueba otra.")
    st.stop()

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
st.image(img_rgb, caption="Imagen original", use_container_width=True)

# Layout en 3 columnas (secciones)
col1, col2, col3 = st.columns(3)

# -------------------------
# 1) YOLO
# -------------------------
with col1:
    st.subheader("1) YOLO (Detección)")
    if not run_yolo:
        st.warning("YOLO desactivado.")
        st.stop()

    results = detector.predict(source=img_bgr, conf=conf_det, imgsz=imgsz_det, verbose=False)
    r0 = results[0]

    annotated_bgr = r0.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    st.image(annotated_rgb, caption="Salida YOLO (cajas)", use_container_width=True)

    boxes = r0.boxes
    if boxes is None or len(boxes) == 0:
        st.warning("No se detectaron huellas. Baja conf o prueba otra imagen.")
        st.stop()

    xyxy = boxes.xyxy.cpu().numpy()
    det_confs = boxes.conf.cpu().numpy()

    # ordenar por confianza
    order = np.argsort(-det_confs)
    xyxy = xyxy[order]
    det_confs = det_confs[order]

    st.write(f"Detecciones: **{len(xyxy)}**")
    pick = st.selectbox("Elegir detección", list(range(len(xyxy))), index=0)
    bb = xyxy[pick]
    bb_conf = float(det_confs[pick])

    st.code(f"bbox xyxy = {bb.astype(int).tolist()} | det_conf = {bb_conf:.3f}")

# -------------------------
# 2) ROI
# -------------------------
with col2:
    st.subheader("2) ROI + B/N")
    if not run_roi:
        st.warning("ROI desactivado.")
        st.stop()

    roi = crop_roi(img_bgr, bb, pad=pad_pct, square=square_crop)
    if roi is None:
        st.error("ROI inválido (bbox muy pequeño).")
        st.stop()

    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    st.image(roi_rgb, caption="ROI (color)", use_container_width=True)

    bn = to_bn(roi, mode=bn_mode, invert=invert)
    st.image(bn, caption=f"ROI ({bn_mode})", use_container_width=True)

    st.write(f"ROI shape: {roi.shape} | BN shape: {bn.shape}")

# -------------------------
# 3) CNN
# -------------------------
with col3:
    st.subheader("3) CNN (Clasificación)")
    if not run_cnn:
        st.warning("CNN desactivada.")
        st.stop()

    label, prob, raw = classify_roi_keras(bn)

    st.success(f"Clase: **{label}**")
    st.metric("Probabilidad", f"{prob:.3f}")

    # Mostrar vector de salida
    st.write("Salida cruda del modelo:")
    st.code(raw.tolist())
