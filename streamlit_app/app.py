# app.py - Streamlit app for Aerial: Bird vs Drone (classification + YOLOv8 detection)
# Updated to avoid Windows temp-file lock issues (close temp file before use).

import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
import os
import tempfile
import cv2

# Try to import ultralytics (YOLOv8). If not installed, the app will still run classification.
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except Exception:
    ULTRALYTICS_AVAILABLE = False

# -----------------------
# Config / paths (relative to streamlit_app folder)
# -----------------------
CLASS_MODEL_PATH = "saved_models/best_classification_model.h5"
YOLO_MODEL_PATH  = "saved_models_yolo/best.pt"

EXAMPLE_UPLOADED_PATH = "/mnt/data/Project Title (1).pdf"

# -----------------------
# Load classification model (cached)
# -----------------------
@st.cache_resource(show_spinner=False)
def load_classification_model(path):
    if not os.path.exists(path):
        return None, f"Model file not found at: {path}"
    try:
        model = tf.keras.models.load_model(path, compile=False)
        return model, None
    except Exception as e:
        return None, f"Error loading classification model: {e}"

# -----------------------
# Predict helper for classification
# -----------------------
def predict_classification(model, pil_img, img_size=(224,224)):
    img = pil_img.convert("RGB").resize(img_size)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr)
    prob = float(preds.ravel()[0])
    label = "Drone" if prob >= 0.5 else "Bird"
    conf = prob if label == "Drone" else 1.0 - prob
    return label, conf, prob

# -----------------------
# Load YOLO model (cached)
# -----------------------
@st.cache_resource(show_spinner=False)
def load_yolo_model(path):
    if not ULTRALYTICS_AVAILABLE:
        return None, "ultralytics package not installed."
    if not os.path.exists(path):
        return None, f"YOLO weights not found at: {path}"
    try:
        model = YOLO(path)
        return model, None
    except Exception as e:
        return None, f"Error loading YOLO model: {e}"

# -----------------------
# Run YOLO on PIL image (Windows-safe)
# -----------------------
def run_yolo_on_pil(yolo_model, pil_img, conf=0.15, imgsz=640):
    """
    Write the image to a temp file in a Windows-safe way (close handle before using),
    run ultralytics YOLO predict on that path, then remove the temp file.
    Returns (boxes_list, annotated_rgb_numpy)
    """
    # convert PIL->RGB numpy and then to BGR for cv2.imwrite
    img_rgb = np.array(pil_img.convert("RGB"))
    img_bgr = img_rgb[:, :, ::-1]

    tmp_path = None
    try:
        # create a temp file path, but close the file handle immediately so other processes can access it (Windows)
        fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
        # mkstemp returns an OS-level file descriptor; close it so cv2 can write to the path
        os.close(fd)

        # write image bytes to that path
        success = cv2.imwrite(tmp_path, img_bgr)
        if not success:
            raise IOError("Failed to write temporary image file for YOLO input.")

        # Run YOLO predict using the temp filename
        # Lowered conf default (0.15) to increase chance of detections for partial/close images
        results = yolo_model.predict(source=tmp_path, imgsz=imgsz, conf=conf, iou=0.45, save=False)
        r = results[0]

        boxes = []
        if hasattr(r, "boxes") and r.boxes is not None and len(r.boxes) > 0:
            for box in r.boxes:
                # ultralytics 'box' object -> xyxy/conf/cls
                xyxy = box.xyxy[0].cpu().numpy().astype(int).tolist()
                confv = float(box.conf.cpu().numpy())
                clsid = int(box.cls.cpu().numpy())
                clsname = yolo_model.names.get(clsid, str(clsid))
                boxes.append({"class_id": clsid, "class_name": clsname, "conf": confv, "xyxy": xyxy})

        # get annotated image (BGR) and convert to RGB
        annotated_bgr = r.plot()
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        return boxes, annotated_rgb

    finally:
        # make sure we always remove the temporary file if it exists
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                # ignore cleanup errors
                pass

# -----------------------
# Streamlit UI
# -----------------------
st.set_page_config(page_title="Aerial: Bird vs Drone", layout="centered")
st.title("Aerial Object — Bird vs Drone")
st.write("Upload an aerial image to classify (Bird/Drone). Optionally run YOLOv8 detection to draw bounding boxes.")

uploaded = st.file_uploader("Upload an aerial image (jpg/png)", type=["jpg","jpeg","png"], accept_multiple_files=False)

# Load models once (cached)
class_model, class_err = load_classification_model(CLASS_MODEL_PATH)
yolo_model, yolo_err = load_yolo_model(YOLO_MODEL_PATH) if ULTRALYTICS_AVAILABLE else (None, "ultralytics not available")

# show model statuses
if class_model is None:
    st.warning(f"Classification model not available. Expected at: {CLASS_MODEL_PATH}. ({class_err})")
else:
    st.success("Classification model loaded.")

if yolo_model is None:
    st.info(f"YOLOv8 not available. {yolo_err}")
else:
    st.success("YOLOv8 model loaded.")

run_yolo = st.checkbox("Run YOLOv8 object detection (draw bounding boxes)", value=True)

st.caption(f"Example uploaded file path from session history (for tooling): `{EXAMPLE_UPLOADED_PATH}`")

if uploaded is not None:
    pil_img = Image.open(uploaded).convert("RGB")
    st.image(pil_img, caption="Uploaded image", use_column_width=True)

    if class_model is not None:
        with st.spinner("Running classification..."):
            try:
                label, conf, raw_prob = predict_classification(class_model, pil_img)
                st.markdown(f"## Classification: **{label}**")
                st.write(f"Confidence: {conf:.3f} (raw prob for 'Drone': {raw_prob:.3f})")
            except Exception as e:
                st.error(f"Classification error: {e}")
    else:
        st.warning("Classification model not loaded — skipping classification.")

    if run_yolo and yolo_model is not None:
        with st.spinner("Running YOLOv8 detection (this may take a few seconds)..."):
            try:
                boxes, annotated = run_yolo_on_pil(yolo_model, pil_img, conf=0.15, imgsz=640)
                st.image(annotated, caption="YOLOv8 detection result", use_column_width=True)
                st.write("Detections:", len(boxes))
                if len(boxes) > 0:
                    for b in boxes:
                        st.write(f"- {b['class_name']} (id {b['class_id']}), conf={b['conf']:.3f}, box={b['xyxy']}")
                else:
                    st.info("No detections found by YOLOv8 for this image (try a full aerial view or lower the conf).")
            except Exception as e:
                st.error(f"YOLOv8 detection error: {e}")
    else:
        if not run_yolo:
            st.info("YOLOv8 detection disabled by user.")
        else:
            st.warning("YOLOv8 model not loaded — cannot run detection.")
else:
    st.info("Please upload an image to run classification and detection.")
