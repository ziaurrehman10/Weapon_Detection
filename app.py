"""
Weapon Detection (X-Ray Images) — YOLOv11
Combined frontend + backend in a single Streamlit app.

Run locally:
    streamlit run app.py

Deploy free & live:
    Push this repo to GitHub, then deploy on Streamlit Community Cloud
    (share.streamlit.io) or Hugging Face Spaces (Streamlit SDK).
"""

import io
import time

import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
MODEL_PATH = "best.pt"   # fine-tuned weights (falls back to yolo11n.pt if missing)
CLASS_NAMES = ["gun", "hammer", "knife", "pliers", "scissors", "wrench"]

st.set_page_config(
    page_title="X-Ray Weapon Detection",
    page_icon="🛄",
    layout="centered",
)


# ----------------------------------------------------------------------------
# Model loading (cached so it only loads once per session)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    import os
    path = MODEL_PATH if os.path.exists(MODEL_PATH) else "yolo11n.pt"
    return YOLO(path), path


model, loaded_path = load_model()


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("🛄 X-Ray Weapon Detection")
st.caption(
    "Fine-tuned YOLOv11 model that flags prohibited items "
    "(gun, hammer, knife, pliers, scissors, wrench) in baggage X-ray scans."
)

if loaded_path != MODEL_PATH:
    st.warning(
        "Fine-tuned weights (best.pt) not found — falling back to the "
        "stock pretrained model. Detections will be unreliable on X-ray "
        "images until best.pt is added to the app folder."
    )

with st.sidebar:
    st.header("Settings")
    conf_thresh = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou_thresh = st.slider("IoU threshold (NMS)", 0.1, 0.9, 0.45, 0.05)
    st.markdown("---")
    st.markdown("**Classes detected**")
    st.markdown("\n".join(f"- {c}" for c in CLASS_NAMES))

uploaded_file = st.file_uploader(
    "Upload an X-ray image", type=["jpg", "jpeg", "png", "bmp"]
)

sample_note = st.empty()

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Input")
        st.image(image, use_container_width=True)

    with st.spinner("Running detection..."):
        t0 = time.time()
        results = model.predict(
            np.array(image),
            conf=conf_thresh,
            iou=iou_thresh,
            verbose=False,
        )
        elapsed = time.time() - t0

    r = results[0]
    annotated = r.plot()[:, :, ::-1]  # BGR -> RGB

    with col2:
        st.subheader("Detections")
        st.image(annotated, use_container_width=True)

    st.caption(f"Inference time: {elapsed:.2f}s")

    if r.boxes is not None and len(r.boxes) > 0:
        st.subheader("Results")
        rows = []
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names.get(cls_id, str(cls_id))
            conf = float(box.conf[0])
            rows.append({"class": cls_name, "confidence": round(conf, 3)})
        st.table(rows)

        # Download annotated image
        buf = io.BytesIO()
        Image.fromarray(annotated).save(buf, format="PNG")
        st.download_button(
            "Download annotated image",
            data=buf.getvalue(),
            file_name="detection_result.png",
            mime="image/png",
        )
    else:
        st.info("No prohibited items detected above the current confidence threshold.")
else:
    st.info("Upload an X-ray image above to run detection.")

st.markdown("---")
st.caption("Weapon Detection (X-Ray Images) — YOLOv11 fine-tune demo.")
