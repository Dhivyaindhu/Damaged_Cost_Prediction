import pandas as pd
import streamlit as st
from PIL import Image

from src import db
from src.config import CLASSES, SEGMENTS, REGRESSOR_PATH, YOLO_WEIGHTS
from src.predict import detect, estimate_cost, load_models, summarize

st.set_page_config(page_title="Damage Cost Prediction", page_icon="🚗", layout="wide")
st.title("🚗 Vehicle Damage Cost Prediction")
st.caption("YOLO detects the damage → a regression model estimates the repair cost.")


@st.cache_resource
def get_models():
    return load_models()


if not (YOLO_WEIGHTS.exists() and REGRESSOR_PATH.exists()):
    st.error("Model files not found. Train both models first (see README).")
    st.stop()

yolo, regressor, metrics = get_models()
tab_predict, tab_history, tab_about = st.tabs(["Predict", "History", "About model"])

with tab_predict:
    left, right = st.columns([1, 1])
    with left:
        file = st.file_uploader("Upload a photo of the damaged vehicle", type=["jpg", "jpeg", "png"])
        segment = st.selectbox("Vehicle segment", list(SEGMENTS))
        age = st.slider("Vehicle age (years)", 0, 20, 5)
        conf = st.slider("Detection confidence threshold", 0.10, 0.90, 0.25, 0.05)
        go = st.button("Predict repair cost", type="primary", disabled=file is None)

    if file and go:
        img = Image.open(file)
        with st.spinner("Detecting damage..."):
            annotated, cls, boxes, confs = detect(yolo, img, conf)
        with right:
            st.image(annotated, caption="Detected damage", use_container_width=True)

        if not cls:
            st.warning("No damage detected. Try a clearer photo or lower the confidence threshold.")
        else:
            cost, row = estimate_cost(regressor, cls, boxes, img.size, segment, age)
            mae = metrics["mae"]
            low, high = max(0, cost - mae), cost + mae
            st.metric("Estimated repair cost", f"₹ {cost:,.0f}")
            st.write(f"Likely range: **₹ {low:,.0f} – ₹ {high:,.0f}**")
            st.table(pd.DataFrame({
                "Damage": [CLASSES[i] for i in cls],
                "Confidence": [f"{c:.0%}" for c in confs],
            }))
            db.save(file.name, segment, age, len(cls), summarize(cls), cost)
            st.caption("Approximate estimate only; a physical inspection is needed for a final quote.")

with tab_history:
    hist = db.history()
    st.dataframe(hist, use_container_width=True) if len(hist) else st.info("No predictions yet.")

with tab_about:
    st.json(metrics)
