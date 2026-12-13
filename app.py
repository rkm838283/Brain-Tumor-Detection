import base64
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="NeuroScan AI | MRI classifier", page_icon=":material/neurology:", layout="wide")
ROOT = Path(__file__).resolve().parent
# Preserve the label order used during training.
CLASSES = ("Glioma", "Meningioma", "No Tumor", "Pituitary")


@st.cache_resource
def load_prediction_model():
    from tensorflow.keras.models import load_model

    return load_model(ROOT / "efficient.h5", compile=False)


def predict_image(image):
    model = load_prediction_model()
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    resized = image.convert("RGB").resize(
        (shape[2] or 224, shape[1] or 224), Image.Resampling.BILINEAR
    )
    batch = np.asarray(resized, dtype=np.float32)[None, ...]
    scores = np.asarray(model.predict(batch, verbose=0)[0])
    if scores.shape != (4,) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Unexpected classifier output")
    return scores


def clear_result():
    st.session_state.pop("scores", None)


st.html(ROOT / "style.css")
art = base64.b64encode((ROOT / "contours.svg").read_bytes()).decode()
st.html(f"""
<div class="mast"><div><span class="mark">∿</span> NeuroScan <b>AI</b></div>
<span class="tag">Educational demo</span></div>
<section class="hero">
<img alt="" src="data:image/svg+xml;base64,{art}">
<div class="eyebrow">EfficientNetB3 &nbsp; / &nbsp; Image classification</div>
<h1>Brain MRI classifier</h1>
<p>Explore how a model scores a single MRI image across four categories.</p>
</section>
""")

left, right = st.columns(2, gap="medium")
image = None
with left, st.container(border=True, key="uploadpanel"):
    st.subheader("MRI image", anchor=False)
    st.caption("Use a de-identified image. Uploads are sent to the server.")
    upload = st.file_uploader(
        "Choose an MRI image", type=["jpg", "jpeg", "png", "bmp", "webp"],
        label_visibility="collapsed", on_change=clear_result,
    )
    if upload is not None:
        try:
            source = Image.open(upload)
            source.load()
            image = source
        except (OSError, ValueError, Image.DecompressionBombError):
            st.error("Unable to read this image. Try another file or export it as PNG.")
        else:
            preview = image.copy()
            preview.thumbnail((900, 600))
            st.image(preview, caption=f"Original dimensions · {image.width} × {image.height} px")
    run = st.button("Analyze image", icon=":material/center_focus_strong:",
                    type="primary", width="stretch", disabled=image is None)

with right, st.container(border=True, key="resultpanel"):
    st.subheader("Model results", anchor=False)
    if run and image is not None:
        clear_result()
        with st.spinner("Running EfficientNetB3…"):
            try:
                st.session_state.scores = predict_image(image)
            except Exception:
                import logging
                logging.exception("MRI classification failed")
                st.error("Analysis failed. Check the server logs for model loading or prediction errors.")
    scores = st.session_state.get("scores")
    if scores is None and not run:
        title = "Ready to analyze" if image else "Waiting for an image"
        hint = "Select Analyze image to see the scores." if image else "Upload an MRI image, then select Analyze image."
        st.html(f'<div class="waiting"><div class="chart"><i></i><i></i><i></i><i></i></div><strong>{title}</strong><span>{hint}</span></div>')
    elif scores is not None:
        top = int(scores.argmax())
        st.html(f'<div class="winner"><div>Highest model score</div><strong>{CLASSES[top]}</strong><b>{scores[top]:.1%}</b></div>')
        for index in np.argsort(-scores):
            score = float(scores[index])
            st.html(f'<div class="score">{CLASSES[index]}<b>{score:.2%}</b></div><div class="track"><div style="width:{score:.4%}"></div></div>')
        st.caption("Scores reflect model output. They do not measure your risk of having a tumor.")

st.markdown("**For educational use only.** This model can make mistakes, even on non-MRI images. "
            "A qualified clinician should interpret medical scans.")
with st.expander("How the classifier works"):
    st.write("The app converts the image to RGB and resizes it to the model’s input dimensions. "
             "EfficientNetB3 assigns scores to four labels — glioma, meningioma, no tumor and pituitary. "
             "It does not verify the image type or locate a tumor. A “No Tumor” result cannot rule out disease.")
