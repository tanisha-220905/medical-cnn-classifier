"""Run with: streamlit run app.py"""
from pathlib import Path

import streamlit as st

from src.inference import decode_upload, load_checkpoint, predict_score

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models" / "best.keras"

st.set_page_config(page_title="Chest X-ray CNN Demo", page_icon="🩻")
st.title("Chest X-ray CNN Demo")
st.warning("Educational prototype only. This model is not clinically validated and must not be used for diagnosis or treatment.")
st.write("Upload a PNG or JPEG chest X-ray to view the custom CNN's output.")


@st.cache_resource
def cached_checkpoint(path, modified):
    """Reuse the model until the checkpoint changes."""
    return load_checkpoint(path)


upload = st.file_uploader("Chest X-ray image", type=["png", "jpg", "jpeg"])
if not CHECKPOINT.is_file():
    st.info("Add the Colab checkpoint as models/best.keras to enable predictions. See PROTOTYPE.md.")
elif upload is not None:
    try:
        image, tensor = decode_upload(upload.getvalue())
        st.image(image, caption="Uploaded grayscale image", width=350, clamp=True)
        if st.button("Run CNN prediction"):
            model = cached_checkpoint(str(CHECKPOINT), CHECKPOINT.stat().st_mtime_ns)
            score = predict_score(model, tensor)
            label = "PNEUMONIA" if score >= 0.5 else "NORMAL"
            st.subheader(f"Model class: {label}")
            st.metric("Pneumonia sigmoid score", f"{score:.3f}")
            st.progress(score)
            st.caption("The class threshold is 0.5. The score is not a calibrated clinical probability.")
    except (ValueError, OSError, ImportError) as exc:
        st.error(f"Prediction unavailable: {exc}")
