import streamlit as st
import pandas as pd
from PIL import Image, ImageDraw
import numpy as np

from model_utils import (
    load_model,
    predict,
    COCO_CLASSES,
    save_result,
)


st.set_page_config(
    page_title="Object Detection App",
    layout="wide"
)


st.markdown(
    """
    <style>
    div[data-baseweb="slider"] > div > div {
        background: #ff4b4b;
    }
    </style>
    """,
    unsafe_allow_html=True
)

with st.sidebar:
    st.header("Configuration")

    st.write("Select Input Type:")
    input_type = st.radio(
        "input_type",
        ["Image"],
        label_visibility="collapsed"
    )

    st.write("Confidence Threshold:")
    conf_threshold = st.slider(
        "conf",
        0.0,
        1.0,
        0.40,
        0.05,
        label_visibility="collapsed"
    )

    st.markdown(
        f"<span style='color:#ff4b4b; font-weight:bold;'>{conf_threshold:.2f}</span>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    with st.expander("Instructions"):
        st.write("Upload an image to detect objects using RetinaNet.")

    with st.expander("About"):
        st.write("High-accuracy object detection using a pretrained RetinaNet model.")

    st.markdown("---")
    st.write("Made by **Rohit Jha**")

st.title("RetinaNet Object Detection")

uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    model = load_model()

    with st.spinner("Processing..."):
        boxes, labels, scores, counts = predict(
            image=image,
            model=model,
            threshold=conf_threshold
        )

        # Draw detections
        draw_img = image.copy()
        draw = ImageDraw.Draw(draw_img)

        for box, label, score in zip(boxes, labels, scores):
            draw.rectangle(
                [(box[0], box[1]), (box[2], box[3])],
                outline="#ff4b4b",
                width=4
            )

            text = f"{COCO_CLASSES[label]} {score:.2f}"
            draw.text(
                (box[0], max(0, box[1] - 14)),
                text,
                fill="#ff4b4b"
            )

        save_path = save_result(draw_img)

    st.success("Image processed successfully.")


    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Detected Image")
        st.image(draw_img, use_container_width=True)

 
    st.header("Detection Dashboard")

    if len(scores) > 0:
        avg_conf = float(np.mean(scores))
        max_conf = float(np.max(scores))
        min_conf = float(np.min(scores))

        c1, c2, c3 = st.columns(3)
        c1.metric("Average Confidence", f"{avg_conf:.2f}")
        c2.metric("Max Confidence", f"{max_conf:.2f}")
        c3.metric("Min Confidence", f"{min_conf:.2f}")
    else:
        st.info("No detections above the confidence threshold.")

    st.header("Detection Counts")

    if counts:
        cols = st.columns(len(counts))
        for i, (name, count) in enumerate(counts.items()):
            cols[i].metric(label=name, value=count)


    st.header("Per-Class Confidence")

    if len(scores) > 0:
        data = []
        for label, score in zip(labels, scores):
            class_name = COCO_CLASSES[label]
            if class_name != "N/A":
                data.append({
                    "Class": class_name,
                    "Confidence": score
                })

        df = pd.DataFrame(data)

        summary_df = (
            df.groupby("Class")
            .agg(
                Count=("Confidence", "count"),
                Avg_Confidence=("Confidence", "mean"),
                Max_Confidence=("Confidence", "max")
            )
            .reset_index()
        )

        summary_df["Avg_Confidence"] = summary_df["Avg_Confidence"].round(2)
        summary_df["Max_Confidence"] = summary_df["Max_Confidence"].round(2)

        st.table(summary_df)
    else:
        st.info("No confidence data available.")

    st.info(f"Image saved to: {save_path}")
