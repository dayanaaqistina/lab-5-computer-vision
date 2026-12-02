"""
BSD3513 Introduction to Artificial Intelligence - Lab Report 5
Chapter 5: Computer Vision

CPU-based image classification web app using a pre-trained ResNet18
(ImageNet weights), PyTorch/Torchvision and Streamlit.

Run locally:
    pip install -r requirements.txt
    streamlit run StudentID_Lab5.py
"""

# ---------------------------------------------------------------------------
# Step 2: Import the required libraries
# ---------------------------------------------------------------------------
import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models
from PIL import Image
import pandas as pd

# ---------------------------------------------------------------------------
# Step 1: Create the Streamlit application (page title and layout)
# NOTE: set_page_config must be the first Streamlit command in the script.
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ResNet18 Image Classifier",
    page_icon="🖼️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Step 3: Configure the application to run on CPU only
# ---------------------------------------------------------------------------
DEVICE = torch.device("cpu")
torch.set_num_threads(2)  # keep CPU usage modest on free hosting tiers


# ---------------------------------------------------------------------------
# Step 4: Load pre-trained ResNet18 and set it to evaluation mode
# Step 5: Get the recommended preprocessing transforms for those weights
# st.cache_resource loads the model once and reuses it across reruns/users.
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading ResNet18 pre-trained weights...")
def load_model():
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.to(DEVICE)
    model.eval()  # disables dropout / uses running stats in BatchNorm
    preprocess = weights.transforms()  # Resize(256) -> CenterCrop(224) -> ToTensor -> Normalize
    categories = weights.meta["categories"]  # the 1000 ImageNet class names
    return model, preprocess, categories


model, preprocess, categories = load_model()


# ---------------------------------------------------------------------------
# Step 7 & 8: Inference (no gradients) + softmax + top-5
# ---------------------------------------------------------------------------
def predict_top5(image: Image.Image):
    """Return a DataFrame with the top-5 classes and their probabilities."""
    # PIL image -> preprocessed tensor of shape [3, 224, 224]
    tensor = preprocess(image)
    # Add batch dimension -> [1, 3, 224, 224]
    batch = tensor.unsqueeze(0).to(DEVICE)

    # No gradient computation is needed for inference (saves memory and time)
    with torch.no_grad():
        logits = model(batch)  # shape [1, 1000], raw scores

    # Softmax converts logits to probabilities that sum to 1
    probabilities = F.softmax(logits[0], dim=0)

    top_prob, top_idx = torch.topk(probabilities, k=5)

    return pd.DataFrame(
        {
            "Rank": range(1, 6),
            "Class": [categories[i] for i in top_idx.tolist()],
            "Probability": top_prob.tolist(),
        }
    )


# ---------------------------------------------------------------------------
# Step 6: User interface - upload an image (JPG / PNG)
# ---------------------------------------------------------------------------
st.title("🖼️ Image Classification with ResNet18 (CPU)")
st.write(
    "Upload a JPG or PNG image. A pre-trained **ResNet18** (ImageNet, 1000 classes) "
    "will predict what it contains and show the **top-5** classes with their probabilities."
)

with st.sidebar:
    st.header("About this app")
    st.markdown(
        "- **Model:** ResNet18 (11.7M parameters)\n"
        "- **Weights:** ImageNet-1K (V1)\n"
        "- **Input size:** 224 x 224 RGB\n"
        "- **Device:** CPU only\n"
        "- **Course:** BSD3513 Introduction to AI"
    )
    st.caption(
        "ResNet18 has 18 weight layers built from residual blocks. "
        "Skip connections let gradients flow through deep networks."
    )

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is None:
    st.info("Please upload an image to begin.")
else:
    try:
        # Convert("RGB") handles PNGs with alpha channel and greyscale images
        image = Image.open(uploaded_file).convert("RGB")
    except Exception as exc:
        st.error(f"Could not read the image: {exc}")
        st.stop()

    col_img, col_result = st.columns(2)

    with col_img:
        st.subheader("Uploaded image")
        st.image(image, use_container_width=True)
        st.caption(f"Original size: {image.width} x {image.height} pixels")

    with st.spinner("Running inference on CPU..."):
        results = predict_top5(image)

    with col_result:
        st.subheader("Top-5 predictions")
        top1 = results.iloc[0]
        st.success(f"Top-1: **{top1['Class']}** ({top1['Probability'] * 100:.2f}%)")

        table = results.copy()
        table["Probability"] = (table["Probability"] * 100).round(2).astype(str) + " %"
        st.dataframe(table, hide_index=True, use_container_width=True)

    # -----------------------------------------------------------------------
    # Step 9: Visualise the probabilities with a bar chart
    # -----------------------------------------------------------------------
    st.subheader("Prediction probabilities")
    chart_df = results.set_index("Class")[["Probability"]]
    st.bar_chart(chart_df)

    # Helpful interpretation of confidence
    if top1["Probability"] >= 0.80:
        st.caption("High confidence: the model is very sure about the top class.")
    elif top1["Probability"] >= 0.40:
        st.caption("Moderate confidence: the top class is likely, but alternatives are plausible.")
    else:
        st.caption(
            "Low confidence: probability is spread across classes. The image may contain "
            "objects outside the 1000 ImageNet classes, or several objects at once."
        )
