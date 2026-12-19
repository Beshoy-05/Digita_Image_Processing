import io
import numpy as np
import streamlit as st
from PIL import Image
import algorithms as alg

st.set_page_config(page_title="DIP Image Processing App", layout="wide")
st.title("Digital Image Processing Web App")
st.write("Upload an image (JPG / PNG), pick what you want to do, and click **Apply**.")

# 1. Upload Image
uploaded = st.file_uploader("Upload Image (JPG / PNG)", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    file_id = f"{uploaded.name}_{uploaded.size}"
    if st.session_state.get("file_id") != file_id:
        st.session_state["file_id"] = file_id
        st.session_state["input_img"] = np.array(Image.open(uploaded).convert("RGB"))
        st.session_state["result_img"] = None
        st.session_state["info"] = None

# 2. Goal Dropdown (User chooses the goal; backend picks the algorithm)
OPTIONS = [
    "Convert to grayscale",
    "Black & white (binary)",
    "Brighter / darker",
    "Improve contrast — Stretch colors",
    "Improve contrast — Histogram equalization",
    "Fix dark / bright image (Gamma)",
    "Remove noise — Salt & pepper (Median)",
    "Remove noise — Smooth noise (Average)",
    "Blur / smooth — Average filter",
    "Blur / smooth — Gaussian low pass (FFT)",
    "Blur / smooth — Butterworth low pass (FFT)",
    "Detect edges — Strong edges (Sobel)",
    "Detect edges — Fine edges (Laplacian)",
    "Sharpen (Butterworth high pass)",
    "Frequency filter — Ideal low pass",
    "Frequency filter — Ideal high pass",
    "Frequency filter — Gaussian low pass",
    "Frequency filter — Gaussian high pass",
    "Separate objects — Edge + hole filling",
    "Separate objects — KNN color segmentation",
]

choice = st.selectbox("Choose what you want to do:", OPTIONS)

# 3. Bonus Sliders (only show the relevant parameter for the chosen goal)
threshold = 128
bias = 50
gamma = 0.5
filter_size = 3
cutoff = 50
edge_threshold = 0.15

if choice == "Black & white (binary)":
    threshold = st.slider("Threshold (T)", 0, 255, 128)
elif choice == "Brighter / darker":
    bias = st.slider("Brightness Bias", -150, 150, 50)
elif choice == "Fix dark / bright image (Gamma)":
    gamma = st.slider("Gamma (< 1 brightens dark images, > 1 darkens bright images)", 0.2, 3.0, 0.5, 0.1)
elif choice in ("Remove noise — Salt & pepper (Median)", "Remove noise — Smooth noise (Average)", "Blur / smooth — Average filter"):
    filter_size = st.select_slider("Filter Size", options=[3, 5, 7], value=3)
elif any(k in choice for k in ("Frequency filter", "low pass", "Sharpen")):
    default_c = 40 if "Butterworth low" in choice else (30 if "Sharpen" in choice else 50)
    cutoff = st.slider("Cutoff Radius (R / D0)", 10, 150, default_c, 5, key=f"cutoff_{choice}")
elif choice == "Separate objects — Edge + hole filling":
    edge_threshold = st.slider("Edge Threshold", 0.05, 0.50, 0.15, 0.01)

# 4. Action Buttons
col_a, col_b, col_c = st.columns([1, 1, 2])
apply_clicked = col_a.button("Apply", type="primary", width="stretch")
noise_clicked = col_b.button("Add Noise (Test)", width="stretch")
chain_clicked = False
if st.session_state.get("result_img") is not None:
    chain_clicked = col_c.button("Use Result as New Input (Chain Filters)", width="stretch")

if "input_img" in st.session_state:
    img = st.session_state["input_img"]

    if chain_clicked:
        res = st.session_state["result_img"]
        # Convert grayscale result back to 3-channel RGB so any next filter works seamlessly
        if res.ndim == 2:
            res = np.stack([res, res, res], axis=-1)
        st.session_state["input_img"] = res
        st.session_state["result_img"] = None
        st.session_state["info"] = "Result is now the input image. Pick the next filter and click Apply."
        st.rerun()

    if noise_clicked:
        st.session_state["result_img"] = alg.add_salt_and_pepper_noise(img, ratio=0.05)
        st.session_state["info"] = "Added Salt & Pepper Noise (5%) — click 'Use Result as New Input' to test noise removal."

    if apply_clicked:
        if choice == "Convert to grayscale":
            result, info = alg.to_grayscale(img), "RGB -> Grayscale"
        elif choice == "Black & white (binary)":
            result, info = alg.to_binary(img, threshold), f"Binary Thresholding T={threshold}"
        elif choice == "Brighter / darker":
            result, info = alg.adjust_brightness(img, bias), f"Brightness Adjustment bias={bias:+d}"
        elif choice == "Improve contrast — Stretch colors":
            result, info = alg.contrast_stretching(img), "Contrast Stretching per RGB channel"
        elif choice == "Improve contrast — Histogram equalization":
            result, info = alg.histogram_equalization(img), "Histogram Equalization CDF & LUT"
        elif choice == "Fix dark / bright image (Gamma)":
            result, info = alg.gamma_correction(img, gamma), f"Gamma Correction γ={gamma:.1f}"
        elif choice == "Remove noise — Salt & pepper (Median)":
            result, info = alg.median_filter(img, filter_size), f"Median Filter {filter_size}x{filter_size}"
        elif choice in ("Remove noise — Smooth noise (Average)", "Blur / smooth — Average filter"):
            result, info = alg.average_filter(img, filter_size), f"Average Filter {filter_size}x{filter_size}"
        elif choice == "Blur / smooth — Gaussian low pass (FFT)":
            result, info = alg.gaussian_low_pass(img, cutoff), f"Gaussian Low Pass FFT R={cutoff}"
        elif choice == "Blur / smooth — Butterworth low pass (FFT)":
            result, info = alg.butterworth_low_pass(img, cutoff), f"Butterworth Low Pass FFT D0={cutoff}"
        elif choice == "Detect edges — Strong edges (Sobel)":
            result, info = alg.sobel_edge_detection(img), "Sobel Edge Detection"
        elif choice == "Detect edges — Fine edges (Laplacian)":
            result, info = alg.laplacian_edge_detection(img), "Laplacian Edge Detection"
        elif choice == "Sharpen (Butterworth high pass)":
            result, info = alg.butterworth_high_pass_sharpen(img, cutoff), f"Butterworth High Pass Sharpening D0={cutoff}"
        elif choice == "Frequency filter — Ideal low pass":
            result, info = alg.ideal_low_pass(img, cutoff), f"Ideal Low Pass FFT R={cutoff}"
        elif choice == "Frequency filter — Ideal high pass":
            result, info = alg.ideal_high_pass(img, cutoff), f"Ideal High Pass FFT R={cutoff}"
        elif choice == "Frequency filter — Gaussian low pass":
            result, info = alg.gaussian_low_pass(img, cutoff), f"Gaussian Low Pass FFT R={cutoff}"
        elif choice == "Frequency filter — Gaussian high pass":
            result, info = alg.gaussian_high_pass(img, cutoff), f"Gaussian High Pass FFT R={cutoff}"
        elif choice == "Separate objects — Edge + hole filling":
            result, info = alg.edge_based_segmentation(img, edge_threshold), f"Edge-Based Segmentation + Hole Filling T={edge_threshold:.2f}"
        else:
            result, info = alg.knn_color_segmentation(img, k=3), "KNN Color Segmentation K=3"

        st.session_state["result_img"] = result
        st.session_state["info"] = f"Applied: {info}"

    if st.session_state.get("info"):
        st.info(st.session_state["info"])

    # 5. Side-by-Side Original & Result + Download Button
    left, right = st.columns(2)
    with left:
        st.subheader("Original Image")
        st.image(st.session_state["input_img"], width="stretch")

    with right:
        st.subheader("Result Image")
        if st.session_state.get("result_img") is not None:
            res = st.session_state["result_img"]
            st.image(res, width="stretch")

            buf = io.BytesIO()
            Image.fromarray(res).save(buf, format="PNG")
            st.download_button(
                label="Download Result",
                data=buf.getvalue(),
                file_name="dip_result.png",
                mime="image/png",
                width="stretch",
            )
        else:
            st.caption("Click **Apply** to see the result here.")
else:
    st.caption("Please upload a JPG or PNG image above to get started.")
