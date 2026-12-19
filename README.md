# Digital Image Processing — Python Web App (Streamlit)

A minimal **Python + Streamlit** web application for Digital Image Processing.

---

## How to Install and Run

1. Open a terminal inside this folder (`DIP_Python_Streamlit`).
2. Install the required libraries:
   ```powershell
   pip install -r requirements.txt
   ```
3. Run the web application:
   ```powershell
   streamlit run app.py
   ```
4. Your browser will open automatically at **http://localhost:8501**.

---

## Project Structure (2 Python Files Only)

| File | Purpose |
| :--- | :--- |
| `algorithms.py` | Every DIP algorithm in its own function (`to_grayscale`, `median_filter`, `sobel_edge_detection`, etc.), written using NumPy & loops without `cv2` filter calls |
| `app.py` | Minimal Streamlit web UI: upload JPG/PNG, goal dropdown, bonus sliders, Add Noise button, filter chaining, side-by-side Original vs. Result, and Download button |
| `requirements.txt` | Python package dependencies |

---

## Supported Operations

| # | Option | Function in `algorithms.py` |
| :---: | :--- | :--- |
| 1 | Convert to grayscale | `to_grayscale(img)` |
| 2 | Black & white (binary) | `to_binary(img, threshold=128)` |
| 3 | Brighter / darker | `adjust_brightness(img, bias=50)` |
| 4 | Improve contrast | `contrast_stretching(img)`, `histogram_equalization(img)` |
| 5 | Fix dark / bright image | `gamma_correction(img, gamma=0.5)` |
| 6 | Remove noise | `median_filter(img, filter_size=3)`, `average_filter(img, filter_size=3)` |
| 7 | Blur / smooth | `average_filter`, `gaussian_low_pass`, `butterworth_low_pass` |
| 8 | Detect edges | `sobel_edge_detection(img)`, `laplacian_edge_detection(img)` |
| 9 | Sharpen | `butterworth_high_pass_sharpen(img, cutoff=30)` |
| 10 | Frequency filters | `ideal_low_pass`, `ideal_high_pass`, `gaussian_low_pass`, `gaussian_high_pass` |
| 11 | Separate objects (segmentation) | `edge_based_segmentation(img, threshold=0.15)`, `knn_color_segmentation(img, k=3)` |

## Bonus Features Included
- Interactive sliders for threshold, brightness bias, gamma, filter size, cutoff radius, and edge threshold.
- **Add Noise (Test)** button to add Salt & Pepper noise for testing noise removal.
- **Use Result as New Input (Chain Filters)** button to apply multiple filters sequentially.
