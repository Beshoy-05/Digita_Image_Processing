"""
Digital Image Processing Algorithms

Each algorithm is implemented in its own function using NumPy / loops
(no cv2.medianBlur, cv2.Sobel, etc.).
"""

import numpy as np
from scipy import ndimage
from sklearn.neighbors import KNeighborsClassifier


# ==============================================================================
# Grayscale & Binary Thresholding
# ==============================================================================

def to_grayscale(img):
    """RGB -> Grayscale: 0.299*R + 0.587*G + 0.114*B."""
    if img.ndim == 2:
        return img.astype(np.uint8)
    r = img[:, :, 0].astype(np.float64)
    g = img[:, :, 1].astype(np.float64)
    b = img[:, :, 2].astype(np.float64)
    gray = (0.299 * r + 0.587 * g + 0.114 * b).astype(np.uint8)
    return gray


def to_binary(img, threshold=128):
    """Grayscale -> Binary using threshold T."""
    gray = to_grayscale(img)
    binary = np.where(gray >= threshold, 255, 0).astype(np.uint8)
    return binary


# ==============================================================================
# Brightness, Contrast Stretching, Gamma, Histogram Equalization
# ==============================================================================

def adjust_brightness(img, bias=50):
    """Add brightness bias and clip to [0, 255]."""
    bright = img.astype(np.int32) + bias
    return np.clip(bright, 0, 255).astype(np.uint8)


def contrast_stretching(img):
    """Min-Max contrast stretching per RGB channel."""
    stretched = np.zeros_like(img, dtype=np.uint8)
    for c in range(3):
        channel = img[:, :, c].astype(np.float32)
        r_min = np.min(channel)
        r_max = np.max(channel)
        if r_max > r_min:
            stretched[:, :, c] = np.clip(
                (channel - r_min) * 255.0 / (r_max - r_min), 0, 255
            ).astype(np.uint8)
        else:
            stretched[:, :, c] = channel.astype(np.uint8)
    return stretched


def gamma_correction(img, gamma=0.5):
    """Power-law gamma correction across all RGB channels."""
    normalized = img.astype(np.float32) / 255.0
    corrected = np.power(normalized, gamma)
    return np.clip(corrected * 255.0, 0, 255).astype(np.uint8)


def histogram_equalization(img):
    """Grayscale Histogram Equalization using CDF & LUT."""
    gray = to_grayscale(img)
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = hist.cumsum()
    cdf_min = cdf[cdf > 0].min()
    total_pixels = gray.size

    if total_pixels > cdf_min:
        lut = np.round((cdf - cdf_min) * 255.0 / (total_pixels - cdf_min))
        lut = np.clip(lut, 0, 255).astype(np.uint8)
    else:
        lut = np.arange(256, dtype=np.uint8)

    return lut[gray]


# ==============================================================================
# Average Filter & Median Filter
# ==============================================================================

def average_filter(img, filter_size=3):
    """Low-pass spatial average filter (default 3x3 mask = 1/9)."""
    m, n, _ = img.shape
    pad = filter_size // 2
    weight = 1.0 / (filter_size * filter_size)

    acc = np.zeros((m - 2 * pad, n - 2 * pad, 3), dtype=np.float64)
    for s in range(-pad, pad + 1):
        for t in range(-pad, pad + 1):
            acc += img[pad + s : m - pad + s, pad + t : n - pad + t, :] * weight

    img_new = np.zeros((m, n), dtype=np.uint8)
    img_new[pad : m - pad, pad : n - pad] = np.mean(acc, axis=2).astype(np.uint8)
    return img_new


def median_filter(img, filter_size=3):
    """Non-linear order-statistic median filter per RGB channel."""
    m, n, c = img.shape
    pad = filter_size // 2
    img_new = np.zeros_like(img, dtype=np.uint8)

    for k in range(c):
        neighbors = []
        for s in range(-pad, pad + 1):
            for t in range(-pad, pad + 1):
                neighbors.append(img[pad + s : m - pad + s, pad + t : n - pad + t, k])
        stacked = np.stack(neighbors, axis=-1)
        stacked.sort(axis=-1)
        mid = (filter_size * filter_size) // 2
        img_new[pad : m - pad, pad : n - pad, k] = stacked[:, :, mid]

    return img_new


# ==============================================================================
# Sobel & Laplacian Edge Detection
# ==============================================================================

def sobel_edge_detection(img):
    """First-order derivative Sobel edge detection."""
    gray = to_grayscale(img).astype(np.float64)
    rows, cols = gray.shape

    Gx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    Gy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

    gradient_x = np.zeros((rows, cols), dtype=np.float64)
    gradient_y = np.zeros((rows, cols), dtype=np.float64)

    for s in range(-1, 2):
        for t in range(-1, 2):
            shifted = gray[1 + s : rows - 1 + s, 1 + t : cols - 1 + t]
            gradient_x[1:-1, 1:-1] += shifted * Gx[s + 1, t + 1]
            gradient_y[1:-1, 1:-1] += shifted * Gy[s + 1, t + 1]

    magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
    if magnitude.max() > 0:
        magnitude = magnitude / magnitude.max() * 255.0
    return magnitude.astype(np.uint8)


def laplacian_edge_detection(img):
    """Second-order derivative Laplacian edge detection, 4-neighborhood."""
    gray = to_grayscale(img).astype(np.float64)
    rows, cols = gray.shape

    kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64)
    laplacian = np.zeros((rows, cols), dtype=np.float64)

    for s in range(-1, 2):
        for t in range(-1, 2):
            if kernel[s + 1, t + 1] != 0:
                shifted = gray[1 + s : rows - 1 + s, 1 + t : cols - 1 + t]
                laplacian[1:-1, 1:-1] += shifted * kernel[s + 1, t + 1]

    laplacian = np.abs(laplacian)
    if laplacian.max() > 0:
        laplacian = laplacian / laplacian.max() * 255.0
    return laplacian.astype(np.uint8)


# ==============================================================================
# Ideal & Gaussian Frequency Domain Filters (FFT)
# ==============================================================================

def _distance_grid(rows, cols):
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    return np.sqrt((x - ccol) ** 2 + (y - crow) ** 2)


def ideal_low_pass(img, cutoff=50):
    """Ideal Low Pass Filter in Frequency Domain."""
    gray = to_grayscale(img)
    fshift = np.fft.fftshift(np.fft.fft2(gray))
    dist = _distance_grid(*gray.shape)
    mask = (dist <= cutoff).astype(np.float64)
    img_back = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift * mask)))
    return np.clip(img_back, 0, 255).astype(np.uint8)


def ideal_high_pass(img, cutoff=50):
    """Ideal High Pass Filter in Frequency Domain."""
    gray = to_grayscale(img)
    fshift = np.fft.fftshift(np.fft.fft2(gray))
    dist = _distance_grid(*gray.shape)
    mask = (dist > cutoff).astype(np.float64)
    img_back = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift * mask)))
    if img_back.max() > 0:
        img_back = img_back / img_back.max() * 255.0
    return img_back.astype(np.uint8)


def gaussian_low_pass(img, cutoff=50):
    """Gaussian Low Pass Filter in Frequency Domain."""
    gray = to_grayscale(img)
    fshift = np.fft.fftshift(np.fft.fft2(gray))
    dist = _distance_grid(*gray.shape)
    mask = np.exp(-(dist**2) / (2.0 * (cutoff**2)))
    img_back = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift * mask)))
    return np.clip(img_back, 0, 255).astype(np.uint8)


def gaussian_high_pass(img, cutoff=50):
    """Gaussian High Pass Filter in Frequency Domain."""
    gray = to_grayscale(img)
    fshift = np.fft.fftshift(np.fft.fft2(gray))
    dist = _distance_grid(*gray.shape)
    mask = 1.0 - np.exp(-(dist**2) / (2.0 * (cutoff**2)))
    img_back = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift * mask)))
    if img_back.max() > 0:
        img_back = img_back / img_back.max() * 255.0
    return img_back.astype(np.uint8)


# ==============================================================================
# Butterworth Low Pass & High Pass Sharpening (FFT)
# ==============================================================================

def butterworth_low_pass(img, cutoff=40, order=2):
    """Butterworth Low Pass Filter (FFT smoothing)."""
    gray = to_grayscale(img)
    dft_shift = np.fft.fftshift(np.fft.fft2(gray))
    dist = _distance_grid(*gray.shape)
    mask = 1.0 / (1.0 + (dist / cutoff) ** (2 * order))
    img_back = np.abs(np.fft.ifft2(np.fft.ifftshift(dft_shift * mask)))
    return np.clip(img_back, 0, 255).astype(np.uint8)


def butterworth_high_pass_sharpen(img, cutoff=30, order=2, strength=1.0):
    """Butterworth High Pass Sharpening (FFT)."""
    gray = to_grayscale(img).astype(np.float64)
    dft_shift = np.fft.fftshift(np.fft.fft2(gray))
    dist = _distance_grid(*gray.shape)
    low_pass_mask = 1.0 / (1.0 + (dist / cutoff) ** (2 * order))
    high_pass_mask = 1.0 - low_pass_mask

    high_freq_edges = np.real(np.fft.ifft2(np.fft.ifftshift(dft_shift * high_pass_mask)))
    sharpened = gray + (strength * high_freq_edges)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


# ==============================================================================
# Edge-Based Segmentation (+ Hole Filling) & KNN Color Segmentation
# ==============================================================================

def edge_based_segmentation(img, threshold=0.15):
    """Edge-based segmentation: Gaussian + Sobel + Threshold + Hole Filling."""
    gray = to_grayscale(img).astype(np.float64) / 255.0
    smoothed = ndimage.gaussian_filter(gray, sigma=1.0)
    gx = ndimage.sobel(smoothed, axis=1)
    gy = ndimage.sobel(smoothed, axis=0)
    magnitude = np.sqrt(gx**2 + gy**2)

    canny_like = magnitude > threshold
    filled = ndimage.binary_fill_holes(canny_like)
    return (filled * 255).astype(np.uint8)


def knn_color_segmentation(img, k=3):
    """KNN Color Segmentation (K=3)."""
    X_train = [
        [255, 0, 0],    # Class 0: Red
        [250, 10, 10],
        [0, 255, 0],    # Class 1: Green
        [10, 250, 10],
        [0, 0, 255],    # Class 2: Blue
        [10, 10, 250],
    ]
    y_train = [0, 0, 1, 1, 2, 2]

    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)

    pixels = img.reshape(-1, 3)
    labels = knn.predict(pixels).reshape(img.shape[:2])

    # Viridis colors for classes 0, 1, 2 (matches plt.imshow(..., cmap="viridis"))
    palette = np.array(
        [
            [68, 1, 84],     # Class 0: Dark Purple
            [33, 145, 140],  # Class 1: Teal
            [253, 231, 37],  # Class 2: Yellow
        ],
        dtype=np.uint8,
    )
    return palette[labels]


# ==============================================================================
# BONUS: Add Salt & Pepper Noise (to test noise removal)
# ==============================================================================

def add_salt_and_pepper_noise(img, ratio=0.05):
    """Add Salt & Pepper noise so the user can test noise removal."""
    noisy = img.copy()
    rand = np.random.random(img.shape[:2])
    noisy[rand < ratio / 2] = 0       # Pepper (black)
    noisy[(rand >= ratio / 2) & (rand < ratio)] = 255  # Salt (white)
    return noisy
