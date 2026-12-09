"""VIFB-compatible metrics used by the EVIF evaluation protocol.

The formulas follow the official MATLAB implementations in:
https://github.com/xingchenzhang/VIFB/tree/master/metrics
Audited against VIFB commit 22b2ea9d91499cc5962d9bdcae9c290270f0fade.
"""

import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import convolve2d


METRICS = ["CE", "EN", "MI", "AG", "SSIM", "QCB"]
METRIC_PROTOCOL = "VIFB"


def _as_grayscale(image):
    image = np.asarray(image)
    image = np.squeeze(image)
    if image.ndim != 2:
        raise ValueError(f"VIFB metrics require a grayscale image, got shape {image.shape}")
    return image


def to_uint8(image):
    """Convert EVIF dataset tensors to the uint8 images consumed by VIFB."""
    image = _as_grayscale(image)
    if image.dtype == np.uint8:
        return image
    image = image.astype(np.float64)
    if float(np.min(image)) >= 0.0 and float(np.max(image)) <= 1.0:
        image = image * 255.0
    return np.clip(image, 0, 255).astype(np.uint8)


def _validate_triplet(vis, ir, fused):
    vis = to_uint8(vis)
    ir = to_uint8(ir)
    fused = to_uint8(fused)
    if vis.shape != ir.shape or vis.shape != fused.shape:
        raise ValueError(
            "VIFB metrics require aligned images with identical shapes, got "
            f"VIS={vis.shape}, IR={ir.shape}, fused={fused.shape}"
        )
    return vis, ir, fused


def _histogram_probabilities(image):
    counts = np.bincount(to_uint8(image).ravel(), minlength=256).astype(np.float64)
    return counts / counts.sum()


def _cross_entropy_pair(source, fused):
    source_prob = _histogram_probabilities(source)
    fused_prob = _histogram_probabilities(fused)
    valid = (source_prob != 0) & (fused_prob != 0)
    return float(
        np.sum(source_prob[valid] * np.log2(source_prob[valid] / fused_prob[valid]))
    )


def cross_entropy(vis, ir, fused):
    """VIFB CE: mean KL-style histogram distance from both sources to fusion."""
    return (_cross_entropy_pair(vis, fused) + _cross_entropy_pair(ir, fused)) / 2.0


def entropy(fused):
    probabilities = _histogram_probabilities(fused)
    probabilities = probabilities[probabilities != 0]
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _normalize_unit(image):
    image = _as_grayscale(image).astype(np.float64)
    minimum = float(np.min(image))
    maximum = float(np.max(image))
    if maximum == minimum:
        return np.zeros_like(image)
    return (image - minimum) / (maximum - minimum)


def _matlab_positive_round(values):
    return np.floor(values + 0.5)


def _mutual_information_pair(first, second):
    first = _normalize_unit(first)
    second = _normalize_unit(second)
    rows = min(first.shape[0], second.shape[0])
    cols = min(first.shape[1], second.shape[1])
    first = _matlab_positive_round(first[:rows, :cols] * 255.0).astype(np.int64)
    second = _matlab_positive_round(second[:rows, :cols] * 255.0).astype(np.int64)

    joint_counts = np.bincount(
        (first.ravel() * 256) + second.ravel(), minlength=256 * 256
    ).reshape(256, 256)
    first_counts = np.bincount(first.ravel(), minlength=256)
    second_counts = np.bincount(second.ravel(), minlength=256)

    def information(counts):
        probabilities = counts[counts != 0].astype(np.float64) / counts.sum()
        return float(-np.sum(probabilities * np.log(probabilities)))

    return information(first_counts) + information(second_counts) - information(joint_counts)


def mutual_information(vis, ir, fused):
    """VIFB MI: natural-log MI with independent min-max quantization."""
    return _mutual_information_pair(vis, fused) + _mutual_information_pair(ir, fused)


def average_gradient(fused):
    """VIFB AG using MATLAB-gradient-equivalent central differences."""
    fused = _as_grayscale(fused).astype(np.float64)
    rows, cols = fused.shape
    if rows < 2 or cols < 2:
        raise ValueError("VIFB average gradient requires images of at least 2x2 pixels")
    gradient_y, gradient_x = np.gradient(fused, 1.0, 1.0)
    magnitude = np.sqrt((gradient_x ** 2 + gradient_y ** 2) / 2.0)
    return float(np.sum(magnitude) / ((rows - 1) * (cols - 1)))


def _gaussian_kernel(size, sigma):
    radius = size // 2
    coordinates = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel_1d = np.exp(-(coordinates ** 2) / (2.0 * sigma ** 2))
    kernel = np.outer(kernel_1d, kernel_1d)
    return kernel / kernel.sum()


def _ssim_pair(first, second):
    first = _as_grayscale(first).astype(np.float64)
    second = _as_grayscale(second).astype(np.float64)
    if min(first.shape) < 11:
        raise ValueError("VIFB SSIM requires both image dimensions to be at least 11")

    window = _gaussian_kernel(11, 1.5)
    mean_first = convolve2d(first, window, mode="valid")
    mean_second = convolve2d(second, window, mode="valid")
    mean_first_sq = mean_first * mean_first
    mean_second_sq = mean_second * mean_second
    mean_product = mean_first * mean_second

    variance_first = convolve2d(first * first, window, mode="valid") - mean_first_sq
    variance_second = convolve2d(second * second, window, mode="valid") - mean_second_sq
    covariance = convolve2d(first * second, window, mode="valid") - mean_product

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ssim_map = (
        (2.0 * mean_product + c1) * (2.0 * covariance + c2)
    ) / (
        (mean_first_sq + mean_second_sq + c1)
        * (variance_first + variance_second + c2)
    )
    return float(np.mean(ssim_map))


def structural_similarity(vis, ir, fused):
    """VIFB SSIM: source-to-fusion SSIM values summed across both modalities."""
    return _ssim_pair(vis, fused) + _ssim_pair(ir, fused)


def _normalize_255(image):
    image = _as_grayscale(image).astype(np.float64)
    minimum = float(np.min(image))
    maximum = float(np.max(image))
    if maximum == 0.0 and minimum == 0.0:
        return image
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized = (image - minimum) / (maximum - minimum)
    return _matlab_positive_round(normalized * 255.0)


def _freqspace_vector(length):
    if length % 2 == 0:
        return np.arange(-length, length, 2, dtype=np.float64) / length
    return np.arange(-length + 1, length, 2, dtype=np.float64) / length


def _gaussian_filter_1d(sigma):
    coordinates = np.arange(-15, 16, dtype=np.float64)
    return np.exp(-(coordinates ** 2) / (2.0 * sigma ** 2)) / (
        np.sqrt(2.0 * np.pi) * sigma
    )


def _filter_same(image, kernel_1d):
    filtered = convolve1d(image, kernel_1d, axis=0, mode="constant", cval=0.0)
    return convolve1d(filtered, kernel_1d, axis=1, mode="constant", cval=0.0)


def _local_contrast(image):
    low_sigma = _filter_same(image, _gaussian_filter_1d(2.0))
    high_sigma = _filter_same(image, _gaussian_filter_1d(4.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (low_sigma / high_sigma) - 1.0


def chen_blum_qcb(vis, ir, fused):
    """Chen-Blum QCB ported from VIFB's official metricsQcb.m."""
    vis = _normalize_255(vis)
    ir = _normalize_255(ir)
    fused = _normalize_255(fused)
    rows, cols = fused.shape

    horizontal, vertical = np.meshgrid(
        _freqspace_vector(cols), _freqspace_vector(rows)
    )
    horizontal = (cols / 30.0) * horizontal
    vertical = (rows / 30.0) * vertical
    radius = np.sqrt(horizontal ** 2 + vertical ** 2)
    sensitivity = np.exp(-((radius / 15.3870) ** 2)) - (
        0.7622 * np.exp(-((radius / 1.3456) ** 2))
    )

    def contrast_response(image):
        spectrum = np.fft.fftshift(np.fft.fft2(image))
        filtered = np.fft.ifft2(np.fft.ifftshift(spectrum * sensitivity))
        contrast = np.abs(_local_contrast(filtered))
        return (contrast ** 3) / (contrast ** 2 + 0.0001)

    vis_contrast = contrast_response(vis)
    ir_contrast = contrast_response(ir)
    fused_contrast = contrast_response(fused)

    with np.errstate(divide="ignore", invalid="ignore"):
        vis_mask = (vis_contrast < fused_contrast).astype(np.float64)
        ir_mask = (ir_contrast < fused_contrast).astype(np.float64)
        vis_quality = (
            (vis_contrast / fused_contrast) * vis_mask
            + (fused_contrast / vis_contrast) * (1.0 - vis_mask)
        )
        ir_quality = (
            (ir_contrast / fused_contrast) * ir_mask
            + (fused_contrast / ir_contrast) * (1.0 - ir_mask)
        )
        saliency_denominator = (vis_contrast ** 2) + (ir_contrast ** 2)
        vis_saliency = (vis_contrast ** 2) / saliency_denominator
        ir_saliency = (ir_contrast ** 2) / saliency_denominator
        quality = (vis_saliency * vis_quality) + (ir_saliency * ir_quality)

    return float(np.mean(quality))


def metric_row(fused, vis, ir):
    vis, ir, fused = _validate_triplet(vis, ir, fused)
    return {
        "CE": cross_entropy(vis, ir, fused),
        "EN": entropy(fused),
        "MI": mutual_information(vis, ir, fused),
        "AG": average_gradient(fused),
        "SSIM": structural_similarity(vis, ir, fused),
        "QCB": chen_blum_qcb(vis, ir, fused),
    }
