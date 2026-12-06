"""Deterministic rotation-invariant features for sparse pixel supervision.

All filters use reflect borders and an explicit finite halo. No patch-wise
normalization: the same pixel has the same features in training and inference.
"""
import cv2
import numpy as np

FEATURE_VERSION = 'multiscale_gray_v2'
HALO = 80


def pixel_features(image):
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raw = image.astype(np.float32)/255.
    border = cv2.BORDER_REFLECT_101
    def blur(a, sigma):
        k = 2*int(np.ceil(3*sigma))+1
        return cv2.GaussianBlur(a, (k, k), sigma, borderType=border)
    features = [raw]
    for sigma in (.7, 1.5, 3., 6., 12.):
        smooth = blur(raw, sigma)
        coarse = blur(raw, 2*sigma)
        dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, scale=sigma/8, borderType=border)
        dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, scale=sigma/8, borderType=border)
        dxx = cv2.Sobel(smooth, cv2.CV_32F, 2, 0, ksize=3, scale=sigma*sigma/4, borderType=border)
        dyy = cv2.Sobel(smooth, cv2.CV_32F, 0, 2, ksize=3, scale=sigma*sigma/4, borderType=border)
        dxy = cv2.Sobel(smooth, cv2.CV_32F, 1, 1, ksize=3, scale=sigma*sigma/4, borderType=border)
        disc = np.sqrt(np.maximum(0, (dxx-dyy)**2+4*dxy*dxy))
        lo = .5*(dxx+dyy-disc);hi = .5*(dxx+dyy+disc)
        swap = np.abs(lo)>np.abs(hi)
        small = np.where(swap, hi, lo);large = np.where(swap, lo, hi)
        features.extend([smooth, (smooth-coarse)*8, np.hypot(dx, dy)*8, small*8, large*8])
    for sigma in (3., 8., 16.):
        mean = blur(raw, sigma)
        std = np.sqrt(np.maximum(0, blur(raw*raw, sigma)-mean*mean))
        features.extend([std*8, (raw-mean)/(std+.02)])
    result = np.stack(features, axis=-1).astype(np.float32)
    assert np.isfinite(result).all()
    return result
