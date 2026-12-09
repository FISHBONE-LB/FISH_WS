"""Depth preview only; never repair or replace the input measurement array."""
import cv2
import numpy as np


INVALID_RGB = (24, 12, 6)


class DepthRenderer:
    def __init__(self, range_mm=6000, denoise=True):
        self.denoise = denoise
        self.set_range(range_mm)

    def set_range(self, range_mm):
        if range_mm not in (4000, 6000, 10000):
            raise ValueError("Unsupported depth preview range")
        self.range_mm = range_mm
        values = np.arange(65536, dtype=np.uint32)
        levels = np.rint(np.minimum(values, range_mm)*(255./range_mm)).astype(np.uint8)
        self.lut = cv2.applyColorMap(levels[:, None], cv2.COLORMAP_TURBO)[:, 0, ::-1].copy()
        self.lut[(values == 0) | (values >= 10000)] = INVALID_RGB

    def render(self, depth_mm):
        display = depth_mm
        if self.denoise and min(depth_mm.shape) >= 3:
            valid = ((depth_mm > 0) & (depth_mm < 10000)).astype(np.uint8)
            interior = cv2.erode(valid, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            median = cv2.medianBlur(depth_mm, 3)
            # Smooth only small variations inside fully measured regions. Keep
            # invalid pixels, isolated returns and depth discontinuities intact.
            difference = cv2.absdiff(median, depth_mm)
            display = np.where((interior != 0) & (difference <= 80), median, depth_mm)
        return np.take(self.lut, display, axis=0, mode="clip")


def depth_metrics(depth_mm):
    valid = (depth_mm > 0) & (depth_mm < 10000)
    fraction = float(np.count_nonzero(valid))/depth_mm.size if depth_mm.size else 0.
    cy, cx = np.array(depth_mm.shape)//2
    patch = depth_mm[max(0, cy-4):cy+5, max(0, cx-4):cx+5]
    measured = patch[(patch > 0) & (patch < 10000)]
    distance = float(np.median(measured))/1000 if measured.size else None
    return fraction, distance
