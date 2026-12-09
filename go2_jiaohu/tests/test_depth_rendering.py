"""Visualization must preserve raw distances, invalids and depth boundaries."""
import time
from types import SimpleNamespace

import numpy as np
import pytest

from go2_ui.depth_rendering import DepthRenderer, INVALID_RGB, depth_metrics


def test_noise_is_smoothed_without_mutating_input_or_filling_holes():
    depth = np.full((9, 9), 2000, np.uint16)
    depth[4, 4] = 2040
    depth[1, 1] = 0
    depth[7, 7] = 65535
    original = depth.copy()
    renderer = DepthRenderer()
    rgb = renderer.render(depth)
    np.testing.assert_array_equal(depth, original)
    np.testing.assert_array_equal(rgb[4, 4], renderer.lut[2000])
    assert tuple(rgb[1, 1]) == tuple(rgb[7, 7]) == INVALID_RGB
    renderer.denoise = False
    np.testing.assert_array_equal(renderer.render(depth)[4, 4], renderer.lut[2040])


def test_large_distance_changes_and_isolated_returns_are_preserved():
    depth = np.full((9, 9), 2000, np.uint16)
    depth[4, 4] = 3500
    depth[1, 1] = 0
    depth[1, 2] = 2040
    renderer = DepthRenderer()
    rgb = renderer.render(depth)
    np.testing.assert_array_equal(rgb[4, 4], renderer.lut[3500])
    np.testing.assert_array_equal(rgb[1, 2], renderer.lut[2040])


def test_range_changes_display_saturation_only():
    depth = np.array([[0, 4000, 6000, 8000, 9999, 10000, 65535]], np.uint16)
    original = depth.copy()
    renderer = DepthRenderer(4000)
    short = renderer.render(depth)
    np.testing.assert_array_equal(short[0, 1], short[0, 3])
    renderer.set_range(10000)
    long = renderer.render(depth)
    assert not np.array_equal(long[0, 1], long[0, 3])
    assert tuple(long[0, 0]) == tuple(long[0, -1]) == tuple(long[0, -2]) == INVALID_RGB
    np.testing.assert_array_equal(depth, original)


def test_metrics_count_invalids_and_do_not_invent_center_distance():
    depth = np.zeros((30, 30), np.uint16)
    depth[:3, :] = 2500
    fraction, center = depth_metrics(depth)
    assert fraction == pytest.approx(.1)
    assert center is None
    depth[11:20, 11:20] = 2780
    assert depth_metrics(depth)[1] == pytest.approx(2.78)


def test_widget_range_controls_keep_raw_depth_and_diagnostics(monkeypatch):
    from PyQt5.QtWidgets import QApplication
    from go2_ui.ui import right_panel
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(right_panel, "HAS_REALSENSE", False)
    widget = right_panel.DepthWidget()
    widget._running = True
    widget._paused = True
    raw = np.zeros((480, 640), np.uint16)
    raw[:48] = 2200
    sample = SimpleNamespace(depth_mm=raw, captured_monotonic=time.monotonic())
    widget.show_external_snapshot(sample)
    before = raw.copy()
    assert "有效 10%" in widget.depth_info.text()
    assert "有效深度偏少" in widget.depth_info.text()
    assert "无有效测距" in widget.depth_info.text()
    widget.depth_range.setCurrentIndex(2)
    widget.depth_denoise.setChecked(False)
    assert widget._depth_renderer.range_mm == 10000
    np.testing.assert_array_equal(widget.get_latest_depth_frame(), before)
    assert widget._buf_depth_raw is raw
    widget._depth_frame_time = time.monotonic()-3
    widget._display_latest_frame()
    assert "已中断" in widget.depth_label.text()
    widget.close()
