import threading
import time
import logging

import numpy as np
import cv2

from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QTextEdit, QSizePolicy, QPushButton, QComboBox, QCheckBox
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage, QPainter, QColor, QFont

from go2_ui.ui.widgets.neon_frame import NeonFrame
from go2_ui.ui.widgets.aspect_ratio import AspectRatioContainer
from go2_ui.depth_rendering import DepthRenderer, depth_metrics, INVALID_RGB

try:
    import pyrealsense2 as rs
    HAS_REALSENSE = True
except ImportError:
    HAS_REALSENSE = False
    rs = None


class DepthLegend(QWidget):
    def __init__(self, renderer, parent=None):
        super().__init__(parent)
        self.renderer = renderer
        self.setFixedHeight(24)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.setToolTip("蓝色较近，红色较远；色标最大值以上会显示为红色。暗色区域无有效测距。")

    def paintEvent(self, event):
        painter = QPainter(self)
        width = max(1, self.width()-90)
        scale = self.renderer.lut[np.linspace(1, self.renderer.range_mm-1, 256, dtype=np.uint16)]
        strip = QImage(scale.tobytes(), 256, 1, 256*3, QImage.Format_RGB888)
        painter.drawImage(0, 0, strip.scaled(width, 6))
        painter.setFont(QFont("Noto Sans CJK SC", 8))
        painter.setPen(QColor("#a2b9ca"))
        painter.drawText(0, 20, "0 m")
        painter.drawText(max(0, width-28), 20, f"{self.renderer.range_mm//1000} m+")
        painter.fillRect(width+10, 0, 10, 10, QColor(*INVALID_RGB))
        painter.drawText(width+24, 11, "无测距")


class DepthWidget(QWidget):
    """Intel RealSense D435i 深度 + 彩色双流组件。
    SDK 回调 → 线程安全的最新帧缓冲 → 主线程 QTimer 取帧显示。"""

    def __init__(self, width=640, height=480, fps=30, parent=None):
        super().__init__(parent)
        self._width = width
        self._height = height
        self._fps = fps
        self._pipeline = None
        self._running = False
        self._poll_thread: threading.Thread | None = None
        self._startup_error = ""
        self._startup_attempts = 0
        self._shutdown_requested = False
        self._paused = False
        self._depth_scale_m = 0.001
        self._depth_frame_time = 0.0
        self._align = None
        self._rgbd_sample = None

        self._buf_lock = threading.Lock()
        self._buf_depth_bytes: bytes | None = None
        self._buf_depth_w: int = 0
        self._buf_depth_h: int = 0
        self._buf_depth_raw: np.ndarray | None = None
        self._buf_color_bgr: np.ndarray | None = None
        self._color_frame_time = 0.0
        self._frame_count = 0
        self._color_frame_count = 0
        self._last_depth_number = None
        self._last_color_number = None
        self._consecutive_timeouts = 0

        self._depth_renderer = DepthRenderer()
        self._depth_quality = ""

        self._depth_label_size = None
        self._depth_scaled = None
        self._depth_source_id = 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("显示范围"))
        self.depth_range = QComboBox()
        for distance in (4, 6, 10):
            self.depth_range.addItem(f"0–{distance} 米", distance*1000)
        self.depth_range.setCurrentIndex(1)
        self.depth_range.setToolTip("仅调整伪彩色标范围，不改变原始测距和导航数据。")
        controls.addWidget(self.depth_range)
        controls.addStretch()
        self.depth_denoise = QCheckBox("显示降噪")
        self.depth_denoise.setChecked(True)
        self.depth_denoise.setToolTip("仅平滑有效深度区域的小幅噪声，不填补无测距区域，不修改原始数据。")
        controls.addWidget(self.depth_denoise)
        layout.addLayout(controls)

        self.depth_label = QLabel("深度视频流\n\n(Depth Camera Stream)")
        self.depth_label.setAlignment(Qt.AlignCenter)
        self.depth_label.setWordWrap(True)
        self.depth_label.setMinimumHeight(140)
        self.depth_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.depth_label.setStyleSheet(
            "border: 1px solid #24435B; border-radius: 8px; background: #060C18; color: #B7D3E5; font-size: 14px;"
        )
        self.depth_viewport = AspectRatioContainer(self.depth_label)
        layout.addWidget(self.depth_viewport, 1)
        self.depth_legend = DepthLegend(self._depth_renderer)
        layout.addWidget(self.depth_legend)
        self.depth_info = QLabel("正在连接 RealSense 深度相机…")
        self.depth_info.setAlignment(Qt.AlignCenter)
        self.depth_info.setFixedHeight(40)
        self.depth_info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.depth_info.setStyleSheet("color: #B7D3E5; font-size: 13px;")
        layout.addWidget(self.depth_info)
        self.depth_range.currentIndexChanged.connect(self._configure_depth_preview)
        self.depth_denoise.toggled.connect(self._configure_depth_preview)

        self._display_timer = QTimer(self)
        self._display_timer.setTimerType(Qt.PreciseTimer)
        self._display_timer.timeout.connect(self._display_latest_frame)

        if HAS_REALSENSE:
            self._start_realsense()
        else:
            self.depth_label.setText("[!] 未安装 RealSense SDK，无法读取深度相机")
            self.depth_info.setText("请检查 RealSense SDK 安装环境")

    def _start_realsense(self):
        if self._shutdown_requested or self._paused or (self._pipeline is not None and self._running):
            return
        self._startup_attempts += 1
        # 使用 SDK 回调模式：pipeline 的 start/stop 都在 Qt 主线程，帧由
        # librealsense 内部线程回调。这样可避开 Jetson 上跨线程 wait_for_frames
        # 持续超时、关闭时无法唤醒的问题。
        try:
            self._pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(
                rs.stream.depth, self._width, self._height, rs.format.z16, self._fps
            )
            # 640x480 supports both streams on the D435i USB 2 connection.
            # Its RGB sensor does not advertise 640x360 in this mode.
            config.enable_stream(rs.stream.color, self._width, self._height, rs.format.bgr8, self._fps)
            self._align = rs.align(rs.stream.color)
            self._running = True
            profile = self._pipeline.start(config, self._on_frameset)
            self._depth_scale_m = profile.get_device().first_depth_sensor().get_depth_scale()
            logging.getLogger(__name__).info(
                "RealSense 双流已启动: %sx%s @ %s FPS, depth_scale=%s m",
                self._width, self._height, self._fps, self._depth_scale_m,
            )
            self._startup_error = ""
            self.depth_label.setText("正在等待 RealSense 帧…")
            self._display_timer.start(max(1, 1000 // self._fps))
        except Exception as exc:
            self._startup_error = str(exc)
            logging.getLogger(__name__).warning("RealSense 启动失败: %s", exc)
            self._running = False
            if self._pipeline is not None:
                try:
                    self._pipeline.stop()
                except Exception:
                    pass
                self._pipeline = None
            self.depth_label.setText(f"[!] RealSense 启动失败\n\n{exc}")
            self.depth_info.setText("请检查深度相机 USB 连接和视频格式")
            # USB control transfers can time out briefly after the previous UI
            # releases the camera. Retry only during startup, without requiring
            # a second application or leaving a half-open pipeline behind.
            if self._startup_attempts < 3:
                QTimer.singleShot(1500, self._start_realsense)

    @property
    def provides_color_stream(self) -> bool:
        return bool(HAS_REALSENSE and self._running)

    def _on_frameset(self, frame):
        if not self._running:
            return
        try:
            frames = frame.as_frameset()
            if self._align is not None:
                frames = self._align.process(frames).as_frameset()
        except Exception:
            return

        depth_frame = frames.get_depth_frame()
        if depth_frame and depth_frame.get_frame_number() != self._last_depth_number:
            try:
                depth_data = np.asanyarray(depth_frame.get_data()).copy()
                # Consumers and the color lookup use millimetres, regardless
                # of the depth unit configured in the camera firmware.
                if not np.isclose(self._depth_scale_m, 0.001):
                    depth_data = np.clip(
                        np.rint(depth_data.astype(np.float32) * (self._depth_scale_m * 1000)),
                        0, 65535,
                    ).astype(np.uint16)
                rgb = self._depth_renderer.render(depth_data)
                h, w, _ = rgb.shape
                depth_bytes = rgb.tobytes()
                self._last_depth_number = depth_frame.get_frame_number()
            except Exception:
                depth_bytes = None
                depth_data = None
        else:
            depth_bytes = None
            depth_data = None

        color_frame = frames.get_color_frame()
        if color_frame and color_frame.get_frame_number() != self._last_color_number:
            try:
                color_bgr = np.asanyarray(color_frame.get_data()).copy()
                self._last_color_number = color_frame.get_frame_number()
            except Exception:
                color_bgr = None
        else:
            color_bgr = None

        rgbd_sample = None
        if depth_data is not None and color_bgr is not None:
            try:
                if (depth_data.shape == color_bgr.shape[:2] and self._align is not None
                        and abs(depth_frame.get_timestamp()-color_frame.get_timestamp()) <= 50.):
                    intrinsics = depth_frame.profile.as_video_stream_profile().get_intrinsics()
                    rgbd_sample = (color_bgr, depth_data, time.time(), time.monotonic(), intrinsics)
            except Exception:
                pass  # Preview remains available; motion requires calibrated RGB-D.

        with self._buf_lock:
            if rgbd_sample is not None:
                if self._rgbd_sample is None:
                    logging.getLogger(__name__).info('RealSense 彩色/深度已同步对齐，可用于目标测距')
                self._rgbd_sample = rgbd_sample
            if depth_bytes is not None:
                self._buf_depth_bytes = depth_bytes
                self._buf_depth_w = w
                self._buf_depth_h = h
                self._frame_count += 1
            if depth_data is not None:
                self._buf_depth_raw = depth_data
                self._depth_frame_time = time.monotonic()
                if self._frame_count == 1:
                    logging.getLogger(__name__).info("RealSense 已收到首帧深度图")
            if color_bgr is not None:
                self._buf_color_bgr = color_bgr
                self._color_frame_time = time.monotonic()
                self._color_frame_count += 1
                if self._color_frame_count == 1:
                    logging.getLogger(__name__).info("RealSense 已收到首帧彩色图")

    def _display_latest_frame(self):
        with self._buf_lock:
            depth_bytes = self._buf_depth_bytes
            w = self._buf_depth_w
            h = self._buf_depth_h
            buf_fc = self._frame_count
            depth = self._buf_depth_raw
            depth_time = self._depth_frame_time

        if depth_time and time.monotonic() - depth_time > 2.0:
            self.depth_label.clear()
            self.depth_label.setText("[!] RealSense 深度流已中断")
            self.depth_info.setText("暂无实时深度，请检查 USB 连接")
            self._depth_scaled = None
            self._depth_quality = ""
            return

        if depth_bytes is not None and w > 0 and h > 0:
            self.depth_viewport.set_aspect_ratio(w, h)
            cur_label_size = self.depth_label.size()
            cur_lk = (cur_label_size.width(), cur_label_size.height())
            if (self._depth_scaled is None or self._depth_label_size != cur_lk
                    or self._depth_source_id != buf_fc):
                self._depth_label_size = cur_lk
                self._depth_source_id = buf_fc
                qimg = QImage(depth_bytes, w, h, w * 3, QImage.Format_RGB888)
                pixmap = QPixmap.fromImage(qimg)
                self._depth_scaled = pixmap.scaled(
                    cur_label_size, Qt.KeepAspectRatio, Qt.FastTransformation)
                self.depth_label.setPixmap(self._depth_scaled)
                fraction, center = depth_metrics(depth)
                distance = f"{center:.2f} m" if center is not None else "无有效测距"
                self._depth_quality = f"有效 {fraction:.0%}"
                detail = "有效深度偏少 · 暗色区域无测距" if fraction < .35 else "暗色区域无测距 · 蓝近红远"
                self.depth_info.setText(
                    f"中心：{distance} · {self._depth_quality} · {w}×{h}\n{detail}"
                )
        elif self._startup_error:
            self.depth_label.setText(f"[!] RealSense 启动失败\n\n{self._startup_error}")

    def _configure_depth_preview(self, *_args):
        self._depth_renderer.set_range(self.depth_range.currentData())
        self._depth_renderer.denoise = self.depth_denoise.isChecked()
        self.depth_legend.update()
        with self._buf_lock:
            depth = self._buf_depth_raw
        if depth is not None:
            pixels = self._depth_renderer.render(depth).tobytes()
            with self._buf_lock:
                if self._buf_depth_raw is depth:
                    self._buf_depth_bytes = pixels
        self._depth_scaled = None
        self._display_latest_frame()

    def get_latest_color_frame(self) -> np.ndarray | None:
        _, bgr = self.get_latest_color_sample()
        return bgr.copy() if bgr is not None else None

    def get_latest_color_sample(self) -> tuple[int, np.ndarray | None]:
        """Preview sample: sequence plus shared array; callers must not mutate it."""
        with self._buf_lock:
            if not self._running or time.monotonic() - self._color_frame_time > 2.0:
                return self._color_frame_count, None
            return self._color_frame_count, self._buf_color_bgr

    def get_latest_depth_frame(self) -> np.ndarray | None:
        """返回 D435i 原始 z16 深度图副本（单位毫米），供语音视觉引导复用。"""
        with self._buf_lock:
            depth = self._buf_depth_raw
            if not self._running or time.monotonic() - self._depth_frame_time > 2.0:
                return None
        if depth is not None:
            return depth.copy()
        return None

    def get_rgbd_snapshot(self):
        """An aligned, synchronized color/depth pair with its own intrinsics."""
        from voice.visual_navigation import RgbdSnapshot
        with self._buf_lock:
            sample = self._rgbd_sample
            if not self._running or sample is None or time.monotonic()-sample[3] > 1.:
                return None
            color, depth, wall_time, monotonic_time, intrinsics = sample
            return RgbdSnapshot(color.copy(), depth.copy(), wall_time, monotonic_time,
                lambda u, v, z: rs.rs2_deproject_pixel_to_point(intrinsics, [u, v], z))

    def _clear_frames(self):
        with self._buf_lock:
            self._rgbd_sample = None
            self._buf_depth_bytes = self._buf_depth_raw = self._buf_color_bgr = None
            self._depth_frame_time = self._color_frame_time = 0.
            self._last_depth_number = self._last_color_number = None
        self._depth_scaled = None
        self._depth_quality = ""
        self.depth_label.clear()

    def pause_capture(self):
        """Release RGB before the exclusive wide-IR owner opens the same device."""
        self._paused = True
        self._display_timer.stop()
        self._running = False
        pipeline, self._pipeline = self._pipeline, None
        if pipeline is not None:
            pipeline.stop()
        self._clear_frames()
        self._startup_error = ''

    def resume_capture(self):
        if self._shutdown_requested:
            return
        self._paused = False
        self._startup_attempts = 0
        self._clear_frames()
        self.depth_info.setText('正在恢复彩色/深度画面…')
        self._start_realsense()

    def show_external_snapshot(self, sample):
        """Display the follow owner's native depth; never open a second pipeline."""
        if not self._paused or sample is None:
            return
        depth = sample.depth_mm
        h,w = depth.shape
        pixels = self._depth_renderer.render(depth).tobytes()
        with self._buf_lock:
            self._buf_depth_raw = depth
            self._buf_depth_bytes = pixels
            self._buf_depth_w,self._buf_depth_h = w,h
            self._depth_frame_time = sample.captured_monotonic
            self._frame_count += 1
        self._display_latest_frame()

    def shutdown(self):
        self._shutdown_requested = True
        self._display_timer.stop()
        self._running = False
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
        self._pipeline = None

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)


class AnalysisWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        scene_column = QVBoxLayout()
        scene_column.setSpacing(5)
        dialog_column = QVBoxLayout()
        dialog_column.setSpacing(5)
        layout.addLayout(scene_column, 1)
        layout.addLayout(dialog_column, 1)

        vlm_title = QLabel("当前画面内容")
        vlm_title.setStyleSheet(
            "color:#00E5FF; font-size:14px; font-weight:bold;"
            "qproperty-alignment: AlignCenter; background: transparent; border: none;"
        )
        self.analysis_box = QTextEdit()
        self.analysis_box.setReadOnly(True)
        self.analysis_box.setText("点击「视觉感知」开始分析...")
        self.analysis_box.setMinimumHeight(65)
        self.analysis_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        scene_column.addWidget(vlm_title)
        scene_column.addWidget(self.analysis_box)

        decision_title = QLabel("文字对话")
        decision_title.setStyleSheet(
            "color:#00E5FF; font-size:14px; font-weight:bold;"
            "qproperty-alignment: AlignCenter; background: transparent; border: none;"
        )
        self.result_box = QTextEdit()
        self.result_box.setReadOnly(True)
        self.result_box.setText("在交互日志输入框中提问，例如：左边的物体是什么？")
        self.result_box.setMinimumHeight(65)
        self.result_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        dialog_column.addWidget(decision_title)
        from PyQt5.QtWidgets import QComboBox
        self.motion_mode = QComboBox()
        self.motion_mode.addItem('自动：近距靠近 / 导航绕行', 'auto')
        self.motion_mode.addItem('仅导航：规划与避障', 'nav')
        self.motion_mode.addItem('仅近距：SDK 视觉靠近', 'sdk')
        self.motion_mode.setToolTip('自动模式：近距、前方人物且直线路径畅通时用 SDK；其他情况用导航。')
        dialog_column.addWidget(self.motion_mode)
        dialog_column.addWidget(self.result_box)

    def set_analysis(self, text: str):
        self.analysis_box.setPlainText(text)

    def set_decision(self, text: str):
        self.result_box.setPlainText(text)


class RightPanel(QWidget):
    analyze_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.depth_widget: DepthWidget = None
        self.analysis_widget: AnalysisWidget = None
        self.build_ui()

    def build_ui(self):
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(10)

        depth_frame = NeonFrame("深度信息显示")
        self.depth_frame = depth_frame
        depth_frame.title_label.setAlignment(Qt.AlignCenter)
        depth_frame.title_label.setStyleSheet(
            "background: transparent; border: none; font-size: 18px;"
        )
        self.depth_widget = DepthWidget()
        depth_frame.layout.addWidget(self.depth_widget)
        root_layout.addWidget(depth_frame, 7)

        analysis_frame = NeonFrame("画面识别与对话")
        self.analysis_frame = analysis_frame
        analysis_frame.title_label.setAlignment(Qt.AlignCenter)
        analysis_frame.title_label.setStyleSheet(
            "background: transparent; border: none; font-size: 18px;"
        )
        self.analysis_widget = AnalysisWidget()
        analysis_frame.layout.addWidget(self.analysis_widget)
        self.refresh_btn = QPushButton("重新识别当前画面")
        self.refresh_btn.clicked.connect(self.analyze_requested.emit)
        analysis_frame.layout.addWidget(self.refresh_btn)
        root_layout.addWidget(analysis_frame, 3)

    def set_depth_frame(self, pixmap: QPixmap):
        self.depth_widget.depth_label.setPixmap(pixmap)

    def set_analysis(self, text: str):
        self.analysis_widget.set_analysis(text)

    def set_decision(self, text: str):
        self.analysis_widget.set_decision(text)

    def shutdown(self):
        if self.depth_widget is not None:
            self.depth_widget.shutdown()
