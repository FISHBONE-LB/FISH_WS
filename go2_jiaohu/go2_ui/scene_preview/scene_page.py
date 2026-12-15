"""Scene workspace with injected data/actions, usable without ROS or cameras."""
from datetime import datetime
import os

from PyQt5.QtCore import Qt, QRectF, QPointF, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import (
    QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QSizePolicy, QStackedWidget, QTextEdit, QVBoxLayout, QWidget,
)
from go2_ui.maps.widget import SatelliteMapWidget


SCENES = {
    "campus": {
        "name": "园区巡检", "en": "CAMPUS INSPECTION", "number": "01",
        "subtitle": "多路视觉感知 · 园区安全巡查",
        "slots": (("人脸识别", "人脸检测 / 身份比对"), ("目标跟踪", "选择目标 / 锁定跟随")),
        "metrics": (("识别对象", "人脸识别未开启"), ("跟踪状态", "未开启")),
        "hint": "开启跟踪后选择目标，点击锁定开始跟随；再次点击解除锁定，或关闭跟踪。",
    },
    "power": {
        "name": "电厂巡检", "en": "POWER PLANT INSPECTION", "number": "02",
        "subtitle": "设备检测预留 · 机械臂作业协同",
        "slots": (("设备检测画面", "预留机械臂深度相机画面"),),
        "metrics": (("画面理解", "等待主动读取"), ("机械臂状态", "控制接口待接入")),
        "hint": "设备检测画面预留给机械臂深度相机；主相机画面读取沿用现有视觉模型，设备检测与机械臂控制待接入。",
    },
    "forest": {
        "name": "森林防火", "en": "FOREST FIRE MONITORING", "number": "03",
        "subtitle": "林区画面巡查 · 火情监测预留",
        "slots": (("着火点检测", "火点定位 / 烟火检测"),),
        "metrics": (("火点检测", "检测接口待接入"), ("机械臂状态", "控制接口待接入")),
        "hint": "当前支持通用画面读取；着火点检测、定位和机械臂控制待接入。",
    },
}

STYLE = """
QWidget#SceneWorkspace { background:#0a101b; color:#dce7f3; }
QWidget#SceneMonitor { background:#0a101b; }
QWidget#SceneRightColumn { background:transparent; }
QWidget#SceneWorkspace QLabel { background:transparent; border:none; color:#c6d3e3; font-size:13px; }
QWidget#SceneWorkspace QLabel[role="muted"] { color:#71869e; font-size:12px; }
QWidget#SceneWorkspace QLabel[role="title"] { color:#edf5ff; font-size:23px; font-weight:600; }
QWidget#SceneWorkspace QLabel[role="cardTitle"] { color:#e1ebf8; font-size:14px; font-weight:600; }
QWidget#SceneWorkspace QLabel[role="eyebrow"] { color:#47d6bc; font-size:10px; font-weight:600; }
QWidget#SceneWorkspace QLabel[role="badge"] { color:#8ba2ba; background:#182536; border-radius:4px; padding:3px 7px; font-size:11px; }
QWidget#SceneWorkspace QFrame[card="true"] { background:#101b2a; border:1px solid #213147; border-radius:10px; }
QWidget#SceneWorkspace QPushButton { background:#18283b; color:#c9d7e8; border:1px solid #2c4058; border-radius:6px; padding:7px 13px; min-height:22px; font-size:12px; }
QWidget#SceneWorkspace QPushButton:hover { background:#223b51; border-color:#4b7b8a; }
QWidget#SceneWorkspace QPushButton:checked { background:#163c3d; color:#76efcf; border-color:#348d7e; }
QWidget#SceneWorkspace QPushButton[primary="true"] { background:#46d6b3; color:#082620; border-color:#46d6b3; font-weight:600; }
QWidget#SceneWorkspace QPushButton[primary="true"]:hover { background:#79e6ca; }
QWidget#SceneWorkspace QPushButton:disabled { background:#142030; color:#52657c; border-color:#243247; }
QWidget#SceneWorkspace QPushButton[danger="true"] { background:#3b202b; color:#ff9eaa; border-color:#81404f; font-weight:600; }
QWidget#SceneWorkspace QPushButton[danger="true"]:hover { background:#63303d; }
QWidget#SceneWorkspace QTextEdit { background:#0c1522; color:#b6c9dc; border:1px solid #213147; border-radius:6px; padding:8px; font-size:12px; }
QWidget#SceneWorkspace QScrollArea { background:transparent; border:none; }
QWidget#SceneWorkspace QScrollBar:vertical { width:7px; background:#101b2a; }
QWidget#SceneWorkspace QScrollBar::handle:vertical { background:#30445c; min-height:24px; border-radius:3px; }
QWidget#SceneWorkspace[compact="true"] QLabel { font-size:12px; }
QWidget#SceneWorkspace[compact="true"] QLabel[role="title"] { font-size:18px; }
QWidget#SceneWorkspace[compact="true"] QLabel[role="cardTitle"] { font-size:12px; }
QWidget#SceneWorkspace[compact="true"] QLabel[role="badge"] { font-size:10px; padding:2px 5px; }
QWidget#SceneWorkspace[compact="true"] QPushButton { padding:3px 8px; min-height:20px; }
QWidget#SceneWorkspace[compact="true"] QTextEdit { padding:5px; font-size:11px; }
"""


def label(text, role=None):
    widget = QLabel(text)
    if role:
        widget.setProperty("role", role)
    return widget


def button(text, callback=None, **properties):
    widget = QPushButton(text)
    widget.setCursor(Qt.PointingHandCursor)
    for key, value in properties.items():
        widget.setProperty(key, value)
    if callback:
        widget.clicked.connect(callback)
    return widget


class Card(QFrame):
    def __init__(self, title, badge="", parent=None):
        super().__init__(parent)
        self.setProperty("card", True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(14, 12, 14, 12)
        self.box.setSpacing(10)
        self.heading = QHBoxLayout()
        self.title = label(title, "cardTitle")
        self.heading.addWidget(self.title)
        self.heading.addStretch()
        self.badge = label(badge, "badge")
        self.heading.addWidget(self.badge)
        self.box.addLayout(self.heading)


class ImageView(QWidget):
    """Paint aspect-preserving frames; clear immediately when data expires."""
    image_clicked = pyqtSignal(float, float)

    def __init__(self, title="等待相机画面", subtitle="连接后显示实时画面", parent=None):
        super().__init__(parent)
        self.image = None
        self.title, self.subtitle = title, subtitle
        self.setMinimumSize(120, 86)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        # Every paint covers the viewport; avoid clearing the parent/background
        # between video frames, particularly under the X11 compositor.
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)

    def set_frame(self, image):
        self.image = image if image is not None and not image.isNull() else None
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.image is not None:
            scale = min(self.width()/self.image.width(), self.height()/self.image.height())
            width, height = self.image.width()*scale, self.image.height()*scale
            x, y = (self.width()-width)/2, (self.height()-height)/2
            u, v = (event.x()-x)/width, (event.y()-y)/height
            if 0 <= u <= 1 and 0 <= v <= 1:
                self.image_clicked.emit(u, v)
        super().mousePressEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#0a1420"))
        if self.image is not None:
            source = QRectF(self.image.rect())
            scale = min(self.width()/source.width(), self.height()/source.height())
            width, height = source.width()*scale, source.height()*scale
            target = QRectF((self.width()-width)/2, (self.height()-height)/2, width, height)
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            # Explicit logical destination coordinates also handle frames whose
            # devicePixelRatio is 2: scaled pixmaps would otherwise look smaller.
            if isinstance(self.image, QImage):
                painter.drawImage(target, self.image, source)
            else:
                painter.drawPixmap(target, self.image, source)
            return
        painter.setPen(QPen(QColor("#142637"), 1))
        for x in range(0, self.width(), 32):
            painter.drawLine(x, 0, x, self.height())
        for y in range(0, self.height(), 32):
            painter.drawLine(0, y, self.width(), y)
        if self.height() < 110:
            painter.setFont(QFont("Noto Sans CJK SC", 9))
            painter.setPen(QColor("#8fa7bd"))
            text = painter.fontMetrics().elidedText(self.title, Qt.ElideRight, max(0, self.width()-12))
            painter.drawText(self.rect().adjusted(6, 0, -6, 0), Qt.AlignCenter, text)
            return
        cx, cy = self.width()/2, self.height()/2 - 22
        painter.setPen(QPen(QColor("#345364"), 1.5))
        painter.drawRoundedRect(QRectF(cx-20, cy-14, 40, 28), 5, 5)
        painter.drawEllipse(QPointF(cx, cy), 7, 7)
        painter.setFont(QFont("Noto Sans CJK SC", 11))
        painter.setPen(QColor("#8fa7bd"))
        text = painter.fontMetrics().elidedText(self.title, Qt.ElideRight, max(0, self.width()-12))
        painter.drawText(QRectF(6, cy+24, self.width()-12, 25), Qt.AlignCenter, text)
        painter.setFont(QFont("Noto Sans CJK SC", 9))
        painter.setPen(QColor("#526e86"))
        text = painter.fontMetrics().elidedText(self.subtitle, Qt.ElideRight, max(0, self.width()-12))
        painter.drawText(QRectF(6, cy+51, self.width()-12, 24), Qt.AlignCenter, text)


class SatellitePlaceholder(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(100)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#0c1923"))
        # Abstract contours indicate an empty geographic viewport, not a live map.
        for i in range(8):
            path = QPainterPath(QPointF(-40, 20+i*26))
            path.cubicTo(self.width()*.3, -65+i*29, self.width()*.55,
                         self.height()+i*14, self.width()+40, 30+i*25)
            painter.setPen(QPen(QColor("#1a3540"), 1))
            painter.drawPath(path)
        center = QPointF(self.width()/2, self.height()/2-25)
        painter.setPen(QPen(QColor("#427b7a"), 1))
        painter.drawEllipse(center, 18, 18)
        painter.drawLine(QPointF(center.x()-26, center.y()), QPointF(center.x()+26, center.y()))
        painter.drawLine(QPointF(center.x(), center.y()-26), QPointF(center.x(), center.y()+26))
        painter.setFont(QFont("Noto Sans CJK SC", 11))
        painter.setPen(QColor("#aec6ce"))
        painter.drawText(QRectF(0, center.y()+35, self.width(), 25), Qt.AlignCenter, "卫星地图待接入")
        painter.setFont(QFont("Noto Sans CJK SC", 9))
        painter.setPen(QColor("#65848d"))
        painter.drawText(QRectF(0, center.y()+64, self.width(), 20), Qt.AlignCenter, "地理底图 · 机器人位置 · 巡检轨迹")


class ScenePage(QWidget):
    scene_requested = pyqtSignal(str)
    navigation_requested = pyqtSignal(bool)
    action_requested = pyqtSignal(str)

    def __init__(self, snapshot=None, preview=False, parent=None):
        super().__init__(parent)
        self.setObjectName("SceneWorkspace")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(STYLE)
        self.snapshot = snapshot or (lambda: {})
        self.preview = preview
        self.scene = "campus"
        self._face_control = False
        self._tracking_control = False
        self._balanced_layout = None
        self._last_snapshot = {}
        self._compact = None
        self._build()
        self.set_scene("campus")
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()

    def enable_balanced_layout(self):
        if self._balanced_layout is None:
            from .balanced_layout import BalancedInspectionLayout
            self._balanced_layout = BalancedInspectionLayout(self)
            self.feature_views[0].title = self.feature_views[0].title.replace("下方", "左侧")
            self.feature_views[1].title = self.feature_views[1].title.replace("下方", "右侧")

    def enable_tracking_control(self):
        """The formal inspection page owns these controls; guide stays intact."""
        if self._tracking_control:
            return
        self._tracking_control = True
        for widget in (self.follow_button, self.follow_start, self.follow_stop, self.exit_button):
            widget.hide()
        self.left_column.removeItem(self.legacy_actions)
        # Removing the old action row makes the video area taller; give the
        # native 4:3 main view a little more width to retain its useful area.
        self.camera_deck.setStretch(0, 11)
        self.camera_deck.setStretch(1, 8)
        self.streams.setRowStretch(0, 5)
        self.streams.setRowStretch(1, 9)
        self.tracking_status = label("未开启", "muted")
        self.tracking_status.setMinimumWidth(0)
        self.tracking_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.feature_cards[1].box.addWidget(self.tracking_status)
        controls = QHBoxLayout()
        controls.setSpacing(5)
        self.tracking_button = button("开启跟踪", lambda: self.action_requested.emit("tracking_toggle"))
        self.tracking_button.setCheckable(True)
        self.lock_button = button("锁定", lambda: self.action_requested.emit("tracking_lock"))
        self.lock_button.setCheckable(True)
        self.tracking_button.setEnabled(not self.preview)
        self.lock_button.setEnabled(False)
        for widget in (self.tracking_button, self.lock_button):
            controls.addWidget(widget)
        self.feature_cards[1].box.addLayout(controls)
        self.tracking_button.setToolTip("打开彩色人物检测预览；再次点击停车并关闭跟踪")
        self.lock_button.setToolTip("锁定候选人物后才开始跟随；再次点击解除锁定并停车")
        self._refresh_tracking({})
        self._sync_card_minima()
        QTimer.singleShot(0, self._sync_card_minima)

    def _refresh_tracking(self, data):
        if not self._tracking_control or self.scene != "campus":
            return
        target = data.get("tracking", {})
        enabled, locked = target.get("enabled", False), target.get("locked", False)
        closing, stopping = target.get("closing", False), target.get("stopping", False)
        self.tracking_button.setChecked(enabled)
        self.tracking_button.setText("关闭跟踪" if enabled else "开启跟踪")
        self.tracking_button.setEnabled(not self.preview and not closing)
        self.lock_button.setChecked(locked)
        self.lock_button.setText("停止中" if stopping else ("解除锁定" if locked else "锁定"))
        self.lock_button.setEnabled(not self.preview and enabled and not closing and not stopping
                                    and (locked or target.get("ready", False)))
        text = "关闭中" if closing else ("停止中" if stopping else ("已锁定" if locked else
               ("待锁定" if target.get("ready") else ("检测中" if enabled else "未开启"))))
        self.feature_cards[1].badge.setText(text)
        self.tracking_status.setText(text)
        self.tracking_status.setToolTip(target.get("status", "点击开启跟踪，再锁定目标；陌生人和熟人均可跟随"))
        self.metric_values[2].setText(text)
        crop = target.get("crop")
        image = None
        if crop is not None:
            height, width = crop.shape[:2]
            image = QImage(crop.data, width, height, crop.strides[0], QImage.Format_BGR888).copy()
        self.feature_views[1].set_frame(image)
        self.feature_views[1].title = ("等待目标重新确认" if locked else
                                       ("等待人物检测" if enabled else
                                        ("点击右侧开启跟踪" if self._balanced_layout else "点击下方开启跟踪")))
        self.feature_views[1].subtitle = "多人时点击主画面选人，再点击锁定"

    def enable_face_control(self):
        """Only the formal inspection page opts in; the guide stays unchanged."""
        if self._face_control:
            return
        self._face_control = True
        self.face_result = label("未开启", "muted")
        self.face_result.setMinimumWidth(0)
        self.face_result.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.feature_cards[0].box.addWidget(self.face_result)
        self.face_button = button("开启人脸识别", lambda: self.action_requested.emit("face_toggle"))
        self.face_button.setCheckable(True)
        self.face_button.setEnabled(not self.preview)
        self.face_button.setToolTip("再次点击关闭，恢复原始彩色画面" if not self.preview else "布局预览不启动人脸模型")
        self.feature_cards[0].box.addWidget(self.face_button)
        self.face_button.setVisible(self.scene == "campus")
        self.face_result.setVisible(self.scene == "campus")
        if self.scene == "campus":
            self.set_face_state("off", "人脸识别未开启")
        self._sync_card_minima()
        QTimer.singleShot(0, self._sync_card_minima)

    def set_face_state(self, state, message):
        if not self._face_control or self.scene != "campus":
            return
        active = state in ("loading", "running")
        self.face_button.setChecked(active)
        self.face_button.setText("关闭人脸识别" if active else "开启人脸识别")
        self.feature_cards[0].badge.setText({"off": "未开启", "loading": "加载中",
                                             "running": "识别中", "error": "识别异常"}.get(state, "未开启"))
        self.feature_cards[0].setToolTip(message)
        self.feature_views[0].set_frame(None)
        self.feature_views[0].title = {"off": "点击左侧开启识别" if self._balanced_layout else "点击下方开启识别", "loading": "正在加载人脸识别…",
                                      "running": "等待检测到人脸", "error": "人脸识别未启动"}.get(state, "等待人脸画面")
        self.feature_views[0].subtitle = "本地人脸库比对 / 陌生人截图"
        self.face_result.setText({"off": "未开启", "loading": "正在加载…", "running": "等待人脸",
                                  "error": "启动失败，查看反馈"}.get(state, "等待人脸"))
        self.face_result.setToolTip(message)
        self.metric_values[1].setText(self.face_result.text())

    def _refresh_face(self, data, color):
        if not self._face_control or self.scene != "campus":
            return color
        face = data.get("face", {})
        active = face.get("enabled", False)
        display = face.get("display") if active and color is not None and not data.get("follow") else None
        if display is not None:
            self.feature_views[0].set_frame(display.photo)
            self.feature_cards[0].badge.setText(display.badge)
            self.face_result.setText(self.face_result.fontMetrics().elidedText(
                display.label, Qt.ElideRight, max(60, self.face_result.width())))
            self.face_result.setToolTip(display.summary)
            self.metric_values[1].setText(self.metric_values[1].fontMetrics().elidedText(
                display.summary, Qt.ElideRight, max(60, self.metric_values[1].width())))
            self.metric_values[1].setToolTip(display.summary)
            self.feature_views[0].title = display.label
            return display.frame
        self.feature_views[0].set_frame(None)
        if active and face.get("state") == "running":
            text = "等待检测到人脸" if color is not None else "等待彩色画面"
            self.feature_cards[0].badge.setText("识别中")
            self.feature_views[0].title = text
            self.face_result.setText(text)
            self.metric_values[1].setText(text)
        return color

    def _build(self):
        root = self.root_layout = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 12)
        root.setSpacing(14)
        top = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        self.eyebrow = label("FIELD OPERATIONS / 2.5D", "eyebrow")
        title_box.addWidget(self.eyebrow)
        self.page_title = label("场景巡检工作台", "title")
        title_box.addWidget(self.page_title)
        top.addLayout(title_box)
        top.addStretch()
        self.clock = label(datetime.now().strftime("%Y.%m.%d   %H:%M:%S"), "muted")
        self.clock.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Preferred)
        top.addWidget(self.clock)
        top.addSpacing(12)
        mode_badge = label("布局预览 · 无设备连接" if self.preview else "实机模式", "badge")
        mode_badge.setMaximumHeight(28)
        top.addWidget(mode_badge)
        root.addLayout(top)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self.scene_buttons = {}
        self.scene_group = QButtonGroup(self)
        for key, config in SCENES.items():
            btn = button(f'{config["number"]}  {config["name"]}')
            btn.setCheckable(True)
            btn.clicked.connect(lambda checked=False, key=key: self.scene_requested.emit(key))
            self.scene_group.addButton(btn)
            self.scene_buttons[key] = btn
            toolbar.addWidget(btn)
        toolbar.addStretch()
        self.navigation_button = button("建图与导航  ↗")
        self.navigation_button.setCheckable(True)
        self.navigation_button.setToolTip("展开完整导航面板；收起仅隐藏显示，导航任务继续运行")
        self.navigation_button.clicked.connect(self.navigation_requested.emit)
        toolbar.addWidget(self.navigation_button)
        self.emergency_button = button("■  急停", lambda: self.action_requested.emit("emergency"), danger=True)
        self.emergency_button.setToolTip("停止当前运动并向导航发送急停请求")
        toolbar.addWidget(self.emergency_button)
        root.addLayout(toolbar)

        self.subtitle = label("", "muted")
        root.addWidget(self.subtitle)
        self.workspace = QStackedWidget()
        root.addWidget(self.workspace, 1)
        monitor = QWidget()
        monitor.setObjectName("SceneMonitor")
        monitor.setAttribute(Qt.WA_StyledBackground, True)
        monitor.setMinimumWidth(850)
        columns = self.columns = QHBoxLayout(monitor)
        columns.setContentsMargins(0, 0, 0, 0)
        columns.setSpacing(14)
        left = self.left_column = QVBoxLayout()
        self.right_container = QWidget()
        self.right_container.setObjectName("SceneRightColumn")
        self.right_container.setMinimumWidth(250)
        self.right_container.setMaximumWidth(340)
        right = self.right_column = QVBoxLayout(self.right_container)
        right.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(12)
        right.setSpacing(12)
        columns.addLayout(left, 7)
        columns.addWidget(self.right_container, 2)
        # A tall primary view beside a 2x2 auxiliary grid makes substantially
        # more room for the native 4:3 RGB stream than a wide, shallow top row.
        self.camera_deck = QHBoxLayout()
        self.camera_deck.setSpacing(10)
        self.color_card = Card("深度相机 · 彩色画面", "等待设备")
        self.color_view = ImageView("等待 D435i 彩色画面", "复用现有相机流，连接后自动显示")
        self.color_card.box.addWidget(self.color_view, 1)
        camera_footer = QHBoxLayout()
        self.color_info = label("D435i RGB  /  -- × --", "muted")
        camera_footer.addWidget(self.color_info)
        camera_footer.addStretch()
        self.read_button = button("读取当前画面", lambda: self.action_requested.emit("read"), primary=True)
        camera_footer.addWidget(self.read_button)
        self.color_card.box.addLayout(camera_footer)
        self.camera_deck.addWidget(self.color_card, 5)

        streams = self.streams = QGridLayout()
        streams.setSpacing(10)
        streams.setColumnStretch(0, 1)
        streams.setColumnStretch(1, 1)
        streams.setRowStretch(0, 2)
        streams.setRowStretch(1, 3)
        self.depth_card = Card("深度画面", "RGB-D")
        self.depth_view = ImageView("等待深度画面", "0–4 m · 蓝近红远")
        self.depth_card.box.addWidget(self.depth_view, 1)
        streams.addWidget(self.depth_card, 0, 0)
        self.feature_cards, self.feature_views = [], []
        for _ in range(2):
            card = Card("", "待接入")
            view = ImageView("功能待接入", "")
            card.box.addWidget(view, 1)
            index = len(self.feature_cards)
            streams.addWidget(card, 0 if index == 0 else 1, 1 if index == 0 else 0)
            self.feature_cards.append(card)
            self.feature_views.append(view)
        self.arm_card = Card("机械臂", "待接入")
        self.arm_view = ImageView("机械臂待接入", "作业画面 / 控制反馈")
        self.arm_card.box.addWidget(self.arm_view, 1)
        self.arm_button = button("机械臂控制 · 待接入")
        self.arm_button.setEnabled(False)
        self.arm_button.setToolTip("预留机械臂控制入口，尚未连接机械臂设备")
        self.arm_card.box.addWidget(self.arm_button)
        streams.addWidget(self.arm_card, 1, 1)
        self.camera_deck.addLayout(streams, 4)
        left.addLayout(self.camera_deck, 1)

        actions = self.legacy_actions = QHBoxLayout()
        self.follow_button = button("人体跟随预览", lambda: self.action_requested.emit("follow_preview"))
        self.follow_start = button("开始跟随", lambda: self.action_requested.emit("follow_start"))
        self.follow_stop = button("停止跟随", lambda: self.action_requested.emit("follow_stop"))
        self.exit_button = button("停止当前功能", lambda: self.action_requested.emit("stop"))
        for btn in (self.follow_button, self.follow_start, self.follow_stop, self.exit_button):
            actions.addWidget(btn)
        self.follow_start.setEnabled(False)
        self.follow_stop.setEnabled(False)
        left.addLayout(actions)
        self.scene_hint = label("", "muted")
        self.scene_hint.setWordWrap(True)
        left.addWidget(self.scene_hint)

        self.map_card = Card("卫星地图", "高德")
        online = not self.preview and os.environ.get("GO2_DEPLOY_MODE", "0").lower() in ("1", "true", "yes", "on")
        if os.environ.get("GO2_MAP_ONLINE", "").lower() in ("0", "false", "no", "off"):
            online = False
        self.satellite_view = SatelliteMapWidget(online=online)
        self.map_card.box.addWidget(self.satellite_view, 1)
        self.map_hint = label("网络大致位置 · 不用于建图导航", "muted")
        self.map_hint.setMinimumWidth(0)
        self.map_hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.map_hint.setToolTip(self.map_hint.text())
        self.map_card.box.addWidget(self.map_hint)
        self.satellite_view.status_changed.connect(self._map_status)
        right.addWidget(self.map_card, 3)

        self.data_card = Card("实时检测数据", "实时反馈")
        grid = self.metrics_grid = QGridLayout()
        grid.setSpacing(8)
        self.metric_keys, self.metric_values = [], []
        for i, name in enumerate(("当前状态", "识别对象", "跟踪状态", "导航状态")):
            key, value = label(name, "muted"), label("--")
            value.setWordWrap(True)
            value.setMinimumWidth(0)
            value.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            grid.addWidget(key, i, 0)
            grid.addWidget(value, i, 1)
            self.metric_keys.append(key)
            self.metric_values.append(value)
        grid.setColumnStretch(1, 1)
        self.data_card.box.addLayout(grid)
        self.data_card.box.addWidget(label("识别结果", "eyebrow"))
        self.analysis = QTextEdit()
        self.analysis.setReadOnly(True)
        self.analysis.setMinimumHeight(65)
        self.analysis.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.data_card.box.addWidget(self.analysis, 2)
        self.data_card.box.addWidget(label("事件 / 错误 / 反馈", "eyebrow"))
        self.events = QTextEdit()
        self.events.setReadOnly(True)
        self.events.setMinimumHeight(60)
        self.events.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.events.document().setMaximumBlockCount(120)
        self.data_card.box.addWidget(self.events, 2)
        right.addWidget(self.data_card, 7)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(monitor)
        self.monitor_scroll = scroll
        self.workspace.addWidget(scroll)

        self.navigation_host = QWidget()
        self.navigation_layout = QVBoxLayout(self.navigation_host)
        self.navigation_layout.setContentsMargins(0, 0, 0, 0)
        self.workspace.addWidget(self.navigation_host)
        self.footer = label("RGB-D 视觉接入  /  卫星地图与场景算法按需扩展", "muted")
        root.addWidget(self.footer)

    def _map_status(self, state, message):
        self.map_card.badge.setText({"ready": "在线", "loading": "加载中", "locating": "定位中",
                                     "error": "未连接", "preview": "预览"}.get(state, "高德"))
        self.map_hint.setText(message)
        self.map_hint.setToolTip(message)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_density()
        if self._balanced_layout is not None:
            self._balanced_layout.update_geometry()

    def _apply_density(self):
        # Use the space remaining after the dashboard title/bottom bars, rather
        # than physical screen pixels (desktop scaling can reduce it greatly).
        compact = self.height() < 740
        if compact == self._compact:
            return
        self._compact = compact
        self.setProperty("compact", compact)
        self.setStyleSheet(STYLE)
        margins = (12, 8, 12, 8) if compact else (20, 14, 20, 12)
        self.root_layout.setContentsMargins(*margins)
        gap = 6 if compact else 10
        for layout in (self.root_layout, self.left_column, self.right_column,
                       self.columns, self.camera_deck, self.streams):
            layout.setSpacing(gap)
        for widget in (self.eyebrow, self.subtitle, self.footer, self.scene_hint, self.map_hint):
            widget.setVisible(not compact)
        self.scene_hint.setToolTip(SCENES[self.scene]["hint"])
        cards = (self.color_card, self.depth_card, *self.feature_cards, self.arm_card,
                 self.map_card, self.data_card)
        for card in cards:
            margin = 8 if compact else 12
            card.box.setContentsMargins(margin, margin, margin, margin)
            card.box.setSpacing(4 if compact else 8)
        for view in (self.depth_view, *self.feature_views, self.arm_view):
            view.setMinimumHeight(44 if compact else 86)
        self.color_view.setMinimumHeight(100 if compact else 160)
        self.satellite_view.setMinimumHeight(48 if compact else 100)
        self.analysis.setMinimumHeight(40 if compact else 65)
        self.events.setMinimumHeight(40 if compact else 60)
        self.metrics_grid.setVerticalSpacing(2 if compact else 8)
        self._sync_card_minima()
        QTimer.singleShot(0, self._sync_card_minima)

    def _sync_card_minima(self):
        # Include the stylesheet's frame margins after polishing. Layouts with
        # wrapped labels can otherwise underestimate a card's minimum height.
        for card in (self.color_card, self.depth_card, *self.feature_cards,
                     self.arm_card, self.map_card, self.data_card):
            card.box.invalidate()
            height = card.box.totalMinimumSize().height()
            if card.minimumHeight() != height:
                card.setMinimumHeight(height)

    def set_scene(self, scene):
        self.scene = scene
        config = SCENES[scene]
        self.scene_buttons[scene].setChecked(True)
        self.subtitle.setText(config["en"] + "   /   " + config["subtitle"])
        self.scene_hint.setText(config["hint"])
        self.scene_hint.setToolTip(config["hint"])
        for index, (card, view) in enumerate(zip(self.feature_cards, self.feature_views)):
            card.setVisible(index < len(config["slots"]))
            if index >= len(config["slots"]):
                continue
            title, hint = config["slots"][index]
            card.title.setText(title)
            card.badge.setText("待接入")
            view.title = "等待机械臂深度相机画面" if scene == "power" else "功能待接入"
            view.subtitle = hint
            view.update()
        # A single feature leaves the entire bottom row for the common arm.
        full_arm_row = len(config["slots"]) == 1
        self.streams.removeWidget(self.arm_card)
        self.streams.addWidget(self.arm_card, 1, 0 if full_arm_row else 1,
                               1, 2 if full_arm_row else 1)
        for index, (key, value) in enumerate(config["metrics"], 1):
            self.metric_keys[index].setText(key)
            self.metric_values[index].setText(value)
        for btn in (self.follow_button, self.follow_start, self.follow_stop):
            btn.setVisible(scene == "campus" and not self._tracking_control)
        if self._tracking_control:
            self._refresh_tracking({})
        if self._face_control:
            self.face_button.setVisible(scene == "campus")
            self.face_result.setVisible(scene == "campus")
            self.feature_views[0].set_frame(None)
            if scene == "campus":
                self.set_face_state("off", "人脸识别未开启")
        self.analysis.setPlainText("等待读取当前画面。" if not self.preview else "预览模式：暂无设备数据，画面与检测结果均未模拟。")
        self.add_event(f'已切换到{config["name"]}。')
        if self._balanced_layout is not None:
            self._balanced_layout.update_scene()
        self._sync_card_minima()
        QTimer.singleShot(0, self._sync_card_minima)

    def show_navigation(self, visible):
        self.navigation_button.setChecked(visible)
        self.workspace.setCurrentIndex(1 if visible else 0)
        if self._balanced_layout is not None:
            self._balanced_layout.navigation_changed(visible)
            self.page_title.setText("自主导航" if visible else "场景巡检工作台")
            config = SCENES[self.scene]
            self.subtitle.setText("AUTONOMOUS NAVIGATION   /   实时建图" if visible
                                  else config["en"] + "   /   " + config["subtitle"])
            nav_hint = "自主导航 · 收起后导航任务继续运行 · 急停始终可用"
        else:
            self.navigation_button.setText("收起建图与导航  ↙" if visible else "建图与导航  ↗")
            nav_hint = "完整导航面板 · 收起后导航任务继续运行 · 急停始终可用"
        self.footer.setText(nav_hint if visible
                            else "RGB-D 视觉接入  /  卫星地图与场景算法按需扩展")

    def add_event(self, text):
        self.events.append(f'[{datetime.now():%H:%M:%S}] {self.scene_name} · {text}'.replace("&", "&amp;").replace("<", "&lt;").replace("\n", "<br>"))

    @property
    def scene_name(self):
        return SCENES[self.scene]["name"]

    def refresh(self):
        if not self.isVisible():
            return
        self.clock.setText(datetime.now().strftime("%Y.%m.%d   %H:%M:%S"))
        data = self.snapshot()
        self._last_snapshot = data
        follow = data.get("follow", False)
        follow_color = data.get("tracking", {}).get("color_view", False)
        self.color_card.title.setText("目标跟踪 · 彩色画面" if follow and follow_color else
                                     ("人体跟随 · 广角红外画面" if follow else "深度相机 · 彩色画面"))
        color, depth = data.get("color"), data.get("depth")
        color = self._refresh_face(data, color)
        self.color_view.set_frame(color)
        self.depth_view.set_frame(depth)
        self.depth_card.badge.setText(data.get("depth_quality") or "RGB-D")
        self.depth_card.setToolTip(data.get("depth_detail", "暗色区域无有效测距；蓝近红远。"))
        self.color_card.badge.setText("实时画面" if color is not None else "等待设备")
        if color is not None:
            self.color_info.setText(f'{"D435i IR" if follow and not follow_color else "D435i RGB"}  /  {color.width()} × {color.height()}')
        else:
            self.color_info.setText("D435i  /  暂无实时画面")
        self.metric_values[0].setText(data.get("status", "布局预览 · 未连接设备" if self.preview else "待机"))
        self.metric_values[3].setText(data.get("navigation", "未启动"))
        self.follow_start.setEnabled(data.get("follow_ready", False) and not data.get("follow_moving", False))
        self.follow_stop.setEnabled(data.get("follow_moving", False))
        self.read_button.setEnabled(not data.get("busy", False) and not follow)
        if follow and self.scene == "campus":
            self.metric_values[2].setText(data.get("follow_metrics", "人体跟随预览 · 非身份识别"))
        elif self.scene == "campus":
            self.metric_values[2].setText(SCENES["campus"]["metrics"][1][1])
        if self.scene == "power":
            self.metric_values[1].setText("正在读取画面…" if data.get("busy") else "按需读取 · 通用视觉模型")
        self._refresh_tracking(data)
