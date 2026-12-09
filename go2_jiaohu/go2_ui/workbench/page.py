"""Single guide-assistance workbench, keeping the common scene UI intact."""
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QHBoxLayout, QSizePolicy, QTextEdit, QWidget
from pathlib import Path

from go2_ui.scene_preview.scene_page import ScenePage, STYLE, button, label


GUIDE_TITLE = "邦邦智能导盲助手"


def remove_school_brand(top_bar):
    # TopBar's responsive resize handler can show these again on wide screens.
    # Clear and collapse them as well, only in this workbench instance.
    for widget in (top_bar.school_label, top_bar._school_separator):
        widget.clear()
        widget.setFixedSize(0, 0)
        widget.hide()


class WorkbenchPage(ScenePage):
    def _build(self):
        super()._build()
        self.page_title.setText("工作台")
        self.eyebrow.setText("GUIDE ASSISTANT / WORKBENCH")
        toolbar = self.navigation_button.parentWidget().layout().itemAt(1).layout()
        for btn in self.scene_buttons.values():
            toolbar.removeWidget(btn)
            self.scene_group.removeButton(btn)
            btn.hide()
        self.scene_buttons.clear()
        toolbar.insertWidget(0, label("导盲辅助", "badge"))

        for card in (self.depth_card, *self.feature_cards, self.arm_card):
            self.streams.removeWidget(card)
            card.hide()
        self.face_card = self.feature_cards[0]
        self.face_view = self.feature_views[0]
        self.depth_card.show()
        self.depth_view.subtitle = "实时测距 · 蓝近红远"
        self.face_card.show()
        # Static recording asset requested for the video; no camera processing
        # or identity-matching service is started by this image.
        photo = Path(__file__).parents[1]/"resources/images/face_recognition_recording_v2.png"
        self._face_recording_image = QImage(str(photo))
        self.face_view.set_frame(self._face_recording_image)
        self.right_container.setMinimumWidth(300)
        self.right_container.setMaximumWidth(400)
        self.columns.setStretch(0, 5)
        self.columns.setStretch(1, 2)
        self.camera_deck.removeItem(self.streams)
        self.streams.setParent(None)
        self.middle_panel = QWidget()
        self.middle_panel.setMaximumWidth(500)
        self.middle_panel.setLayout(self.streams)
        self.streams.setContentsMargins(0, 0, 0, 0)
        self.camera_deck.addWidget(self.middle_panel, 4)
        self.streams.addWidget(self.depth_card, 0, 0)
        self.streams.addWidget(self.face_card, 1, 0)
        self.streams.setColumnStretch(0, 1)
        self.streams.setColumnStretch(1, 0)
        # Native depth is 4:3; the recording photo is 16:9. Their content
        # heights at the same width are in a 4:3 ratio.
        self.streams.setRowStretch(0, 4)
        self.streams.setRowStretch(1, 3)
        for btn in (self.follow_button, self.follow_start, self.follow_stop):
            btn.hide()

        self.satellite_view.hide()
        self.map_card.box.removeWidget(self.satellite_view)
        self.map_card.box.removeWidget(self.map_hint)
        self.map_hint.hide()
        self.map_card.title.setText("语音输入")
        self.map_card.badge.setText("未开启")
        self.voice_status = label("点击开始语音后开启麦克风", "muted")
        self.voice_status.setMinimumWidth(0)
        self.voice_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.map_card.box.addWidget(self.voice_status)
        self.voice_output = QTextEdit()
        self.voice_output.setReadOnly(True)
        self.voice_output.setPlaceholderText("识别文本与回复将在这里显示")
        self.voice_output.setMinimumHeight(44)
        self.voice_output.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.map_card.box.addWidget(self.voice_output, 1)
        controls = QHBoxLayout()
        controls.setSpacing(6)
        self.voice_start = button("开始语音", lambda: self.action_requested.emit("voice_start"), primary=True)
        self.voice_stop = button("停止语音", lambda: self.action_requested.emit("voice_stop"))
        self.voice_stop.setEnabled(False)
        controls.addWidget(self.voice_start)
        controls.addWidget(self.voice_stop)
        self.map_card.box.addLayout(controls)
        self.footer.setText("彩色感知 / 深度信息 / 人脸识别 / 语音交互")
        self.data_card.title.setText("实时监测")
        for item in (self.data_card.box.itemAt(index) for index in range(self.data_card.box.count())):
            widget = item.widget()
            if widget is not None and hasattr(widget, "text"):
                if widget.text() == "识别结果":
                    widget.setText("结果")
                elif widget.text() == "事件 / 错误 / 反馈":
                    widget.setText("反馈")
        self._voice_history = []
        self._voice_was_active = False

    @property
    def scene_name(self):
        return "导盲"

    def set_scene(self, scene):
        # ScenePage calls this once with its original default during creation.
        # There is no campus/power/forest selector or alternate scene here.
        if scene not in ("campus", "guide"):
            raise ValueError("工作台仅提供导盲场景")
        self.scene = "guide"
        self.subtitle.setText("导盲辅助 · 视觉感知与语音交互")
        self.scene_hint.setText("可读取当前画面或开启语音输入。")
        self.scene_hint.setToolTip(self.scene_hint.text())
        self.face_card.title.setText("人脸识别")
        self.face_card.badge.setText("已识别" if not self._face_recording_image.isNull() else "待接入")
        self.face_view.title = "人脸识别待接入"
        self.face_view.subtitle = "人脸检测 / 身份比对"
        self.metric_keys[1].setText("深度相机")
        self.metric_keys[2].setText("人脸识别")
        self.metric_values[1].setText("待连接")
        self.metric_values[2].setText("访客 01 · 98.6%" if not self._face_recording_image.isNull() else "待接入")
        self.analysis.setPlainText("预览模式：暂无设备数据。" if self.preview else "等待读取当前画面。")
        self.add_event("导盲工作台已打开。")
        self._sync_card_minima()
        QTimer.singleShot(0, self._sync_card_minima)

    def _apply_density(self):
        compact = self.height() < 740
        if compact == self._compact:
            return
        self._compact = compact
        self.setProperty("compact", compact)
        self.setStyleSheet(STYLE)
        self.root_layout.setContentsMargins(*((12, 8, 12, 8) if compact else (20, 14, 20, 12)))
        for layout in (self.root_layout, self.left_column, self.right_column,
                       self.columns, self.camera_deck, self.streams):
            layout.setSpacing(6 if compact else 10)
        for widget in (self.eyebrow, self.subtitle, self.footer, self.scene_hint):
            widget.setVisible(not compact)
        for card in (self.color_card, self.depth_card, self.face_card, self.map_card, self.data_card):
            margin = 8 if compact else 12
            card.box.setContentsMargins(margin, margin, margin, margin)
            card.box.setSpacing(4 if compact else 8)
        self.color_view.setMinimumHeight(100 if compact else 160)
        self.depth_view.setMinimumHeight(44 if compact else 86)
        self.face_view.setMinimumHeight(44 if compact else 86)
        self.analysis.setMinimumHeight(40 if compact else 65)
        self.events.setMinimumHeight(40 if compact else 60)
        self.metrics_grid.setVerticalSpacing(2 if compact else 8)
        self._sync_card_minima()
        QTimer.singleShot(0, self._sync_card_minima)

    def _sync_card_minima(self):
        for card in (self.color_card, self.depth_card, self.face_card, self.map_card, self.data_card):
            card.box.invalidate()
            height = card.box.totalMinimumSize().height()
            if card.minimumHeight() != height:
                card.setMinimumHeight(height)

    def show_navigation(self, visible):
        super().show_navigation(visible)
        if not visible:
            self.footer.setText("彩色感知 / 深度信息 / 人脸识别 / 语音交互")

    def voice_message(self, kind, text):
        self._voice_history.append(f"{kind}：{text}")
        self._voice_history = self._voice_history[-24:]
        self.voice_output.setPlainText("\n".join(self._voice_history))
        self.voice_output.verticalScrollBar().setValue(self.voice_output.verticalScrollBar().maximum())

    def voice_state(self, state):
        text = {"listening": "监听中", "thinking": "处理中", "speaking": "播报中",
                "idle": "待机", "loading": "加载中"}.get(state, state)
        self.map_card.badge.setText(text)
        self.voice_status.setText(text)

    def refresh(self):
        super().refresh()
        if not self.isVisible():
            return
        active = self._last_snapshot.get("voice_active", False)
        self.metric_values[1].setText(self._last_snapshot.get("depth_quality") or
                                      ("已连接" if self.depth_view.image is not None else "待连接"))
        self.metric_values[2].setText("访客 01 · 98.6%" if not self._face_recording_image.isNull() else "待接入")
        self.voice_start.setEnabled(not active)
        self.voice_stop.setEnabled(active)
        if not active and self._voice_was_active:
            self.map_card.badge.setText("未开启")
            self.voice_status.setText("语音已停止")
        self._voice_was_active = active
