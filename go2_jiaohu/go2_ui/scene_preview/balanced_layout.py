"""Inspection-only layout adapter; existing controls retain their signals/state."""
from PyQt5.QtCore import QEvent, QObject, Qt, QTimer
from PyQt5.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget, QSizePolicy


def detach(layout, widget):
    for index in range(layout.count()):
        item = layout.itemAt(index)
        if item.widget() is widget:
            layout.takeAt(index)
            return True
        if item.layout() is not None and detach(item.layout(), widget):
            return True
    return False


class BalancedInspectionLayout(QObject):
    CONTROL_ROWS = (1, 2, 3, 5, 6, 7)

    def __init__(self, page):
        super().__init__(page)
        self.page = page
        self._size = None
        self.shell = QWidget(page)
        self.shell.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.shell.setObjectName("InspectionWorkspace")
        self.shell_box = QHBoxLayout(self.shell)
        self.shell_box.setContentsMargins(0, 0, 0, 0)
        self.shell_box.setSpacing(10)
        self.left_rail, self.left_grid = self._rail("左侧功能")
        self.right_rail, self.right_grid = self._rail("右侧功能")
        self.nav_rail, self.nav_grid = self._rail("自主导航")
        for row in (8, 9):
            self.nav_grid.setRowStretch(row, 1)
        self.nav_rail.setStyleSheet("QPushButton { font-size: 14px; }")
        self.nav_rail.hide()
        self._heading(self.nav_grid, 0, "地图视角")
        self._heading(self.nav_grid, 4, "任务控制")
        self.controls_button = QPushButton("导航控制")
        self.controls_button.setEnabled(False)
        self._put(self.nav_grid, 3, self.controls_button)
        self.nav_alert = QLabel()
        self.nav_alert.setTextFormat(Qt.PlainText)
        self.nav_alert.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.nav_alert.setStyleSheet("color:#ffbe68; padding-left:10px;")
        self.nav_alert.hide()
        page.root_layout.itemAt(0).layout().insertWidget(1, self.nav_alert, 1)
        page.navigation_button.setText("自主导航")
        page.navigation_button.setToolTip("打开自主导航建图画面，收起画面后导航任务继续运行")
        page.root_layout.replaceWidget(page.workspace, self.shell)
        self.shell_box.addWidget(self.left_rail)
        self.shell_box.addWidget(self.nav_rail)
        self.shell_box.addWidget(page.workspace, 1)
        self.shell_box.addWidget(self.right_rail)

        # Scene/navigation buttons used to share the top toolbar.
        toolbar = page.root_layout.itemAt(1).layout()
        for row, btn in enumerate(page.scene_buttons.values(), 1):
            toolbar.removeWidget(btn)
            self._put(self.left_grid, row, btn)
        for btn in (page.navigation_button, page.emergency_button):
            toolbar.removeWidget(btn)
        page.root_layout.removeItem(toolbar)
        self.old_toolbar = toolbar

        self._heading(self.left_grid, 0, "巡检场景")
        self._heading(self.left_grid, 4, "视觉感知")
        self.right_heading = self._heading(self.right_grid, 0, "目标作业")
        self._heading(self.right_grid, 4, "任务控制")
        detach(page.color_card.box, page.read_button)
        self._put(self.left_grid, 5, page.read_button)
        detach(page.feature_cards[0].box, page.face_button)
        self._put(self.left_grid, 6, page.face_button)
        for row, btn in ((1, page.tracking_button), (2, page.lock_button)):
            detach(page.feature_cards[1].box, btn)
            self._put(self.right_grid, row, btn)
        detach(page.arm_card.box, page.arm_button)
        page.arm_button.setText("机械臂控制")
        self._put(self.right_grid, 3, page.arm_button)
        self._put(self.right_grid, 5, page.navigation_button)
        self._put(self.right_grid, 6, page.emergency_button)
        page.emergency_button.setText("■  急停")

        self.context_button = QPushButton()
        self.context_button.setEnabled(False)
        self._put(self.right_grid, 1, self.context_button)
        self.context_hint = self._heading(self.right_grid, 2, "接口待接入")
        self.visual_hint = self._heading(self.left_grid, 6, "按需读取画面")
        self.device_tag = self._heading(self.left_grid, 7, "RGB-D 视觉")
        self.device_tag.setProperty("role", "badge")
        self.logs_button = QPushButton("运行日志  ▸")
        self.logs_button.setCheckable(True)
        self._put(self.right_grid, 7, self.logs_button)
        self.buttons = [*page.scene_buttons.values(), page.read_button, page.face_button,
                        page.tracking_button, page.lock_button, page.arm_button,
                        page.navigation_button, page.emergency_button, self.context_button,
                        self.logs_button, self.controls_button]
        if page.preview:
            for row, text in ((1, "3D 固定地图"), (2, "重置视角"), (5, "重启导航"), (6, "停止导航")):
                placeholder = QPushButton(text)
                placeholder.setEnabled(False)
                self._put(self.nav_grid, row, placeholder)
                self.buttons.append(placeholder)

        # All imagery, geographic context and results now occupy the center.
        monitor = page.monitor_scroll.widget()
        monitor.setMinimumWidth(620)
        page.columns.removeItem(page.left_column)
        page.left_column.setParent(None)
        page.columns.removeWidget(page.right_container)
        page.right_container.hide()
        self.center = QWidget(monitor)
        self.center.setLayout(page.left_column)
        page.columns.addWidget(self.center, 1)
        page.left_column.removeWidget(page.scene_hint)
        page.scene_hint.hide()
        self.info_strip = QWidget(self.center)
        info = QHBoxLayout(self.info_strip)
        info.setContentsMargins(0, 0, 0, 0)
        info.setSpacing(8)
        page.right_column.removeWidget(page.map_card)
        page.right_column.removeWidget(page.data_card)
        info.addWidget(page.map_card, 3)
        info.addWidget(page.data_card, 7)
        page.left_column.addWidget(self.info_strip)
        page.streams.setRowStretch(0, 2)
        page.streams.setRowStretch(1, 3)
        self._make_results()
        self._make_logs()
        for value in page.metric_values:
            value.setWordWrap(False)
        page.workspace.installEventFilter(self)
        # Measure only after Qt has laid out the card header and footer.
        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.timeout.connect(self._fit_camera_rows)
        self.center.installEventFilter(self)
        page.color_view.installEventFilter(self)
        self.update_scene()
        self.update_geometry()
        QTimer.singleShot(0, self.update_geometry)

    def _rail(self, name):
        rail = QFrame(self.shell)
        rail.setAccessibleName(name)
        rail.setProperty("card", True)
        box = QGridLayout(rail)
        box.setContentsMargins(9, 12, 9, 10)
        box.setSpacing(8)
        box.setColumnStretch(0, 1)
        # Share spare height across both groups, including the bottom row.
        for row in self.CONTROL_ROWS:
            box.setRowStretch(row, 1)
        return rail, box

    @staticmethod
    def _heading(grid, row, text):
        heading = QLabel(text)
        heading.setAlignment(Qt.AlignCenter)
        heading.setProperty("role", "muted")
        heading.setMinimumWidth(0)
        heading.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        grid.addWidget(heading, row, 0, Qt.AlignVCenter)
        return heading

    @staticmethod
    def _put(grid, row, widget):
        widget.setMinimumWidth(0)
        widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        grid.addWidget(widget, row, 0, Qt.AlignVCenter)

    def _make_results(self):
        p = self.page
        box = p.data_card.box
        labels = [box.itemAt(index).widget() for index in range(box.count())]
        analysis_heading = next(label for label in labels if isinstance(label, QLabel) and label.text() == "识别结果")
        events_heading = next(label for label in labels if isinstance(label, QLabel) and label.text() == "事件 / 错误 / 反馈")
        box.removeItem(p.metrics_grid)
        for widget in (analysis_heading, events_heading, p.analysis, p.events):
            box.removeWidget(widget)
        events_heading.hide()
        result = QVBoxLayout()
        result.setSpacing(3)
        result.addWidget(analysis_heading)
        result.addWidget(p.analysis, 1)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addLayout(p.metrics_grid, 1)
        row.addLayout(result, 1)
        box.addLayout(row, 1)

    def _make_logs(self):
        self.log_drawer = QFrame(self.shell)
        self.log_drawer.setObjectName("InspectionLogDrawer")
        self.log_drawer.setProperty("card", True)
        self.log_drawer.hide()
        box = QVBoxLayout(self.log_drawer)
        box.setContentsMargins(10, 8, 10, 8)
        box.setSpacing(5)
        header = QHBoxLayout()
        heading = QLabel("运行日志 · 事件 / 错误 / 反馈")
        heading.setProperty("role", "cardTitle")
        header.addWidget(heading, 1)
        close = QPushButton("收起")
        close.clicked.connect(lambda: self.logs_button.setChecked(False))
        header.addWidget(close)
        box.addLayout(header)
        box.addWidget(self.page.events, 1)
        self.logs_button.toggled.connect(self._toggle_logs)

    def _toggle_logs(self, visible):
        self.logs_button.setText("收起日志  ▾" if visible else "运行日志  ▸")
        self.log_drawer.setVisible(visible)
        if visible:
            self._place_logs()
            self.log_drawer.raise_()

    def _place_logs(self):
        area = self.page.workspace.geometry()
        height = min(220, max(120, round(area.height()*.4)))
        self.log_drawer.setGeometry(area.x()+4, area.bottom()-height-3,
                                   max(1, area.width()-8), height)

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Resize, QEvent.Show):
            if obj is self.page.workspace:
                self._place_logs()
            else:
                self._fit_timer.start(0)
        return super().eventFilter(obj, event)

    def _fit_camera_rows(self):
        p = self.page
        if not self.center.isVisible():
            return
        # Reconstruct the original allocation independently of any previous
        # resize. Keep the top auxiliary row at its original 2/5 share.
        column = p.left_column
        margins = column.contentsMargins()
        available = self.center.height() - margins.top() - margins.bottom() - column.spacing()
        base = self.info_strip.minimumHeight()
        deck = available - base
        rows = deck - p.streams.verticalSpacing()
        top = max(round(rows * .4), p.depth_card.minimumHeight(),
                  p.feature_cards[0].minimumHeight())
        bottom_min = max(p.arm_card.minimumHeight(), p.feature_cards[1].minimumHeight())
        # The D435i supplies 640x480. Size for that stream without reacting to
        # individual frames, recognition overlays, or temporary signal loss.
        chrome = p.color_card.height() - p.color_view.height()
        frame = round(p.color_view.width() * .75)
        extra = deck - chrome - frame
        # On wide windows allow a small transfer only while the image still
        # fills at least 80% of the viewport. Limit the map to a third.
        wide_allowance = min(round(deck * .03), deck - chrome - round(frame * .8))
        extra = max(extra, wide_allowance)
        shift = max(0, min(extra, rows - top - bottom_min, self.center.height() // 3 - base))
        bottom = rows - top - shift
        if bottom <= 0:
            return
        if (column.stretch(0), column.stretch(1)) != (deck - shift, base + shift):
            column.setStretch(0, deck - shift)
            column.setStretch(1, base + shift)
        if (p.streams.rowStretch(0), p.streams.rowStretch(1)) != (top, bottom):
            p.streams.setRowStretch(0, top)
            p.streams.setRowStretch(1, bottom)

    def update_scene(self):
        p = self.page
        campus = p.scene == "campus"
        # Keep only one widget per cell; hidden overlapping grid items cause
        # Qt to calculate different row spacing on the two rails.
        for widget in (p.tracking_button, p.lock_button, self.context_button, self.context_hint):
            self.right_grid.removeWidget(widget)
        for widget in (p.face_button, self.visual_hint):
            self.left_grid.removeWidget(widget)
        if campus:
            self._put(self.right_grid, 1, p.tracking_button)
            self._put(self.right_grid, 2, p.lock_button)
            self._put(self.left_grid, 6, p.face_button)
        else:
            self._put(self.right_grid, 1, self.context_button)
            self._put(self.right_grid, 2, self.context_hint)
            self._put(self.left_grid, 6, self.visual_hint)
        p.face_button.setVisible(campus)
        p.tracking_button.setVisible(campus)
        p.lock_button.setVisible(campus)
        self.context_button.setVisible(not campus)
        self.context_hint.setVisible(not campus)
        self.visual_hint.setVisible(not campus)
        self.context_button.setText(p.feature_cards[0].title.text())
        self.context_button.setToolTip("检测接口待接入")
        self.right_heading.setText("目标作业" if campus else "设备作业")

    def attach_navigation(self, nav):
        selector, reset = nav.rviz_view.take_map_controls()
        for row, widget in ((1, selector), (2, reset), (5, nav.restart_button), (6, nav.stop_navigation_button)):
            self._put(self.nav_grid, row, widget)
            widget.setFixedHeight(self.controls_button.height())
            self.buttons.append(widget)
        dialog = nav.controls_dialog
        self.controls_button.setEnabled(True)
        self.controls_button.clicked.connect(dialog.show)
        self.controls_button.clicked.connect(dialog.raise_)
        nav.alert_changed.connect(self._navigation_alert)

    def _navigation_alert(self, message):
        if message:
            self.page.add_event(message)
        self.nav_alert.setToolTip(message)
        self._show_navigation_alert()

    def _show_navigation_alert(self):
        message = self.nav_alert.toolTip()
        visible = bool(message) and not self.nav_rail.isHidden()
        self.nav_alert.setVisible(visible)
        if visible:
            brief = message.splitlines()[0].removeprefix("导航启动失败 / 已退出：")
            text = self.nav_alert.fontMetrics().elidedText(brief, Qt.ElideRight,
                                                           max(100, self.page.width() - 460))
            self.nav_alert.setText(text)

    def navigation_changed(self, visible):
        p = self.page
        p.navigation_button.setText("收起导航" if visible else "自主导航")
        if visible == (not self.nav_rail.isHidden()):
            return
        self.logs_button.setChecked(False)
        target = self.nav_grid if visible else self.right_grid
        for row, widget in enumerate((p.navigation_button, p.emergency_button, self.logs_button), 7 if visible else 5):
            self._put(target, row, widget)
            widget.show()
        self.left_rail.setVisible(not visible)
        self.right_rail.setVisible(not visible)
        self.nav_rail.setVisible(visible)
        self._show_navigation_alert()
        # Reparenting reapplies the stylesheet's smaller minimum height.
        self._size_buttons()

    def _size_buttons(self):
        height = max(32, min(74, round(self.page.height() * .075)))
        for btn in self.buttons:
            btn.setFixedHeight(height)
        self.device_tag.setFixedHeight(height)
        for grid in (self.left_grid, self.right_grid, self.nav_grid):
            for row in self.CONTROL_ROWS:
                grid.setRowMinimumHeight(row, height)

    def update_geometry(self):
        p = self.page
        size = p.width(), p.height()
        if size == self._size:
            self._place_logs()
            return
        previous = self._size
        self._size = size
        short = p.height() < 540
        compact = p.height() < 740
        width = max(124, min(210, round(p.width() * .13)))
        self.nav_rail.setFixedWidth(max(160, width))
        self._show_navigation_alert()
        rail_style = "QPushButton { font-size: 14px; }" if width >= 150 else ""
        for rail in (self.left_rail, self.right_rail):
            rail.setFixedWidth(width)
            if rail.styleSheet() != rail_style:
                rail.setStyleSheet(rail_style)
        self._size_buttons()
        for grid in (self.left_grid, self.right_grid, self.nav_grid):
            grid.setVerticalSpacing(6 if compact else 9)
        self.info_strip.setMinimumHeight(100 if short else (116 if compact else 156))
        p.satellite_view.setMinimumHeight(28 if short else 42)
        p.analysis.setMinimumHeight(20 if short else 35)
        p.map_hint.hide()
        p.scene_hint.hide()
        # Two rows of telemetry on short screens reserve height for imagery.
        for index, (key, value) in enumerate(zip(p.metric_keys, p.metric_values)):
            p.metrics_grid.removeWidget(key)
            p.metrics_grid.removeWidget(value)
            row, column = (index//2, index % 2*2) if short else (index, 0)
            p.metrics_grid.addWidget(key, row, column)
            p.metrics_grid.addWidget(value, row, column+1)
        p.metrics_grid.setVerticalSpacing(2)
        for card in (p.map_card, p.data_card):
            card.box.setContentsMargins(7, 6, 7, 6)
            card.box.setSpacing(3)
        p._sync_card_minima()
        if previous and (previous[1] < 540) != short:
            # The two/four-row metrics grid settles after the resize event.
            QTimer.singleShot(0, p._sync_card_minima)
        self._fit_timer.start(0)
        self._place_logs()
