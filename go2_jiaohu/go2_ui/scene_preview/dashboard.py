"""Common interaction/inspection dashboard, reusing existing control widgets."""
import time

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QScrollArea

from go2_ui.ui.QStackedWidget import Dashboard
from go2_ui.ui.bottom_nav import BottomNav
from .scene_page import ScenePage


class SceneDashboard(Dashboard):
    def init_ui(self):
        super().init_ui()
        self.setWindowTitle("邦邦机器狗智能交互与巡检平台")
        old_nav = self.bottom_nav
        self.bottom_nav = BottomNav(items=[("交互", 0, "home.svg"), ("巡检", 1, "daoh.svg")])
        self.centralWidget().layout().replaceWidget(old_nav, self.bottom_nav)
        old_nav.hide()
        old_nav.deleteLater()
        self.bottom_nav.switch_page.connect(self.switch_page)
        self.bottom_nav.set_active(0)
        self.scene_page = ScenePage(self._snapshot)
        self.scene_page.enable_face_control()
        self.scene_page.enable_tracking_control()
        self.scene_page.enable_balanced_layout()
        self.scene_page.color_view.image_clicked.connect(self._select_tracking_target)
        from go2_ui.face_recognition.controller import FaceController
        self._face_recognition = FaceController(self)
        self._face_recognition.state_changed.connect(self._face_state)
        self._face_recognition.gallery_loaded.connect(self._face_gallery)
        self.scene_page.scene_requested.connect(self._change_scene)
        self.scene_page.navigation_requested.connect(self._toggle_navigation)
        self.scene_page.action_requested.connect(self._scene_action)
        self.pages.addWidget(self.scene_page)
        self._last_log = ""
        self.main_panel.log_top.textChanged.connect(self._relay_log)
        self.right_panel.analysis_widget.analysis_box.textChanged.connect(self._relay_analysis)

    def switch_page(self, index):
        if index == self.pages.currentIndex():
            return
        if index == 1:
            if self.main_panel.enter_safe_idle() is False:
                self.main_panel.log_top.append("正在停止人体跟随，请稍后再进入场景巡检。")
                return
            if self._near_session is not None and self._near_session.active:
                self.main_panel.log_top.append("SDK 视觉任务正在退出，请稍后再进入场景巡检。")
                return
        else:
            # Stop scene follow/vision before returning to the interaction controls.
            if self.main_panel.enter_safe_idle() is False:
                self.scene_page.add_event("正在停止人体跟随并恢复相机，请稍后再切换。")
                return
            page = getattr(self, "navigation_page", None)
            if page is not None:
                page.deactivate()
        if index != 1:
            self._stop_face_recognition()
        self.pages.setCurrentIndex(index)
        self.bottom_nav.set_active(index)
        if index == 1 and self.scene_page.navigation_button.isChecked():
            self.navigation_page.activate()

    def _get_navigation_page(self):
        # Keep navigation_page as the real NavigationPage for inherited visual
        # navigation sessions, shutdown, and control-ownership checks.
        if not hasattr(self, "navigation_page"):
            from go2_ui.navigation.navigation_page import NavigationPage
            layout = self.scene_page._balanced_layout
            if layout is not None:
                self.navigation_page = NavigationPage(self, map_only=True)
                layout.attach_navigation(self.navigation_page)
            else:
                self.navigation_page = NavigationPage(self, camera_preview=self.main_panel.video_widget.preview_frame)
                self.navigation_page.setMinimumSize(940, 320)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QScrollArea.NoFrame)
            scroll.setWidget(self.navigation_page)
            self.navigation_scroll = scroll
            self.scene_page.navigation_layout.addWidget(scroll)
            self._connect_navigation_events(self.navigation_page)
        return self.navigation_page

    def _connect_navigation_events(self, page):
        if getattr(self, "_observed_nav_worker", None) is page.worker:
            return
        self._observed_nav_worker = page.worker
        page.worker.log_message.connect(self.scene_page.add_event)
        page.worker.control_finished.connect(
            lambda operation, success, message: self.scene_page.add_event(message))
        page.worker.map_saved.connect(
            lambda success, message: self.scene_page.add_event(message))
        page.worker.goal_finished.connect(
            lambda success, message: self.scene_page.add_event(message))

    def _change_scene(self, scene):
        if scene == self.scene_page.scene:
            return
        if self.main_panel.enter_safe_idle() is False:
            self.scene_page.scene_buttons[self.scene_page.scene].setChecked(True)
            self.scene_page.add_event("正在停止人体跟随，请等待相机释放后再切换场景。")
            return
        self._stop_face_recognition()
        self.scene_page.set_scene(scene)

    def _toggle_navigation(self, visible):
        if visible:
            if self.main_panel.enter_safe_idle() is False:
                self.scene_page.navigation_button.setChecked(False)
                self.scene_page.add_event("正在停止人体跟随，请稍后展开导航。")
                return
            if self._near_session is not None and self._near_session.active:
                self.scene_page.navigation_button.setChecked(False)
                self.scene_page.add_event("SDK 视觉任务正在退出，请稍后展开导航。")
                return
            self._stop_face_recognition()
            self._get_navigation_page()
        elif hasattr(self, "navigation_page"):
            self.navigation_page.deactivate()
        self.scene_page.show_navigation(visible)
        if visible:
            # RViz reads the initial viewport from its profile. A hidden
            # QScrollArea still has its default 638x478 viewport.
            self.navigation_page.activate()
        self.scene_page.add_event("已展开自主导航。" if visible else "已收起导航显示，运行中的导航任务继续执行。")

    def _scene_action(self, action):
        panel = self.main_panel
        if action in ("tracking_toggle", "tracking_lock"):
            self._tracking_action(action)
        elif action == "face_toggle":
            service = getattr(self, "_face_recognition", None)
            if service is None or self.scene_page.scene != "campus":
                return
            if service.enabled:
                service.stop()
            elif panel._follow_session is not None and panel._follow_session.active:
                self.scene_page.face_button.setChecked(False)
                self.scene_page.add_event("请先停止人体跟随并恢复 D435i 彩色画面，再开启人脸识别。")
            else:
                service.start()
            self.scene_page.refresh()
        elif action == "read":
            panel._on_refresh_scene()
        elif action == "follow_preview":
            if self.scene_page.scene != "campus":
                return
            if not self._motion_start_allowed():
                self.scene_page.add_event("导航或其他运动任务占用控制权，请先在导航控制中关闭导航。")
                return
            self._stop_face_recognition()
            panel._select_mode("人体跟随")
        elif action == "follow_start":
            panel._begin_person_follow(.35, 1.5)
        elif action == "follow_stop":
            panel._pause_person_follow()
        elif action == "stop":
            self._stop_face_recognition()
            panel.stop_current_mode()
            self.scene_page.add_event("已请求停止当前视觉 / 人体跟随功能；导航请使用取消目标或急停。")
        elif action == "emergency":
            self._stop_face_recognition()
            self._cancel_visual_move()
            panel.enter_safe_idle()
            page = self._get_navigation_page()
            page.cancel_restart()
            # A stopped bridge may be recreated without activating RViz/Nav2.
            page._ensure_bridge()
            self._connect_navigation_events(page)
            page.worker.enqueue("emergency_stop")
            self.scene_page.add_event("已请求急停，控制结果请查看导航反馈。")

    def _tracking_action(self, action):
        if self.scene_page.scene != "campus":
            return
        panel, session = self.main_panel, self.main_panel._follow_session
        if action == "tracking_toggle":
            if session is not None and session.active:
                panel.stop_current_mode()
            elif not self._motion_start_allowed():
                self.scene_page.add_event("导航或其他运动任务占用控制权，请先关闭该任务再开启跟踪。")
            else:
                from .locked_follow import LockedFollowSession
                self._stop_face_recognition()
                previous = getattr(panel, '_follow_session_factory', None)
                try:
                    panel._follow_session_factory = LockedFollowSession
                    panel._select_mode("人体跟随")
                finally:
                    panel._follow_session_factory = previous
        elif session is not None and session.active and hasattr(session, "lock_target"):
            if session.motion_active:
                panel._pause_person_follow()
            else:
                panel._begin_person_follow(.35, 1.5)
        self.scene_page.refresh()

    def _select_tracking_target(self, u, v):
        session = self.main_panel._follow_session
        if session is not None and session.active and hasattr(session, "select_target"):
            session.select_target(u, v)
            self.scene_page.refresh()

    def _face_state(self, state, message):
        self.scene_page.set_face_state(state, message)
        self.scene_page.add_event(message)

    def _face_gallery(self, info):
        skipped = info.get("skipped", [])
        if skipped:
            self.scene_page.add_event(f"人脸库跳过 {len(skipped)} 张无效照片："+
                                      "；".join(f"{name}（{reason}）" for name, reason in skipped[:5]))

    def _stop_face_recognition(self):
        service = getattr(self, "_face_recognition", None)
        if service is not None and service.enabled:
            service.stop()

    def closeEvent(self, event):
        service = getattr(self, "_face_recognition", None)
        if service is not None and not service.shutdown():
            self.scene_page.add_event("人脸识别正在退出，请稍后再关闭界面。")
            event.ignore()
            return
        super().closeEvent(event)

    def _relay_log(self):
        text = self.main_panel.log_top.toPlainText().splitlines()
        message = text[-1] if text else ""
        if message and message != self._last_log:
            self._last_log = message
            self.scene_page.add_event(message)

    def _relay_analysis(self):
        if self.pages.currentIndex() == 1:
            self.scene_page.analysis.setPlainText(self.right_panel.analysis_widget.analysis_box.toPlainText())

    def _snapshot(self):
        panel, depth_widget = self.main_panel, self.right_panel.depth_widget
        session = panel._follow_session
        follow = session is not None and session.active
        tracking = session.tracking_snapshot() if follow and hasattr(session, "tracking_snapshot") else {}
        color = None
        if follow:
            color, _ = panel.video_widget.preview_frame()
        else:
            color_sequence, bgr = depth_widget.get_latest_color_sample()
            if bgr is not None:
                height, width = bgr.shape[:2]
                color = QImage(bgr.data, width, height, bgr.strides[0], QImage.Format_BGR888).copy()
        service = getattr(self, "_face_recognition", None)
        face = {}
        if service is not None:
            if service.enabled:
                if follow:
                    service.stop()
                else:
                    service.submit(color_sequence, depth_widget._color_frame_time, bgr)
            face = service.snapshot()
        # Read the existing single owner's buffer, including the follow owner's
        # native depth. Never open an additional RealSense pipeline.
        with depth_widget._buf_lock:
            pixels = depth_widget._buf_depth_bytes
            width, height = depth_widget._buf_depth_w, depth_widget._buf_depth_h
            fresh = time.monotonic() - depth_widget._depth_frame_time <= 2.0
        depth = QImage(pixels, width, height, width*3, QImage.Format_RGB888).copy() if pixels and fresh else None
        controls = panel._follow_controls
        nav = getattr(self, "navigation_page", None)
        if nav is not None:
            self._connect_navigation_events(nav)
        return {
            "color": color, "depth": depth, "follow": follow,
            "face": face,
            "tracking": tracking,
            "depth_quality": depth_widget._depth_quality if depth is not None else "",
            "depth_detail": depth_widget.depth_info.text(),
            "follow_ready": bool(follow and controls and controls.start_btn.isEnabled()),
            "follow_moving": bool(follow and controls and controls.stop_btn.isEnabled()),
            "follow_metrics": controls.metrics.text() if follow and controls else "",
            "busy": panel._visual_busy,
            "status": "正在停止人体跟随" if follow and session.closing else
                      ("人体跟随运行中" if follow and session.motion_active else
                       ("人体跟随预览" if follow else
                        ("正在读取画面" if panel._visual_busy else (panel._mode_manager.active or "待机")))),
            "navigation": nav.status_label.text().lstrip("● ") if nav else "未启动 · 按需展开",
        }
