"""Standalone workbench, retaining the existing shared controller lifecycle."""
from go2_ui.scene_preview.dashboard import SceneDashboard
from go2_ui.ui.QStackedWidget import Dashboard

from .page import WorkbenchPage, remove_school_brand, GUIDE_TITLE


class WorkbenchDashboard(SceneDashboard):
    def init_ui(self):
        # Build the same controller owners without replacing the common UI's
        # ScenePage factory or modifying its source/entry points.
        Dashboard.init_ui(self)
        self.setWindowTitle(GUIDE_TITLE)
        self.centralWidget().layout().removeWidget(self.bottom_nav)
        self.bottom_nav.hide()
        remove_school_brand(self.top_bar)
        self.top_bar.title.setText(GUIDE_TITLE)
        self.scene_page = WorkbenchPage(self._snapshot)
        self.scene_page.navigation_requested.connect(self._toggle_navigation)
        self.scene_page.action_requested.connect(self._scene_action)
        self.pages.addWidget(self.scene_page)
        self._last_log = ""
        self.main_panel.log_top.textChanged.connect(self._relay_log)
        self.right_panel.analysis_widget.analysis_box.textChanged.connect(self._relay_analysis)
        self.main_panel._sig_voice_state.connect(self._voice_state)
        self.main_panel._sig_voice_asr.connect(lambda text: self._voice_message("识别", text))
        self.main_panel._sig_voice_response.connect(lambda text: self._voice_message("回复", text))
        self.main_panel._sig_voice_error.connect(lambda text: self._voice_message("错误", text))
        self.main_panel._sig_voice_status.connect(self._voice_status)
        self.switch_page(1)

    def _voice_active(self):
        return (self.main_panel._mode_manager.active == "语音交互"
                or self.main_panel._starting_mode == "语音交互")

    def _voice_message(self, kind, text):
        if self._voice_active():
            self.scene_page.voice_message(kind, text)
            if kind == "错误":
                self.scene_page.voice_status.setText(text)
                self.scene_page.voice_status.setToolTip(text)
                self.scene_page.map_card.badge.setText("错误")

    def _voice_state(self, state):
        if self._voice_active():
            self.scene_page.voice_state(state)

    def _voice_status(self, text):
        if self._voice_active():
            self.scene_page.voice_status.setText(text)
            self.scene_page.voice_status.setToolTip(text)
            self.scene_page.voice_message("状态", text)

    def _scene_action(self, action):
        if action == "voice_start":
            if not self._motion_start_allowed():
                self.scene_page.voice_status.setText("导航或其他任务占用控制权")
                self.scene_page.add_event("请先在建图与导航面板关闭导航，再开启语音。")
                return
            if not self._voice_active():
                self.scene_page._voice_history.clear()
                self.scene_page.voice_output.clear()
            self.main_panel._select_mode("语音交互")
            if not self._voice_active():
                self.scene_page.map_card.badge.setText("未开启")
                self.scene_page.voice_status.setText("语音未启动，请查看反馈")
            self.scene_page.refresh()
        elif action == "voice_stop":
            if self.main_panel._mode_manager.active == "语音交互":
                self.main_panel.stop_current_mode()
            self.scene_page.refresh()
        else:
            super()._scene_action(action)

    def _snapshot(self):
        data = super()._snapshot()
        data["voice_active"] = self._voice_active()
        return data
