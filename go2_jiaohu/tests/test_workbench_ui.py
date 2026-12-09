"""Independent workbench UI and existing voice lifecycle, without devices."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtCore import QCoreApplication, QEvent
from PyQt5.QtWidgets import QApplication, QLabel

from go2_ui.workbench.page import GUIDE_TITLE


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def workbench(app, monkeypatch):
    from go2_ui.ui import main_control_panel as controls
    from go2_ui.ui.right_panel import DepthWidget
    from go2_ui.navigation import navigation_page as navigation
    from tests.test_current_navigation_ui import DisplayWorker
    from go2_ui.workbench.dashboard import WorkbenchDashboard
    monkeypatch.setattr(controls.VideoWidget, "_start_camera", lambda self: None)
    monkeypatch.setattr(DepthWidget, "_start_realsense", lambda self: None)
    monkeypatch.setattr(navigation, "RosNavigationWorker", DisplayWorker)
    monkeypatch.setattr(navigation.NavigationPage, "_autostart", lambda self: None)
    monkeypatch.setattr(navigation.RvizView, "start", lambda self: None)
    monkeypatch.setattr(navigation.RvizView, "shutdown", lambda self: None)
    old_style = app.styleSheet()
    app.setStyleSheet((ROOT/"go2_jiaohu/go2_ui/resources/qss/cyber_blue.qss").read_text())
    window = WorkbenchDashboard()
    window.resize(1280, 800)
    window.show()
    app.processEvents()
    yield window
    window.close()
    app.processEvents()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.setStyleSheet(old_style)


@pytest.mark.parametrize("size", [(1200, 760), (1280, 800), (1920, 1080), (1024, 600)])
def test_requested_changes_and_responsive_brand_removal(workbench, app, size):
    workbench.resize(*size)
    for _ in range(6):
        app.processEvents()
    page = workbench.scene_page
    assert workbench.pages.currentWidget() is page
    assert page.page_title.text() == "工作台"
    assert workbench.bottom_nav.isHidden()
    assert workbench.top_bar.school_label.text() == ""
    assert workbench.top_bar._school_separator.size().isEmpty()
    assert workbench.top_bar.title.text() == GUIDE_TITLE
    assert workbench.windowTitle() == GUIDE_TITLE
    assert page.scene == "guide" and page.scene_name == "导盲"
    assert page.scene_buttons == {}
    assert page.streams.count() == 2
    assert page.depth_card.isVisible() and page.face_card.isVisible()
    assert page.face_card.title.text() == "人脸识别"
    assert page.face_card.badge.text() == "已识别"
    assert page.face_view.image is not None and not page.face_view.image.isNull()
    assert page.arm_card.isHidden()
    assert page.feature_cards[1].isHidden()
    assert page.follow_button.isHidden()
    assert page.map_card.title.text() == "语音输入"
    assert not page.satellite_view.isVisible()
    assert not page.map_hint.isVisible()
    assert not any("西安电子科技大学" in item.text() for item in workbench.findChildren(QLabel) if item.isVisible())
    visible_labels = [item.text() for item in workbench.findChildren(QLabel) if item.isVisible()]
    assert "实时监测" in visible_labels and "结果" in visible_labels and "反馈" in visible_labels
    assert not any("机械臂" in text or "陌生人" in text for text in visible_labels)
    assert page.monitor_scroll.verticalScrollBar().maximum() == 0
    assert page.monitor_scroll.horizontalScrollBar().maximum() == 0
    assert workbench.main_panel.speech_ctrl is None
    assert not hasattr(workbench, "navigation_page")


def install_speech(workbench, monkeypatch, *, fail=False):
    from go2_ui.ui import main_control_panel as controls
    calls = []

    class Speech:
        is_running = False

        def start(self):
            calls.append("start")
            if fail:
                self.on_error("麦克风不可用")
                return False
            self.is_running = True
            self.on_state("listening")
            self.on_status("麦克风已就绪")
            return True

        def stop(self):
            calls.append("stop")
            self.is_running = False

    speech = Speech()
    monkeypatch.setattr(controls, "SpeechController", lambda **kwargs: speech)
    monkeypatch.setattr(workbench, "_motion_start_allowed", lambda: True)
    return calls, speech


def test_voice_start_stop_transcript_and_stale_callback_guard(workbench, monkeypatch):
    calls, speech = install_speech(workbench, monkeypatch)
    page = workbench.scene_page
    page.voice_start.click()
    page.voice_start.click()
    assert calls == ["start"]
    assert workbench.main_panel._mode_manager.active == "语音交互"
    assert page.voice_stop.isEnabled()
    speech.on_asr("现场设备是否正常")
    speech.on_response("已收到你的问题")
    assert "现场设备是否正常" in page.voice_output.toPlainText()
    assert "已收到你的问题" in page.voice_output.toPlainText()
    page.voice_stop.click()
    assert calls == ["start", "stop"]
    previous = page.voice_output.toPlainText()
    speech.on_asr("迟到的旧识别结果")
    assert page.voice_output.toPlainText() == previous
    assert page.voice_start.isEnabled()


def test_voice_failure_and_navigation_guard_are_visible(workbench, monkeypatch):
    calls, speech = install_speech(workbench, monkeypatch, fail=True)
    page = workbench.scene_page
    page.voice_start.click()
    assert calls == ["start"]
    assert "麦克风不可用" in page.voice_output.toPlainText()
    assert workbench.main_panel._mode_manager.active is None
    monkeypatch.setattr(workbench, "_motion_start_allowed", lambda: False)
    page.voice_start.click()
    assert calls == ["start"]
    assert "占用控制权" in page.voice_status.text()


def test_single_guide_scene_and_navigation_keep_existing_lifecycle(workbench, monkeypatch):
    calls, speech = install_speech(workbench, monkeypatch)
    page = workbench.scene_page
    page.voice_start.click()
    with pytest.raises(ValueError, match="仅提供导盲场景"):
        page.set_scene("power")
    assert page.scene == "guide"
    page.navigation_button.click()
    assert calls == ["start", "stop"]
    nav = workbench.navigation_page
    assert workbench.navigation_scroll.widget() is nav
    assert page.workspace.currentIndex() == 1
    page.navigation_button.click()
    assert not nav._active
    assert nav.worker.commands == []
    page.emergency_button.click()
    assert nav.worker.commands == [("emergency_stop",)]


def test_preview_and_script_never_import_device_backends(tmp_path):
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONNOUSERSITE": "1"}
    result = subprocess.run([sys.executable, "-c", "import workbench_ui, sys; "
        "assert 'go2_ui.ui.main_control_panel' not in sys.modules; "
        "assert 'pyrealsense2' not in sys.modules"], env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    image = tmp_path/"workbench.png"
    result = subprocess.run(["bash", str(ROOT/"scripts/run_workbench_ui.sh"), "--preview",
        "--screenshot", str(image)], env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert image.read_bytes().startswith(b"\x89PNG")


def test_refresh_uses_real_depth_status_and_preserves_recording_photo(workbench, app):
    from PyQt5.QtGui import QImage
    page = workbench.scene_page
    frame = QImage(640, 480, QImage.Format_RGB888)
    frame.fill(0xff445566)
    page.snapshot = lambda: {"color": frame, "depth": frame,
                             "depth_quality": "有效 72%", "status": "待机"}
    page.timer.stop()
    for _ in range(6):
        page.refresh()
        app.processEvents()
    geometry = [card.geometry().getRect() for card in (page.color_card, page.depth_card, page.face_card)]
    for _ in range(20):
        page.refresh()
        app.processEvents()
        assert [card.geometry().getRect() for card in (page.color_card, page.depth_card, page.face_card)] == geometry
    assert page.metric_values[1].text() == "有效 72%"
    assert page.metric_values[2].text() == "访客 01 · 98.6%"
    assert page.face_card.badge.text() == "已识别"
    assert page.face_view.image is page._face_recording_image


@pytest.mark.parametrize("size", [(1200, 760), (1280, 800), (1920, 1080)])
def test_recording_photo_and_depth_proportions_have_limited_margins(workbench, app, size):
    workbench.resize(*size)
    for _ in range(8):
        app.processEvents()
    page = workbench.scene_page
    assert page.right_container.width() >= 300
    assert page.middle_panel.width() <= 500
    for view, width, height in ((page.depth_view, 640, 480),
                                (page.face_view, page.face_view.image.width(), page.face_view.image.height())):
        scale = min(view.width()/width, view.height()/height)
        assert width*height*scale*scale/(view.width()*view.height()) >= .88


def test_live_entry_shares_common_ui_lock(tmp_path):
    with (tmp_path/f"bangbang-ui-{os.getuid()}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run(["bash", str(ROOT/"scripts/run_workbench_ui.sh")],
            env={**os.environ, "XDG_RUNTIME_DIR": str(tmp_path)}, capture_output=True, text=True, timeout=5)
    assert result.returncode == 1
    assert "已有 UI 占用设备" in result.stderr
