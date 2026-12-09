"""Scene UI integration: no physical devices, model calls, or ROS contexts."""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtCore import Qt, QEvent, QCoreApplication, QObject
from PyQt5.QtGui import QImage, QPixmap, QColor
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QLabel

from scene_ui import make_preview_window
from go2_ui.scene_preview.scene_page import SCENES, ImageView


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def preview(app):
    window = make_preview_window()
    window.resize(1440, 900)
    window.show()
    app.processEvents()
    yield window
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture
def live(app, monkeypatch):
    from go2_ui.ui import main_control_panel as controls
    from go2_ui.ui.right_panel import DepthWidget
    from go2_ui.navigation import navigation_page as navigation
    from tests.test_current_navigation_ui import DisplayWorker
    from go2_ui.scene_preview.dashboard import SceneDashboard
    monkeypatch.setattr(controls.VideoWidget, "_start_camera", lambda self: None)
    monkeypatch.setattr(DepthWidget, "_start_realsense", lambda self: None)
    monkeypatch.setattr(navigation, "RosNavigationWorker", DisplayWorker)
    monkeypatch.setattr(navigation.NavigationPage, "_autostart", lambda self: None)
    monkeypatch.setattr(navigation.RvizView, "start", lambda self: None)
    monkeypatch.setattr(navigation.RvizView, "shutdown", lambda self: None)
    previous_style = app.styleSheet()
    app.setStyleSheet((Path(__file__).parents[1]/"go2_ui/resources/qss/cyber_blue.qss").read_text())
    window = SceneDashboard()
    window.resize(1440, 900)
    window.show()
    app.processEvents()
    yield window
    window.close()
    app.processEvents()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.setStyleSheet(previous_style)


def test_preview_does_not_import_device_backends():
    # Separate interpreter: other integration fixtures import the live classes.
    import subprocess
    result = subprocess.run([sys.executable, "-c",
        "import scene_ui, sys; "
        "assert 'go2_ui.ui.main_control_panel' not in sys.modules; "
        "assert 'go2_ui.navigation.ros_bridge' not in sys.modules; "
        "assert 'pyrealsense2' not in sys.modules"], check=False)
    assert result.returncode == 0


@pytest.mark.parametrize("scene", list(SCENES))
def test_scene_buttons_change_views_and_honest_status(preview, scene):
    page = preview.scene_page
    QTest.mouseClick(page.scene_buttons[scene], Qt.LeftButton)
    assert page.scene == scene
    for index, (title, _) in enumerate(SCENES[scene]["slots"]):
        assert page.feature_cards[index].title.text() == title
    assert page.arm_card.isVisible()
    assert page.arm_card.badge.text() == "待接入"
    assert not page.arm_button.isEnabled()
    assert page.metric_values[2].text() == SCENES[scene]["metrics"][1][1]
    assert page.follow_button.isHidden() == (scene != "campus")
    assert page.color_view.image is None


def test_preview_navigation_and_actions_are_explicitly_disconnected(preview):
    page = preview.scene_page
    page.navigation_button.click()
    assert page.workspace.currentIndex() == 1
    page.emergency_button.click()
    assert "未发送实机急停" in page.events.toPlainText()
    page.navigation_button.click()
    assert page.workspace.currentIndex() == 0
    page.read_button.click()
    assert "暂无识别结果" in page.events.toPlainText()


@pytest.mark.parametrize("size", [(1440, 900), (1280, 720), (800, 600)])
def test_small_screens_keep_controls_accessible(preview, app, size):
    preview.resize(*size)
    app.processEvents()
    page = preview.scene_page
    assert preview.width() == size[0]
    assert page.emergency_button.isVisible()
    assert page.emergency_button.geometry().right() < page.width()
    if size[0] == 1440:
        assert page.monitor_scroll.verticalScrollBar().maximum() == 0
    if size[0] == 800:
        assert page.monitor_scroll.horizontalScrollBar().maximum() > 0
    assert page.monitor_scroll.verticalScrollBar().maximum() == 0


@pytest.mark.parametrize("size", [(1920, 1080), (1440, 900), (1280, 720), (1024, 600)])
def test_styled_dashboard_fits_all_scenes_and_camera_uses_space(live, app, size):
    live.resize(*size)
    live.switch_page(1)
    page = live.scene_page
    for scene in SCENES:
        page.scene_buttons[scene].click()
        for _ in range(6):
            app.processEvents()
        assert live.width() == size[0] and live.height() == size[1]
        assert page.monitor_scroll.verticalScrollBar().maximum() == 0
        assert page.monitor_scroll.horizontalScrollBar().maximum() == 0
        assert page.data_card.height() >= page.data_card.minimumSizeHint().height()
        for card in (page.data_card, page.arm_card):
            for widget in card.findChildren(QLabel):
                if widget.parentWidget() is card and widget.isVisible():
                    assert card.rect().contains(widget.geometry())
        assert page.arm_card.rect().contains(page.arm_button.geometry())
        view = page.color_view
        scale = min(view.width()/640, view.height()/480)
        # Native D435i 4:3 uses most of the area; the former shallow viewport
        # used only ~34% even at 1920x1080.
        assert (640*480*scale*scale)/(view.width()*view.height()) >= .75


@pytest.mark.parametrize("size", [(1200, 760), (1280, 800), (1920, 1080)])
def test_real_desktop_camera_proportions_and_smaller_map(live, app, size):
    # The user's 1280x800 desktop leaves a roughly 1200x760 app area after the
    # dock/panel. Include this size rather than testing only 16:9 windows.
    frame = QImage(640, 480, QImage.Format_RGB888)
    frame.fill(QColor("#335566"))
    live.switch_page(1)
    page = live.scene_page
    page.snapshot = lambda: {"color": frame, "depth": frame}
    for scene in SCENES:
        live.resize(*size)
        page.scene_buttons[scene].click()
        for _ in range(8):
            app.processEvents()
            page.refresh()
        assert page.monitor_scroll.verticalScrollBar().maximum() == 0
        assert page.monitor_scroll.horizontalScrollBar().maximum() == 0
        for view in (page.color_view, page.depth_view):
            scale = min(view.width()/640, view.height()/480)
            area = 640*480*scale*scale
            # Moderate margins are intentional: keep the frame complete while
            # reserving more width for the central auxiliary views.
            assert area/(view.width()*view.height()) >= .8
        assert page.right_container.width() <= 340
        assert page.right_container.width()/page.monitor_scroll.widget().width() <= .31
        assert page.map_card.height()/page.monitor_scroll.widget().height() <= .34


@pytest.mark.parametrize("size", [(1200, 760), (1280, 800)])
def test_video_refresh_keeps_geometry_stable(live, app, size):
    live.resize(*size)
    live.switch_page(1)
    page = live.scene_page
    page.timer.stop()
    frame = QImage(640, 480, QImage.Format_RGB888)
    frame.fill(QColor("#335566"))
    sample = {"color": frame, "depth": frame, "status": "待机"}
    page.snapshot = lambda: sample
    for _ in range(8):
        page.refresh()
        app.processEvents()
    cards = (page.color_card, page.depth_card, *page.feature_cards, page.arm_card)
    widgets = (*cards, page.color_view, page.depth_view, page.right_container)
    initial = [widget.geometry().getRect() for widget in widgets]

    class Events(QObject):
        resized = 0
        layouts = 0

        def eventFilter(self, obj, event):
            if event.type() == QEvent.Resize:
                self.resized += 1
            if event.type() == QEvent.LayoutRequest:
                self.layouts += 1
            return False

    events = Events()
    for widget in widgets:
        widget.installEventFilter(events)
    for index in range(40):
        image = QImage(640, 480, QImage.Format_RGB888)
        image.fill(QColor(index, 80, 100))
        sample.update(color=image, depth=image)
        page.refresh()
        app.processEvents()
        assert [widget.geometry().getRect() for widget in widgets] == initial
    assert events.resized == 0
    assert events.layouts == 0
    # Missing frames and source format changes must not resize the page either.
    for image in (None, QImage(1280, 720, QImage.Format_RGB888), frame):
        sample.update(color=image, depth=image)
        page.refresh()
        for _ in range(3):
            app.processEvents()
        assert [widget.geometry().getRect() for widget in widgets] == initial
    assert page.color_view.testAttribute(Qt.WA_OpaquePaintEvent)
    assert page.depth_view.testAttribute(Qt.WA_OpaquePaintEvent)


@pytest.mark.parametrize("pixmap", [False, True])
@pytest.mark.parametrize("dpr", [1, 2])
def test_frame_paint_fills_target_even_with_hidpi_source(app, pixmap, dpr):
    source = QImage(640, 480, QImage.Format_RGB888)
    source.fill(QColor("#ff0000"))
    source.setDevicePixelRatio(dpr)
    view = ImageView()
    view.resize(400, 300)
    view.set_frame(QPixmap.fromImage(source) if pixmap else source)
    view.show()
    app.processEvents()
    rendered = view.grab().toImage()
    assert rendered.pixelColor(5, 5) == QColor("#ff0000")
    assert rendered.pixelColor(395, 295) == QColor("#ff0000")
    view.resize(800, 300)
    app.processEvents()
    rendered = view.grab().toImage()
    # All of the 4:3 frame is preserved, with proportional side margins.
    assert rendered.pixelColor(205, 5) == QColor("#ff0000")
    assert rendered.pixelColor(595, 295) == QColor("#ff0000")
    assert rendered.pixelColor(195, 150) != QColor("#ff0000")
    view.set_frame(None)
    assert view.image is None
    view.close()


def test_no_navigation_creation_until_requested_and_original_home_reused(live):
    assert live.pages.widget(0) is live.home_scroll
    assert any(l.text() == "交互" for l in live.bottom_nav._btns[0].findChildren(QLabel))
    assert any(l.text() == "巡检" for l in live.bottom_nav._btns[1].findChildren(QLabel))
    assert not hasattr(live, "navigation_page")
    live.switch_page(1)
    assert live.pages.currentWidget() is live.scene_page
    assert not hasattr(live, "navigation_page")
    assert live.scene_page.workspace.currentIndex() == 0


def test_real_navigation_is_preserved_and_hiding_does_not_cancel(live):
    live.switch_page(1)
    live.scene_page.navigation_button.click()
    nav = live.navigation_page
    assert live.navigation_scroll.widget() is nav
    assert nav.send_goal_button is not None
    assert nav.cancel_goal_button is not None
    assert nav.save_map_button is not None
    assert nav.emergency_stop_button is not None
    live.scene_page.navigation_button.click()
    assert nav.worker.commands == []
    assert not nav._active
    assert live.scene_page.workspace.currentIndex() == 0
    live.scene_page.navigation_button.click()
    assert live.navigation_page is nav
    assert nav._active


def test_scene_switch_waits_for_follow_to_release_camera(live, monkeypatch):
    monkeypatch.setattr(live.main_panel, "enter_safe_idle", lambda: False)
    live.scene_page.scene_buttons["power"].click()
    assert live.scene_page.scene == "campus"
    assert live.scene_page.scene_buttons["campus"].isChecked()
    assert "停止人体跟随" in live.scene_page.events.toPlainText()
    live.scene_page.navigation_button.click()
    assert not live.scene_page.navigation_button.isChecked()
    assert not hasattr(live, "navigation_page")


def test_read_routes_to_existing_controller_and_results(live, monkeypatch):
    calls = []
    monkeypatch.setattr(live.main_panel, "_on_refresh_scene", lambda: calls.append("read"))
    live.switch_page(1)
    live.scene_page.read_button.click()
    assert calls == ["read"]
    live.right_panel.analysis_widget.analysis_box.setPlainText("设备标识 A01")
    assert live.scene_page.analysis.toPlainText() == "设备标识 A01"
    live.main_panel.log_top.append("相机连接失败")
    assert "相机连接失败" in live.scene_page.events.toPlainText()


def test_follow_preview_respects_navigation_ownership(live, monkeypatch):
    calls = []
    monkeypatch.setattr(live, "_motion_start_allowed", lambda: False)
    monkeypatch.setattr(live.main_panel, "_select_mode", calls.append)
    live.scene_page.follow_button.click()
    assert calls == []
    monkeypatch.setattr(live, "_motion_start_allowed", lambda: True)
    live.scene_page.follow_button.click()
    assert calls == ["人体跟随"]


def test_global_emergency_works_without_opening_navigation(live):
    live.switch_page(1)
    live.scene_page.emergency_button.click()
    assert live.navigation_page.worker.commands == [("emergency_stop",)]
    assert not live.navigation_page._active
    assert not live.navigation_page._autostart_timer.isActive()
    assert live.scene_page.workspace.currentIndex() == 0


def test_camera_snapshot_expires_and_never_uses_go2_fallback(live, monkeypatch):
    depth = live.right_panel.depth_widget
    depth._running = True
    depth._color_frame_time = depth._depth_frame_time = time.monotonic()
    depth._buf_color_bgr = np.zeros((2, 3, 3), dtype=np.uint8)
    depth._buf_depth_w, depth._buf_depth_h = 3, 2
    depth._buf_depth_bytes = bytes(18)
    data = live._snapshot()
    assert data["color"].width() == data["depth"].width() == 3
    # A Go2 preview must never stand in for a missing D435i color frame.
    monkeypatch.setattr(live.main_panel.video_widget, "preview_frame", lambda: (QImage(3, 2, QImage.Format_RGB888), "Go2"))
    depth._color_frame_time = depth._depth_frame_time = time.monotonic()-3
    data = live._snapshot()
    assert data["color"] is None
    assert data["depth"] is None
    depth._running = False
