"""Inspection lock-to-follow tests with fake cameras/SDK only."""
from dataclasses import replace
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PyQt5.QtCore import Qt, QPoint
from PyQt5.QtGui import QImage
from PyQt5.QtTest import QTest

from go2_ui.scene_preview.locked_follow import LockedPeople, LockedFollowSession
from go2_ui.scene_preview.scene_page import ImageView
from tests.test_person_follow import scene, project, BOX, measurement
from tests.test_person_follow_ui import wait_until
from tests.test_scene_ui import app, live


def components():
    events = []
    camera = SimpleNamespace(start=lambda: events.append('color start'), snapshot=lambda: scene(2.),
                             close=lambda: events.append('color stop'))
    people = SimpleNamespace(detect=Mock(return_value=[BOX]), close=lambda: events.append('detector close'))
    controller = SimpleNamespace(active=False, cancel=Mock(), start=Mock())
    def factory(snapshot, update, **kwargs):
        controller.snapshot, controller.update = snapshot, update
        controller.people = kwargs['people']
        def start(**kwargs):
            controller.active = True
            return True
        controller.start.side_effect = start
        return controller
    return SimpleNamespace(camera=camera, people=people, controller=controller, factory=factory, events=events)


@pytest.fixture
def locked_session(app):
    f = components()
    f.depth = SimpleNamespace(pause_capture=lambda: f.events.append('RGB stop'),
        resume_capture=lambda: f.events.append('RGB resume'),
        get_latest_color_sample=lambda: (1, scene().color), show_external_snapshot=Mock())
    f.session = LockedFollowSession(f.depth, camera_factory=lambda: f.camera, people=f.people,
                                    controller_factory=f.factory, project=project)
    yield f
    f.controller.active = False
    f.session.close(restore_camera=False)
    wait_until(lambda: not f.session.active)
    f.session.deleteLater()


def test_preview_is_color_with_target_crop_and_no_motion(locked_session):
    f = locked_session
    assert f.session.open()
    wait_until(lambda: f.session.tracking_snapshot()['ready'])
    assert f.events[:2] == ['RGB stop', 'color start']
    f.controller.start.assert_not_called()
    data = f.session.tracking_snapshot()
    assert data['color_view'] and not data['locked']
    assert data['crop'] is not None and data['crop'].shape[1] < 320
    assert '彩色' in f.session._status or '锁定' in f.session._status


def test_only_explicit_lock_starts_motion_and_unlock_waits_for_stop(locked_session):
    f = locked_session
    f.session.open()
    assert not f.session.lock_target()
    wait_until(lambda: f.session.tracking_snapshot()['ready'])
    assert f.session.lock_target()
    f.controller.start.assert_called_once_with(stand_off=1.5, max_speed=.35, duration=120.)
    assert f.session._locked_people.locked
    f.session.stop_motion()
    assert f.controller.cancel.called and f.session.tracking_snapshot()['stopping']
    assert f.session._locked_people.locked  # Never expose other people until the motor thread exits.
    f.controller.active = False
    wait_until(lambda: not f.session._locked_people.locked)
    assert not f.session.tracking_snapshot()['locked']
    assert f.session.active


def test_lock_rejects_stale_invalid_depth_and_overlapping_people(locked_session):
    f = locked_session
    f.session.open()
    wait_until(lambda: f.session.tracking_snapshot()['ready'])
    f.session._candidate_sample = replace(scene(), captured_monotonic=time.monotonic()-1)
    assert not f.session.lock_target()
    sample = scene(); sample.depth_mm[:] = 0
    f.session._candidate_sample = sample
    assert not f.session.lock_target()
    f.session._candidate_sample = scene()
    f.session._last_result = (f.session._candidate_sample, [BOX, (.36, .1, .66, .9)], None, '')
    assert not f.session.lock_target()
    f.controller.start.assert_not_called()


def test_invalid_click_does_not_authorize_default_target(locked_session):
    f = locked_session
    f.session.open()
    wait_until(lambda: f.session.tracking_snapshot()['ready'])
    assert not f.session.select_target(.05, .05)
    assert f.session._choose(scene(), [BOX]) is None
    assert not f.session.lock_target()
    f.controller.start.assert_not_called()
    assert f.session.select_target(.5, .5)
    assert f.session.lock_target()


def test_click_can_lock_a_specific_person_in_a_multi_person_frame(locked_session):
    f = locked_session
    left = (.07, .1, .34, .9)
    def multiple():
        sample = scene(2.)
        sample.depth_mm[30:160, 40:60] = 2000
        sample.depth_mm[30:160, 90:110] = 2000
        return sample
    f.camera.snapshot = multiple
    f.people.detect.return_value = [BOX, left]
    f.session.open()
    wait_until(lambda: f.session.tracking_snapshot()['ready'])
    assert f.session._candidate == BOX
    assert f.session.select_target(.20, .50)
    assert f.session._candidate == left
    assert f.session.lock_target()
    sample = f.session._camera.snapshot()
    assert f.controller.people.detect(sample.color) == [left]


def test_lock_filter_does_not_select_another_person_after_target_loss():
    underlying = SimpleNamespace(detect=Mock(return_value=[BOX]), close=Mock())
    people = LockedPeople(underlying, project)
    first = scene(2.)
    people.remember(first)
    assert people.detect(first.color) == [BOX]
    people.lock_to(first, BOX)
    next_frame = replace(scene(2.), captured_monotonic=first.captured_monotonic+.1)
    people.remember(next_frame)
    other = (.70, .1, .99, .9)
    underlying.detect.return_value = [other]
    assert people.detect(next_frame.color) == []
    underlying.detect.return_value = [BOX, other]
    assert people.detect(next_frame.color) == [BOX]
    # An unremembered/expired frame must never authorize a target.
    assert people.detect(scene().color) == []
    later = replace(scene(), captured_monotonic=first.captured_monotonic+1.5)
    people.remember(later)
    assert people.detect(later.color) == []
    people.unlock()
    assert people.detect(later.color) == [BOX, other]


def test_failed_lock_and_close_during_loading_cannot_start_motion(locked_session):
    import threading
    f = locked_session
    entered, release = threading.Event(), threading.Event()
    def detect(_):
        entered.set(); release.wait(2)
        return [BOX]
    f.people.detect.side_effect = detect
    f.session.open()
    wait_until(entered.is_set)
    f.session.close(restore_camera=False)
    assert not f.session.lock_target()
    release.set()
    wait_until(lambda: not f.session.active)
    f.controller.start.assert_not_called()


def test_image_click_accounts_for_letterboxing(app):
    view = ImageView()
    view.resize(800, 300)
    image = QImage(640, 480, QImage.Format_RGB888); image.fill(Qt.black)
    view.set_frame(image)
    seen = []
    view.image_clicked.connect(lambda u, v: seen.append((u, v)))
    view.show(); app.processEvents()
    QTest.mouseClick(view, Qt.LeftButton, pos=QPoint(100, 150))  # Left margin.
    assert not seen
    QTest.mouseClick(view, Qt.LeftButton, pos=QPoint(400, 150))
    assert seen == [(pytest.approx(.5), pytest.approx(.5))]
    view.close()


@pytest.fixture
def inspection(live, monkeypatch):
    from go2_ui.scene_preview import locked_follow
    from go2_ui.ui import main_control_panel
    f = components()
    sessions = []
    def factory(depth, parent):
        session = LockedFollowSession(depth, parent, camera_factory=lambda: f.camera,
            people=f.people, controller_factory=f.factory, project=project)
        sessions.append(session)
        return session
    monkeypatch.setattr(locked_follow, 'LockedFollowSession', factory)
    monkeypatch.setattr(main_control_panel, '_DEPLOY_MODE', True)
    monkeypatch.setattr(live, '_motion_start_allowed', lambda: True)
    monkeypatch.setattr(live.right_panel.depth_widget, 'get_latest_color_sample', lambda: (1, scene().color))
    live.switch_page(1)
    f.window, f.page, f.sessions = live, live.scene_page, sessions
    yield f
    f.controller.active = False
    for session in sessions:
        if session.active:
            session.close(restore_camera=False)
            wait_until(lambda: not session.active)


def test_actual_inspection_buttons_lock_and_close_without_reopening_legacy_controls(inspection, app):
    f = inspection
    page = f.page
    assert all(btn.isHidden() for btn in (page.follow_button, page.follow_start, page.follow_stop, page.exit_button))
    assert page.tracking_button.isVisible() and page.lock_button.isVisible()
    page.tracking_button.click()
    session = f.sessions[0]
    wait_until(lambda: session.tracking_snapshot()['ready'])
    page.refresh()
    f.controller.start.assert_not_called()
    assert page.lock_button.isEnabled() and page.tracking_button.text() == '关闭跟踪'
    assert page.feature_views[1].image is not None
    assert page.color_card.title.text() == '目标跟踪 · 彩色画面'
    page.lock_button.click()
    assert session.motion_active
    f.controller.start.assert_called_once()
    page.refresh()
    assert page.lock_button.text() == '解除锁定'
    page.lock_button.click()
    assert f.controller.cancel.called
    assert page.lock_button.text() == '停止中'
    f.controller.active = False
    wait_until(lambda: not session._locked_people.locked)
    page.refresh()
    assert page.lock_button.text() == '锁定'
    page.tracking_button.click()
    wait_until(lambda: f.window.main_panel._follow_session is None)
    page.refresh()
    assert page.tracking_button.text() == '开启跟踪'
    assert page.feature_views[1].image is None
    assert page.color_card.title.text() == '深度相机 · 彩色画面'
    assert getattr(f.window.main_panel, '_follow_session_factory', None) is None


def test_existing_navigation_guard_blocks_inspection_tracking(inspection, monkeypatch):
    f = inspection
    monkeypatch.setattr(f.window, '_motion_start_allowed', lambda: False)
    f.page.tracking_button.click()
    assert not f.sessions
    assert '占用控制权' in f.page.events.toPlainText()


def test_tracking_does_not_require_face_recognition_or_enrollment(inspection):
    from tests.test_face_recognition import StubWorker
    f = inspection
    service = f.window._face_recognition
    service.worker_factory = StubWorker
    f.page.face_button.click()
    assert service.enabled
    f.page.tracking_button.click()
    assert not service.enabled
    session = f.sessions[0]
    wait_until(lambda: session.tracking_snapshot()['ready'])
    f.page.refresh(); f.page.lock_button.click()
    assert session.motion_active  # No gallery, identity or familiarity condition.


def test_locked_target_loss_does_not_automatically_restart(inspection):
    f = inspection
    f.page.tracking_button.click()
    session = f.sessions[0]
    wait_until(lambda: session.tracking_snapshot()['ready'])
    f.page.refresh(); f.page.lock_button.click()
    f.controller.update('人物持续丢失，已停止', stopped=True)
    f.controller.active = False
    wait_until(lambda: not session._locked_people.locked)
    QTest.qWait(120)
    assert f.controller.start.call_count == 1
    assert not session.motion_active


def test_scene_switch_waits_for_locked_motion_and_camera_release(inspection):
    f = inspection
    f.page.tracking_button.click()
    session = f.sessions[0]
    wait_until(lambda: session.tracking_snapshot()['ready'])
    f.page.refresh(); f.page.lock_button.click()
    f.page.scene_buttons['power'].click()
    assert f.page.scene == 'campus' and session.closing
    assert 'color stop' not in f.events
    f.controller.active = False
    wait_until(lambda: f.window.main_panel._follow_session is None)
    f.page.scene_buttons['power'].click()
    assert f.page.scene == 'power' and not f.page.tracking_button.isVisible()
