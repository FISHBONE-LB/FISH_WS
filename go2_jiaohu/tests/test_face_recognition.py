"""Real local inference plus lifecycle tests; no camera, ROS or robot commands."""
from dataclasses import replace
from pathlib import Path
import shutil
import threading
import time

import numpy as np
import pytest
from PyQt5.QtCore import QObject, pyqtSignal
from PyQt5.QtTest import QTest

from go2_ui.face_recognition.controller import FaceController
from go2_ui.face_recognition.engine import (
    FaceEngine, FaceMatch, FaceResult, GalleryEntry, best_match, crop_face, normalize, read_photo,
)
from go2_ui.face_recognition.presentation import to_image
from go2_ui.face_recognition.settings import FaceSettings, MODELS
from go2_ui.face_recognition.worker import FaceWorker
from tests.test_scene_ui import app, live


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT/"go2_jiaohu/go2_ui/resources/images"
HAVE_MODELS = all((FaceSettings().model_dir/name).is_file() for name in MODELS)


def wait_for(app, predicate, seconds=5):
    deadline = time.monotonic()+seconds
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        QTest.qWait(10)
    assert predicate(), "Timed out waiting for the local face pipeline"


class StubWorker(QObject):
    ready = pyqtSignal(object)
    result_ready = pyqtSignal(object)
    failed = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.samples = []
        self.stopped = self.discarded = False

    def start(self):
        self.ready.emit({"people": 0, "photos": 0, "skipped": []})

    def submit(self, *sample):
        self.samples.append(sample)

    def discard_pending(self):
        self.discarded = True

    def request_stop(self):
        self.stopped = True

    def wait(self, _timeout):
        return True


def observation(frame=None, known=False, captured_at=None, sequence=1):
    frame = np.zeros((100, 120, 3), np.uint8) if frame is None else frame
    return FaceResult(sequence, time.monotonic() if captured_at is None else captured_at, frame,
                      [FaceMatch((20, 20, 40, 40), "测试人员" if known else None, .8 if known else .1)],
                      np.full((40, 40, 3), 180 if known else 90, np.uint8),
                      "测试人员" if known else None, .02)


def test_matching_is_open_set_and_requires_identity_separation():
    a = GalleryEntry("甲", normalize([1, 0, 0]), None)
    same_person = GalleryEntry("甲", normalize([.99, .01, 0]), None)
    b = GalleryEntry("乙", normalize([0, 1, 0]), None)
    query = normalize([1, 0, 0])
    assert best_match(query, [a, same_person, b], .363, .05)[0].name == "甲"
    assert best_match(normalize([0, 0, 1]), [a, b], .363, .05)[0] is None
    lookalike = GalleryEntry("乙", normalize([.999, .001, 0]), None)
    assert best_match(query, [a, lookalike], .363, .05)[0] is None
    assert best_match(query, [], .363, .05) == (None, 0.0)


@pytest.mark.parametrize("value", [[0, 0], [float("nan"), 1], [float("inf"), 1]])
def test_invalid_embeddings_cannot_match(value):
    with pytest.raises(ValueError):
        normalize(value)


def test_unknown_crop_is_clamped_and_owns_its_pixels():
    frame = np.full((80, 100, 3), 90, np.uint8)
    crop = crop_face(frame, (-5, -10, 50, 50))
    assert crop.size and crop.shape[0] <= 80 and crop.shape[1] <= 100
    crop[:] = 0
    assert np.all(frame == 90)
    assert crop_face(frame, (200, 200, 10, 10)) is None


def test_controller_is_opt_in_and_drops_results_after_stop(app):
    service = FaceController(settings=FaceSettings(), worker_factory=StubWorker)
    assert service._worker is None and not service.enabled
    service.start()
    worker = service._worker
    result = observation(known=True)
    service.submit(1, result.captured_at, result.frame)
    worker.result_ready.emit(result)
    assert service.snapshot()["display"].label == "测试人员"
    assert np.all(result.frame == 0)  # Overlay never modifies the source buffer.
    service.stop()
    worker.result_ready.emit(result)
    worker.failed.emit("late error")
    assert service.state == "off" and service.snapshot()["display"] is None
    assert worker.stopped and not service.enabled


def test_quick_restart_waits_for_old_worker_and_rejects_old_generation(app):
    service = FaceController(settings=FaceSettings(), worker_factory=StubWorker)
    service.start()
    old = service._worker
    service.stop()
    service.start()
    assert service._worker is old and service.state == "loading"
    old.result_ready.emit(observation())
    old.failed.emit("old failure")
    assert service.state == "loading" and service.snapshot()["display"] is None
    old.finished.emit()
    assert service._worker is not old and service.state == "running"
    service.shutdown()


def test_no_stale_or_disconnected_camera_results_reappear(app):
    service = FaceController(settings=FaceSettings(), worker_factory=StubWorker)
    service.start()
    worker = service._worker
    result = observation()
    service.submit(1, result.captured_at, result.frame)
    service.submit(1, result.captured_at, result.frame)
    assert len(worker.samples) == 1
    worker.result_ready.emit(result)
    assert service.snapshot()["display"].label == "陌生人"
    service.submit(2, time.monotonic(), None)
    worker.result_ready.emit(result)
    assert service.snapshot()["display"] is None and worker.discarded
    service.submit(3, time.monotonic(), result.frame)
    worker.result_ready.emit(result)  # Captured before the disconnect.
    assert service.snapshot()["display"] is None
    stale = observation(captured_at=time.monotonic()-3)
    worker.result_ready.emit(stale)
    assert service.snapshot()["display"] is None
    service.shutdown()


def test_missing_models_fail_without_starting_any_camera(app, tmp_path):
    service = FaceController(settings=replace(FaceSettings(), model_dir=tmp_path))
    service.start()
    wait_for(app, lambda: service.state == "error")
    assert not service.enabled and "模型" in service.message
    assert service.shutdown()


def test_worker_drops_queued_old_frames_and_stops_cooperatively(app):
    started, release = threading.Event(), threading.Event()
    seen = []
    class Engine:
        gallery, skipped = [], []
        def __init__(self, settings):
            pass
        def load_gallery(self, cancelled):
            pass
        def process(self, sequence, captured_at, frame):
            seen.append(sequence)
            if sequence == 1:
                started.set()
                assert release.wait(3)
            return observation(sequence=sequence)
    worker = FaceWorker(replace(FaceSettings(), fps=15), engine_factory=Engine)
    worker.start()
    frame = np.zeros((100, 120, 3), np.uint8)
    try:
        worker.submit(1, time.monotonic(), frame)
        wait_for(app, started.is_set)
        for sequence in [2, 3, 4]:
            worker.submit(sequence, time.monotonic(), frame)
        release.set()
        wait_for(app, lambda: len(seen) == 2)
        assert seen == [1, 4]
    finally:
        release.set()
        worker.request_stop()
        assert worker.wait(3000)


@pytest.mark.parametrize("action", ["power", "interaction", "navigation", "follow", "stop", "emergency"])
def test_face_stops_without_replacing_existing_actions(live, monkeypatch, action):
    live.switch_page(1)
    page, service = live.scene_page, live._face_recognition
    service.worker_factory = StubWorker
    calls = []
    monkeypatch.setattr(live.main_panel, "_select_mode", calls.append)
    monkeypatch.setattr(live, "_motion_start_allowed", lambda: True)
    page.face_button.click()
    assert service.enabled and page.face_button.text() == "关闭人脸识别"
    if action == "power":
        page.scene_buttons["power"].click()
        assert not page.face_button.isVisible()
        assert page.feature_cards[0].title.text() == "设备检测画面"
    elif action == "interaction":
        live.switch_page(0)
    elif action == "navigation":
        page.navigation_button.click()
        assert page.workspace.currentIndex() == 1
    elif action == "follow":
        page.follow_button.click()
        assert calls == ["人体跟随"]
    elif action == "emergency":
        page.emergency_button.click()
        assert live.navigation_page.worker.commands == [("emergency_stop",)]
    else:
        page.exit_button.click()
    assert not service.enabled and service.snapshot()["display"] is None


@pytest.mark.skipif(not HAVE_MODELS, reason="Install pinned OpenCV face models for real inference")
def test_real_models_enroll_known_face_and_reject_different_face(tmp_path):
    person = tmp_path/"测试人员"
    person.mkdir()
    shutil.copyfile(ASSETS/"face_recognition_recording.png", person/"正面.png")
    (person/"损坏.jpg").write_bytes(b"not a photograph")
    engine = FaceEngine(replace(FaceSettings(), database_dir=tmp_path))
    engine.load_gallery()
    assert len(engine.gallery) == 1 and len(engine.skipped) == 1
    known_image = read_photo(ASSETS/"face_recognition_recording.png")
    known = engine.process(1, time.monotonic(), known_image)
    assert len(known.faces) == 1 and known.faces[0].name == "测试人员"
    assert np.array_equal(known.photo, engine.gallery[0].photo)
    unknown_image = read_photo(ASSETS/"face_recognition_recording_v2.png")
    unknown = engine.process(2, time.monotonic(), unknown_image)
    assert len(unknown.faces) == 1 and unknown.faces[0].name is None
    assert unknown.photo is not None and unknown.photo.shape[0] < unknown_image.shape[0]
    engine.gallery.clear()
    assert engine.process(3, time.monotonic(), known_image).faces[0].name is None
    blank = np.zeros((480, 640, 3), np.uint8)
    empty = engine.process(4, time.monotonic(), blank)
    assert not empty.faces and empty.photo is None


@pytest.mark.skipif(not HAVE_MODELS, reason="Install pinned OpenCV face models for real inference")
def test_real_button_known_unknown_and_restore_original_camera(live, app, tmp_path):
    """Use actual models and UI controls, with published test camera buffers."""
    person = tmp_path/"测试人员"
    person.mkdir()
    shutil.copyfile(ASSETS/"face_recognition_recording.png", person/"正面.png")
    service = live._face_recognition
    service.settings = replace(FaceSettings(), database_dir=tmp_path)
    live.resize(1440, 900)
    live.switch_page(1)
    page = live.scene_page
    camera = live.right_panel.depth_widget
    sequence = 0
    def publish(filename):
        nonlocal sequence
        sequence += 1
        frame = read_photo(ASSETS/filename)
        camera._running = True
        with camera._buf_lock:
            camera._buf_color_bgr = frame
            camera._color_frame_count = sequence
            camera._color_frame_time = time.monotonic()
        page.refresh()
        return frame
    folder = ROOT/"reports/face_recognition"
    folder.mkdir(parents=True, exist_ok=True)
    known_frame = publish("face_recognition_recording.png")
    original = known_frame.copy()
    page.face_button.click()
    wait_for(app, lambda: service.state == "running")
    publish("face_recognition_recording.png")
    wait_for(app, lambda: service.snapshot()["display"] is not None)
    page.refresh()
    assert page.feature_cards[0].badge.text() == "已识别"
    assert page.face_result.text() == "测试人员"
    assert page.feature_views[0].image is not None
    assert page.color_view.image != to_image(known_frame)  # Actual overlay drawn.
    assert np.array_equal(known_frame, original)
    app.processEvents()
    live.grab().save(str(folder/"known_local_inference.png"))
    frame = publish("face_recognition_recording_v2.png")
    wait_for(app, lambda: service.snapshot()["display"] is not None and
             service.snapshot()["display"].badge == "陌生人")
    page.refresh()
    assert page.face_result.text() == "陌生人"
    assert page.feature_cards[0].badge.text() == "陌生人"
    assert page.feature_views[0].image.width() < frame.shape[1]
    app.processEvents()
    live.grab().save(str(folder/"unknown_local_inference.png"))
    page.face_button.click()
    assert not service.enabled and page.face_button.text() == "开启人脸识别"
    assert page.feature_views[0].image is None
    assert page.color_view.image == to_image(frame)
    assert service.shutdown()
