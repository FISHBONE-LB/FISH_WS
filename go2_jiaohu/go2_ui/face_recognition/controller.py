"""GUI-facing optional face service, independent of motion/vision controllers."""
import time

from PyQt5.QtCore import QObject, pyqtSignal

from .settings import FaceSettings
from .worker import FaceWorker


class FaceController(QObject):
    state_changed = pyqtSignal(str, str)
    gallery_loaded = pyqtSignal(object)

    def __init__(self, parent=None, settings=None, worker_factory=FaceWorker):
        super().__init__(parent)
        self.settings = settings
        self.worker_factory = worker_factory
        self.enabled = False
        self.state, self.message = "off", "人脸识别未开启"
        self._worker = None
        self._generation = 0
        self._last_sequence = None
        self._input_available = False
        self._input_cutoff = 0
        self._display = None

    def _state(self, state, message):
        self.state, self.message = state, message
        self.state_changed.emit(state, message)

    def start(self):
        if self.enabled:
            return
        try:
            self.settings = self.settings or FaceSettings.load()
        except ValueError as error:
            self._state("error", str(error))
            return
        self.enabled = True
        self._generation += 1
        self._display = self._last_sequence = None
        self._input_available = False
        self._state("loading", "正在加载本地人脸模型与人脸库…")
        if self._worker is None:
            self._launch()

    def _launch(self):
        generation = self._generation
        worker = self._worker = self.worker_factory(self.settings, self)
        worker.ready.connect(lambda info: self._ready(generation, info))
        worker.result_ready.connect(lambda result: self._result(generation, result))
        worker.failed.connect(lambda message: self._error(generation, message))
        worker.finished.connect(lambda: self._finished(worker))
        worker.start()

    def _ready(self, generation, info):
        if generation != self._generation or not self.enabled:
            return
        message = (f'人脸识别已开启 · 人脸库 {info["people"]} 人 / {info["photos"]} 张照片'
                   if info["people"] else "人脸识别已开启 · 人脸库为空，未录入人员显示为陌生人")
        self._state("running", message)
        self.gallery_loaded.emit(info)

    def _result(self, generation, result):
        if (generation != self._generation or not self.enabled or self.state != "running"
                or not self._input_available or result.captured_at < self._input_cutoff):
            return
        if time.monotonic()-result.captured_at > 1.5:
            return
        from .presentation import present
        self._display = present(result)

    def _error(self, generation, message):
        if generation != self._generation or not self.enabled:
            return
        self.enabled = False
        self._generation += 1
        self._display = None
        self._state("error", message)

    def _finished(self, worker):
        if self._worker is worker:
            self._worker = None
        worker.deleteLater()
        # A quick off/on waits for the previous job to exit, then starts fresh.
        if self.enabled and self.state == "loading":
            self._launch()

    def stop(self):
        if not self.enabled and self.state == "off":
            return
        self.enabled = False
        self._generation += 1
        self._display = self._last_sequence = None
        self._input_available = False
        if self._worker is not None:
            self._worker.request_stop()
        self._state("off", "人脸识别已关闭，恢复正常彩色画面")

    def submit(self, sequence, captured_at, frame):
        if not self.enabled or self._worker is None or self.state != "running":
            return
        if frame is None:
            if self._input_available:
                self._input_cutoff = time.monotonic()
            self._input_available = False
            self._display = None
            self._last_sequence = None
            self._worker.discard_pending()
            return
        if sequence == self._last_sequence or time.monotonic()-captured_at > 1.5:
            return
        self._last_sequence = sequence
        self._input_available = True
        self._worker.submit(sequence, captured_at, frame)

    def snapshot(self):
        display = self._display
        if display is not None and time.monotonic()-display.captured_at > 1.5:
            display = None
        return {"enabled": self.enabled, "state": self.state, "message": self.message, "display": display}

    def shutdown(self, timeout_ms=3000):
        self.stop()
        return self._worker is None or self._worker.wait(timeout_ms)
