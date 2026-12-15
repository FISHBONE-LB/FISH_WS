"""Latest-frame worker: bounded queue, lazy models and cooperative stop."""
import threading
import time

from PyQt5.QtCore import QThread, pyqtSignal


class FaceWorker(QThread):
    ready = pyqtSignal(object)
    result_ready = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, settings, parent=None, engine_factory=None):
        super().__init__(parent)
        self.settings = settings
        self.engine_factory = engine_factory
        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._pending = None

    def submit(self, sequence, captured_at, frame):
        with self._condition:
            if not self._stop_event.is_set():
                self._pending = (sequence, captured_at, frame)
                self._condition.notify()

    def discard_pending(self):
        with self._condition:
            self._pending = None

    def request_stop(self):
        self._stop_event.set()
        with self._condition:
            self._pending = None
            self._condition.notify()

    def run(self):
        try:
            factory = self.engine_factory
            if factory is None:
                from .engine import FaceEngine
                factory = FaceEngine
            if self._stop_event.is_set():
                return
            engine = factory(self.settings)
            engine.load_gallery(self._stop_event.is_set)
            if self._stop_event.is_set():
                return
            self.ready.emit({"people": len({entry.name for entry in engine.gallery}),
                             "photos": len(engine.gallery), "skipped": engine.skipped})
            while not self._stop_event.is_set():
                with self._condition:
                    self._condition.wait_for(lambda: self._pending is not None or self._stop_event.is_set())
                    if self._stop_event.is_set():
                        break
                    sample, self._pending = self._pending, None
                started = time.monotonic()
                result = engine.process(*sample)
                if not self._stop_event.is_set():
                    self.result_ready.emit(result)
                self._stop_event.wait(max(0, 1/self.settings.fps-(time.monotonic()-started)))
        except Exception as error:
            if not self._stop_event.is_set():
                message = str(error).splitlines()[0][:220] or type(error).__name__
                self.failed.emit("人脸识别失败："+message)
