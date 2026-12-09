"""Lazy embedded geographic map, isolated from camera/navigation controllers."""
import json
from pathlib import Path

from PyQt5.QtCore import QCoreApplication, Qt, QTimer, QUrl, pyqtSignal
from PyQt5.QtWidgets import QApplication, QLabel, QPushButton, QSizePolicy, QStackedLayout, QVBoxLayout, QWidget

from .local_server import MapServer
from .settings import MapSettings


if QCoreApplication.instance() is None:
    QCoreApplication.setAttribute(Qt.AA_ShareOpenGLContexts)


def webengine_types():
    import PyQt5
    # Optional project-local Ubuntu bindings use the already-installed system
    # Qt libraries; no sudo or global Python package replacement is needed.
    bindings = Path(__file__).resolve().parents[3]/"third_party/qtwebengine_python/usr/lib/python3/dist-packages/PyQt5"
    if bindings.is_dir() and str(bindings) not in PyQt5.__path__:
        PyQt5.__path__.append(str(bindings))
    from PyQt5.QtWebEngineWidgets import QWebEnginePage, QWebEngineProfile, QWebEngineView
    return QWebEnginePage, QWebEngineProfile, QWebEngineView


class SatelliteMapWidget(QWidget):
    status_changed = pyqtSignal(str, str)

    def __init__(self, online=False, parent=None, settings=None):
        super().__init__(parent)
        self.setMinimumHeight(100)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._online = online
        self._settings = settings
        self._server = self._view = self._profile = None
        self._started = False
        self._closing = False
        self._state = "preview" if not online else "waiting"
        self._message = "地图预览未联网" if not online else "等待加载高德卫星图"
        self.stack = QStackedLayout(self)
        self.stack.setContentsMargins(0, 0, 0, 0)
        self.placeholder = QWidget()
        layout = QVBoxLayout(self.placeholder)
        layout.setContentsMargins(6, 6, 6, 6)
        self.notice = QLabel("高德卫星地图\n"+self._message)
        self.notice.setAlignment(Qt.AlignCenter)
        self.notice.setWordWrap(True)
        self.notice.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        layout.addWidget(self.notice, 1)
        self.retry = QPushButton("重试加载地图")
        self.retry.clicked.connect(self._reload)
        self.retry.hide()
        layout.addWidget(self.retry)
        self.stack.addWidget(self.placeholder)
        self.timeout = QTimer(self)
        self.timeout.setSingleShot(True)
        self.timeout.setInterval(30000)
        self.timeout.timeout.connect(lambda: self._failure("地图加载超时，请检查网络或高德Key权限"))

    def showEvent(self, event):
        super().showEvent(event)
        if self._online and not self._started:
            self._started = True
            QTimer.singleShot(0, self._start)

    def _status(self, state, message):
        if self._settings is not None:
            for secret in (self._settings.key, self._settings.security_code):
                if secret:
                    message = message.replace(secret, "[已隐藏]")
        self._state, self._message = state, message
        self.status_changed.emit(state, message)

    def _failure(self, message):
        if self._closing:
            return
        self.timeout.stop()
        self._status("error", message)
        self.notice.setText(self._message)
        self.retry.setVisible(self._online)
        self.stack.setCurrentWidget(self.placeholder)

    def _start(self):
        if self._closing:
            return
        if not self.isVisible() or not self._online:
            self._started = False
            return
        try:
            self._settings = self._settings or MapSettings.load()
            if not self._settings.key or not self._settings.security_code:
                self._failure("未配置高德地图Key，请检查本机 .env.amap")
                return
            Page, Profile, View = webengine_types()
        except ImportError:
            self._failure("缺少地图组件，请安装 python3-pyqt5.qtwebengine 或配置项目本地绑定")
            return
        except ValueError as error:
            self._failure(str(error))
            return
        try:
            if self._view is None:
                class QuietPage(Page):
                    def javaScriptConsoleMessage(self, *_args):
                        pass  # A provider console message may contain a Key URL.

                self._view = View(self)
                self._profile = Profile(self)
                self._profile.setHttpCacheType(Profile.MemoryHttpCache)
                self._profile.setPersistentCookiesPolicy(Profile.NoPersistentCookies)
                self._view.setPage(QuietPage(self._profile, self._view))
                self._view.setMinimumSize(0, 0)
                self._view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
                self._view.setContextMenuPolicy(Qt.NoContextMenu)
                self._view.titleChanged.connect(self._title_changed)
                self._view.loadFinished.connect(self._loaded)
                self.stack.addWidget(self._view)
            if self._server is None:
                self._server = MapServer(self._settings)
                self._server.start()
                server = self._server
                self.destroyed.connect(lambda: server.stop())
                QApplication.instance().aboutToQuit.connect(self.shutdown)
            self.retry.hide()
            self._status("loading", "正在加载高德卫星图…")
            self.stack.setCurrentWidget(self._view)
            self.timeout.start()
            self._view.setUrl(QUrl(self._server.url))
        except Exception:
            self._failure("地图组件启动失败，请检查网络与地图运行环境")

    def _title_changed(self, title):
        if self._closing or not title.startswith("AMAP_STATUS:"):
            return
        try:
            data = json.loads(title[len("AMAP_STATUS:"):])
            state, message = data["state"], str(data["message"])[:300]
            if state not in ("loading", "locating", "ready", "error"):
                return
        except (ValueError, KeyError, TypeError):
            return
        if state == "error":
            self._failure(message)
        else:
            if state == "ready":
                self.timeout.stop()
            self._status(state, message)

    def _loaded(self, success):
        if not success:
            self._failure("地图页面加载失败，请检查网络后重试")

    def _reload(self):
        if self._online:
            self._start()

    def shutdown(self):
        if self._closing:
            return
        self._closing = True
        self.timeout.stop()
        # Qt requires every WebEnginePage to die before its profile.
        from PyQt5 import sip
        if self._view is not None:
            self._view.stop()
            sip.delete(self._view)
            self._view = None
        if self._profile is not None:
            sip.delete(self._profile)
            self._profile = None
        if self._server is not None:
            self._server.stop()
