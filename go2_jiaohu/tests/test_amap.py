"""AMap configuration, credential isolation and offline lifecycle checks."""
import json
import os
from urllib.parse import parse_qs, urlsplit

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import sip
from PyQt5.QtCore import QObject
from PyQt5.QtWidgets import QApplication, QWidget

from go2_ui.maps.local_server import page_html, proxy_url
from go2_ui.maps.settings import MapSettings, parse_center
from go2_ui.maps.widget import SatelliteMapWidget


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def test_private_settings_and_environment_precedence(tmp_path):
    path = tmp_path/"map.env"
    path.write_text('AMAP_JS_KEY=file-key\nAMAP_SECURITY_CODE=file-secret\n'
                    'AMAP_CENTER=108.9189,34.2338\nAMAP_ZOOM=16\n'
                    'AMAP_LOCATION_LABEL=北校区\n')
    settings = MapSettings.load(path, {"AMAP_JS_KEY": "", "AMAP_SECURITY_CODE": ""})
    assert settings.key == "file-key" and settings.security_code == "file-secret"
    assert settings.center == (108.9189, 34.2338)
    assert settings.zoom == 16 and settings.location_label == "北校区"
    assert "file-key" not in repr(settings) and "file-secret" not in repr(settings)
    override = MapSettings.load(path, {"AMAP_JS_KEY": "env-key", "AMAP_CENTER": "", "AMAP_ZOOM": "22"})
    assert override.key == "env-key" and override.center is None and override.zoom == 18


@pytest.mark.parametrize("center", ["1", "181,20", "108,86", "nan,20", "1,2,3", "text,20"])
def test_invalid_coordinates_are_rejected(center):
    with pytest.raises(ValueError, match="AMAP_CENTER"):
        parse_center(center)


def test_rendered_page_has_no_security_code_or_executable_config_markup():
    settings = MapSettings("public-key", "private-security-code", (108.9189, 34.2338), 16,
                           "</script><script>alert(1)</script>")
    html = page_html(settings).decode()
    assert "public-key" in html and "private-security-code" not in html
    assert "</script><script>alert" not in html
    assert "__MAP_CONFIG__" not in html
    assert "TileLayer.Satellite" in html and "TileLayer.RoadNet" in html
    assert "location.origin+'/_AMapService'" in html
    assert "getCurrentPosition" not in html  # No GPS/device location request.
    config = json.loads(html.split("const config=", 1)[1].split(";\n", 1)[0])
    assert config["center"] == [108.9189, 34.2338]
    assert config["locationLabel"] == settings.location_label


def test_proxy_uses_fixed_hosts_and_overwrites_browser_security_code():
    url = proxy_url("/_AMapService/v3/ip?key=public&jscode=forged&JSCODE=other", "private")
    parsed = urlsplit(url)
    assert parsed.scheme == "https" and parsed.netloc == "restapi.amap.com"
    assert parse_qs(parsed.query) == {"key": ["public"], "jscode": ["private"]}
    assert urlsplit(proxy_url("/_AMapService/v4/map/styles?id=1", "private")).netloc == "webapi.amap.com"


@pytest.mark.parametrize("path", ["/other", "/_AMapService/", "/_AMapService/../secret",
                                 "/_AMapService/%2e%2e/secret", "/_AMapService//evil.test/x",
                                 "/_AMapService/a\\secret"])
def test_proxy_rejects_traversal_and_foreign_targets(path):
    with pytest.raises(ValueError):
        proxy_url(path, "private")


def test_offline_map_never_starts_engine_or_server(app, monkeypatch):
    import go2_ui.maps.widget as module
    def unexpected(*args, **kwargs):
        pytest.fail("Offline preview must not start WebEngine or HTTP")
    monkeypatch.setattr(module, "webengine_types", unexpected)
    monkeypatch.setattr(module, "MapServer", unexpected)
    widget = SatelliteMapWidget(online=False)
    widget.show()
    app.processEvents()
    widget.retry.click()
    assert widget._state == "preview" and widget._server is None
    widget.shutdown()
    widget.close()


def test_status_messages_redact_both_credentials(app):
    widget = SatelliteMapWidget(settings=MapSettings("public-key", "secret-code"))
    widget._title_changed('AMAP_STATUS:'+json.dumps({"state": "error", "message": "public-key secret-code"}))
    assert "public-key" not in widget._message and "secret-code" not in widget.notice.text()
    assert widget._message == "[已隐藏] [已隐藏]"
    for bad in ("Other page", "AMAP_STATUS:[]", "AMAP_STATUS:broken", 'AMAP_STATUS:{"state":"unknown"}'):
        widget._title_changed(bad)
    assert widget._state == "error"
    widget.shutdown()
    widget.close()


def test_shutdown_deletes_page_before_profile_and_is_idempotent(app):
    events = []
    class View(QWidget):
        def stop(self):
            events.append("stop")
    class Server:
        def stop(self):
            events.append("server")
    widget = SatelliteMapWidget()
    view = widget._view = View(widget)
    profile = widget._profile = QObject(widget)
    view.destroyed.connect(lambda: events.append("view"))
    profile.destroyed.connect(lambda: events.append("profile"))
    widget._server = Server()
    widget.shutdown()
    widget.shutdown()
    assert sip.isdeleted(view) and sip.isdeleted(profile)
    assert events == ["stop", "view", "profile", "server"]
    widget.close()
