"""Loopback-only page and AMap security-code proxy; no credential URL logs."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from urllib.parse import parse_qsl, urlencode, urlsplit
from urllib.request import Request, urlopen


def page_html(settings):
    config = json.dumps({"key": settings.key, "center": settings.center, "zoom": settings.zoom,
                         "locationLabel": settings.location_label},
                        ensure_ascii=True).replace("<", "\\u003c")
    template = Path(__file__).with_name("satellite.html").read_text(encoding="utf-8")
    return template.replace("__MAP_CONFIG__", config).encode("utf-8")


def proxy_url(path, security_code):
    parsed = urlsplit(path)
    prefix = "/_AMapService/"
    if not parsed.path.startswith(prefix):
        raise ValueError("Unsupported map request")
    tail = parsed.path[len(prefix):]
    if not tail or ".." in tail or "%" in tail or "\\" in tail or tail.startswith("/"):
        raise ValueError("Unsupported map path")
    host = "webapi.amap.com" if tail.startswith("v4/map/styles") else "restapi.amap.com"
    query = [(key, value) for key, value in parse_qsl(parsed.query, keep_blank_values=True)
             if key.lower() != "jscode"]
    query.append(("jscode", security_code))
    return f"https://{host}/{tail}?{urlencode(query)}"


class MapServer:
    def __init__(self, settings):
        self.settings = settings
        html = page_html(settings)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def reply(self, code, body, content_type):
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                if urlsplit(self.path).path == "/":
                    self.reply(200, html, "text/html; charset=utf-8")
                    return
                try:
                    target = proxy_url(self.path, settings.security_code)
                except ValueError:
                    self.reply(404, b"Not found", "text/plain")
                    return
                try:
                    request = Request(target, headers={"User-Agent": "BangBang-Map/1.0",
                                                      "Accept-Encoding": "identity"})
                    with urlopen(request, timeout=10) as response:
                        body = response.read(2*1024*1024)
                        content_type = response.headers.get("Content-Type", "application/json")
                    self.reply(200, body, content_type)
                except Exception:
                    # Do not print exceptions: urllib errors can contain a URL
                    # carrying the private security code.
                    self.reply(502, b'{"status":"0","info":"MAP_PROXY_UNAVAILABLE"}', "application/json")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=lambda: self.httpd.serve_forever(poll_interval=.1),
                                       daemon=True, name="amap-loopback")
        self._stopped = False

    @property
    def url(self):
        return f"http://127.0.0.1:{self.httpd.server_port}/"

    def start(self):
        self.thread.start()

    def stop(self):
        if not self._stopped:
            self._stopped = True
            if self.thread.is_alive():
                self.httpd.shutdown()
            self.httpd.server_close()
