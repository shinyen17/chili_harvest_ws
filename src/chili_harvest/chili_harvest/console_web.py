"""Tiny web server for the chili harvest console (Python standard library only).

Routes
  GET  /                 the console page (web/index.html)
  GET  /static/<file>    css / js
  GET  /stream.mjpg      live annotated camera feed (MJPEG)
  GET  /api/state        everything the page shows, as JSON
  GET  /api/log?proc=x   last lines of a program's log (camera, robot, perception, controller)
  POST /api/action       {"action": "...", ...} -> {"ok": bool, "message": str}

The backend object provides: state(), wait_frame(last_id, timeout) -> (id, jpeg|None),
log(proc), action(dict).
"""
import json
import mimetypes
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

BOUNDARY = b'chiliframe'


def make_handler(backend, web_dir):
    class Handler(BaseHTTPRequestHandler):
        server_version = 'ChiliConsole/1.0'

        def log_message(self, *args):     # keep the terminal quiet
            pass

        def _send(self, code, body, ctype='application/json', cache=False):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            if not cache:
                self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            path = url.path
            try:
                if path in ('/', '/index.html'):
                    return self._file('index.html')
                if path.startswith('/static/'):
                    return self._file(path[len('/static/'):])
                if path == '/api/state':
                    return self._send(200, backend.state())
                if path == '/api/log':
                    proc = parse_qs(url.query).get('proc', ['camera'])[0]
                    return self._send(200, {'proc': proc, 'lines': backend.log(proc)})
                if path == '/stream.mjpg':
                    return self._stream()
                return self._send(404, {'error': 'not found'})
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            if urlparse(self.path).path != '/api/action':
                return self._send(404, {'error': 'not found'})
            try:
                n = int(self.headers.get('Content-Length', 0))
                req = json.loads(self.rfile.read(n) or b'{}')
            except (ValueError, json.JSONDecodeError):
                return self._send(400, {'ok': False, 'message': 'Bad request'})
            try:
                ok, msg = backend.action(req)
            except Exception as e:  # noqa: BLE001
                ok, msg = False, f'Error: {e}'
            self._send(200, {'ok': ok, 'message': msg})

        def _file(self, rel):
            full = os.path.normpath(os.path.join(web_dir, rel))
            if not full.startswith(os.path.normpath(web_dir) + os.sep) or not os.path.isfile(full):
                return self._send(404, {'error': 'not found'})
            ctype = mimetypes.guess_type(full)[0] or 'application/octet-stream'
            with open(full, 'rb') as f:
                self._send(200, f.read(), ctype)

        def _stream(self):
            self.send_response(200)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Type',
                             'multipart/x-mixed-replace; boundary=' + BOUNDARY.decode())
            self.end_headers()
            last = -1
            while True:
                last, jpg = backend.wait_frame(last, timeout=2.0)
                if jpg is None:
                    continue
                self.wfile.write(b'--' + BOUNDARY + b'\r\nContent-Type: image/jpeg\r\n'
                                 b'Content-Length: ' + str(len(jpg)).encode() + b'\r\n\r\n')
                self.wfile.write(jpg + b'\r\n')

    return Handler


def serve(backend, web_dir, host='127.0.0.1', port=8080):
    httpd = ThreadingHTTPServer((host, port), make_handler(backend, web_dir))
    httpd.daemon_threads = True
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd
