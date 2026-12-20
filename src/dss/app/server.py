"""The CCTV app's web server (Python standard library only, no extra packages).

    .venv/bin/python -m dss.app                 # http://127.0.0.1:8770, only this computer
    .venv/bin/python -m dss.app --lan           # other devices on the network, with an access token

Safety (cameras are sensitive):
  * by default it listens on 127.0.0.1 only and checks the Host header (blocks DNS rebinding);
  * every request that changes something needs the header X-DSS: 1, which another website cannot
    send without a CORS preflight that this server never approves (blocks CSRF from other tabs);
  * --lan requires a random token (printed at start, kept in a cookie); file sources are disabled;
  * camera passwords never leave the server: URLs are masked in every answer and in error messages.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import mimetypes
import os
import re
import secrets
import shutil
import socket
import threading
import time
import traceback
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from dss import paths
from dss.app.engine import SNIPPET_SEC, Engine
from dss.app.jobs import Jobs
from dss.app.live import Camera, Webcam, probe_url
from dss.app.store import Store
from dss.app.video import redact

WEB = Path(__file__).parent / "web"
MAX_UPLOAD = 8 * 1024 ** 3
RANGE = re.compile(r"bytes=(\d*)-(\d*)$")


class App:
    def __init__(self, lan: bool, port: int):
        self.lan, self.port = lan, port
        self.token = secrets.token_urlsafe(18) if lan else None
        self.store = Store()
        self.jobs = Jobs(self.store)
        self.engine: Engine | None = None
        self.engine_error: str | None = None
        self.cameras: dict[str, Camera] = {}
        self.webcams: dict[str, Webcam] = {}
        self.lock = threading.Lock()
        threading.Thread(target=self._load, daemon=True).start()
        threading.Thread(target=self._reap_webcams, daemon=True).start()

    def _load(self) -> None:
        try:
            self.engine = Engine()
            self.jobs.engine = self.engine
            for cam in self.store.cameras:
                if cam.get("enabled", True):
                    self.start_camera(cam)
        except Exception as e:
            self.engine_error = str(e)
            traceback.print_exc()

    def start_camera(self, cam: dict) -> None:
        if self.engine is None:
            return
        with self.lock:
            old = self.cameras.pop(cam["id"], None)
            if old:
                old.stop()
            self.cameras[cam["id"]] = Camera(self.engine, self.store, cam, allow_files=not self.lan)

    def stop_camera(self, cid: str) -> None:
        with self.lock:
            c = self.cameras.pop(cid, None)
        if c:
            c.stop()

    def _reap_webcams(self) -> None:
        while True:
            time.sleep(5)
            for sid, w in list(self.webcams.items()):
                if time.time() - w.seen > 20:
                    with w.lock:
                        w.close_event()
                    self.webcams.pop(sid, None)

    def thresholds(self) -> dict[str, float]:
        if self.engine is None:
            return {}
        return {p["name"]: round(self.engine.threshold(p["alpha"]), 4) for p in self.store.settings["schedule"]}

    def status(self) -> dict:
        import torch
        e = self.engine
        per = self.store.period_now()
        return {
            "ready": e is not None, "error": self.engine_error, "lan": self.lan,
            "device": (torch.cuda.get_device_name(0) if e and e.device.type == "cuda" else "CPU") if e else None,
            "model": e.info if e else None, "classes": e.classes if e else [], "theft": e.theft if e else [],
            "settings": self.store.settings, "thresholds": self.thresholds(),
            "period_now": per.name, "hour_now": time.localtime().tm_hour, "snippet_s": SNIPPET_SEC,
            "window_s": e.window_s if e else 60, "allow_files": not self.lan,
        }

    def camera_list(self) -> list[dict]:
        out = []
        for c in self.store.cameras:
            u = c["url"]
            shown = f"file: {Path(u).name}" if u.startswith(("/", "~")) and not u.startswith("/dev/") else redact(u)
            out.append({"id": c["id"], "name": c["name"], "url": shown, "enabled": c.get("enabled", True)})
        return out

    def demo_videos(self) -> list[dict]:
        if self.lan:
            return []
        root = paths.UCF_CRIME / "test_videos"
        return [{"name": p.stem.replace("_x264", ""), "path": str(p)} for p in sorted(root.rglob("*.mp4"))] if root.exists() else []


class Handler(BaseHTTPRequestHandler):
    app: App
    server_version = "DSS"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):            # quiet, and never log URLs with secrets
        pass

    # ---------- helpers ----------
    def send_json(self, obj, code: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def fail(self, msg: str, code: int = 400) -> None:
        self.send_json({"error": msg}, code)

    def body_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1_000_000:
            raise ValueError("request too large")
        return json.loads(self.rfile.read(n) or b"{}")

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        super().end_headers()

    def allowed(self, method: str) -> bool:
        app = self.app
        if not app.lan:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
            if host not in ("127.0.0.1", "localhost", "::1"):
                self.fail("host not allowed", 403)
                return False
        else:
            q = parse_qs(urlparse(self.path).query)
            cookie = SimpleCookie(self.headers.get("Cookie", ""))
            have = cookie["dss_token"].value if "dss_token" in cookie else None
            if q.get("token", [None])[0] == app.token and self.path.startswith("/?"):
                self.send_response(302)
                self.send_header("Set-Cookie", f"dss_token={app.token}; HttpOnly; SameSite=Strict; Path=/")
                self.send_header("Location", "/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return False
            if have != app.token:
                self.fail("open the link with the access token printed by the program", 401)
                return False
        if method != "GET" and self.headers.get("X-DSS") != "1":
            self.fail("missing X-DSS header", 403)
            return False
        return True

    # ---------- routing ----------
    def do_GET(self):
        self.route("GET")

    def do_HEAD(self):
        self.route("GET")

    def do_POST(self):
        self.route("POST")

    def do_PATCH(self):
        self.route("PATCH")

    def do_DELETE(self):
        self.route("DELETE")

    def route(self, method: str) -> None:
        if not self.allowed(method):
            return
        path = urlparse(self.path).path
        try:
            if path.startswith("/api/"):
                return self.api(method, path[5:].strip("/").split("/"))
            if path.startswith("/media/jobs/"):
                parts = path.split("/")
                if len(parts) == 5 and parts[4] == "video.mp4" and parts[3] in self.app.jobs.jobs:
                    return self.send_file(self.app.jobs.root / parts[3] / "video.mp4")
                return self.fail("not found", 404)
            return self.static(path)
        except (ValueError, KeyError, StopIteration) as e:
            self.fail(redact(str(e)) or "bad request", 400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            traceback.print_exc()
            self.fail(redact(f"internal error: {e}"), 500)

    def api(self, method: str, p: list[str]) -> None:
        app = self.app
        key = (method, p[0])
        if key == ("GET", "status"):
            return self.send_json(app.status())
        if key == ("GET", "state"):
            tracks = [c.state() for c in list(app.cameras.values())]
            tracks += [w.state() for w in list(app.webcams.values())]
            q = parse_qs(urlparse(self.path).query)
            since = float(q.get("since", ["0"])[0])
            ev = [e for e in app.store.events if e["end"] > since][-50:]
            return self.send_json({"tracks": tracks, "events": ev, "now": time.time(),
                                   "period": app.store.period_now().name, "thresholds": app.thresholds()})
        if key == ("GET", "threshold"):
            a = float(parse_qs(urlparse(self.path).query)["alpha"][0])
            if app.engine is None or not 0 < a < 1:
                return self.fail("bad alpha")
            return self.send_json({"alpha": a, "threshold": round(app.engine.threshold(a), 4)})
        if key == ("POST", "settings"):
            s = app.store.update_settings(self.body_json())
            return self.send_json({"settings": s, "thresholds": app.thresholds()})

        if p[0] == "cameras":
            if method == "GET" and len(p) == 1:
                return self.send_json({"cameras": app.camera_list(), "demo_videos": app.demo_videos()})
            if method == "POST" and len(p) == 2 and p[1] == "test":
                return self.send_json(probe_url(self.body_json()["url"], not app.lan))
            if method == "POST" and len(p) == 1:
                b = self.body_json()
                probe_url(b["url"], not app.lan) if b.get("check", True) else None
                cam = app.store.add_camera(b.get("name", ""), b["url"])
                app.start_camera(cam)
                return self.send_json({"id": cam["id"]})
            cid = p[1]
            cam = next(c for c in app.store.cameras if c["id"] == cid)
            if method == "PATCH":
                cam = app.store.update_camera(cid, self.body_json())
                app.stop_camera(cid)
                if cam["enabled"]:
                    app.start_camera(cam)
                return self.send_json({"ok": True})
            if method == "DELETE":
                app.stop_camera(cid)
                app.store.remove_camera(cid)
                return self.send_json({"ok": True})
            if method == "GET" and len(p) == 3 and p[2] == "mjpeg":
                return self.mjpeg(app.cameras[cid])
            if method == "GET" and len(p) == 3 and p[2] == "snapshot.jpg":
                j = app.cameras[cid].last_jpeg
                return self.send_bytes(j, "image/jpeg") if j else self.fail("no frame yet", 404)

        if p[0] == "webcam" and len(p) == 3 and p[2] == "frame" and method == "POST":
            if app.engine is None:
                return self.fail("model still loading", 503)
            sid = re.sub(r"[^a-zA-Z0-9]", "", p[1])[:24]
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n < 5_000_000:
                return self.fail("bad frame")
            jpeg = self.rfile.read(n)
            w = app.webcams.get(sid) or app.webcams.setdefault(sid, Webcam(app.engine, app.store, sid))
            return self.send_json(w.post(jpeg))

        if p[0] == "upload" and method == "POST":
            return self.upload()
        if p[0] == "jobs":
            if method == "GET" and len(p) == 1:
                return self.send_json({"jobs": sorted(app.jobs.jobs.values(), key=lambda j: -j["created"])})
            jid = p[1]
            if jid not in app.jobs.jobs:
                return self.fail("not found", 404)
            if method == "GET":
                return self.send_json({"job": app.jobs.jobs[jid], "result": app.jobs.result(jid)})
            if method == "DELETE":
                app.jobs.remove(jid)
                return self.send_json({"ok": True})

        if p[0] == "events":
            if method == "GET" and len(p) == 1:
                return self.send_json({"events": app.store.events[-2000:]})
            if method == "GET" and p[1] == "export.csv":
                return self.events_csv()
            if method == "GET" and p[1].endswith(".jpg"):
                eid = re.sub(r"[^a-zA-Z0-9-]", "", p[1][:-4])
                f = app.store.root / "events" / f"{eid}.jpg"
                return self.send_file(f) if f.exists() else self.fail("not found", 404)
        self.fail("not found", 404)

    # ---------- bodies ----------
    def upload(self) -> None:
        app = self.app
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= MAX_UPLOAD:
            return self.fail("file too large (max 8 GB)" if n else "empty file", 413 if n else 400)
        name = self.headers.get("X-Filename", "video.mp4")
        from urllib.parse import unquote
        job, dst = app.jobs.new(unquote(name))
        left = n
        with open(dst, "wb") as f:
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
                job["progress"] = 0.0
        if left > 0:
            job.update(status="error", error="upload interrupted")
            return self.fail("upload interrupted")
        app.jobs.start(job["id"], dst)
        self.send_json({"job": job})

    def events_csv(self) -> None:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["start", "end", "duration_s", "source", "period", "peak_score", "type_1", "p_1", "type_2", "p_2"])
        for e in self.app.store.events:
            c = e.get("classes", []) + [["", ""], ["", ""]]
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e["start"])),
                        time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e["end"])), e.get("duration"),
                        e["source"], e.get("period"), e["peak"], c[0][0], c[0][1], c[1][0], c[1][1]])
        body = buf.getvalue().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", 'attachment; filename="events.csv"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def mjpeg(self, cam: Camera) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        last = -1
        while cam.running:
            with cam.cond:
                cam.cond.wait_for(lambda: cam.frame_no != last or not cam.running, timeout=5)
                jpeg, last = cam.last_jpeg, cam.frame_no
            if jpeg is None:
                continue
            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                             + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            self.wfile.flush()
        self.close_connection = True

    def send_bytes(self, data: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def static(self, path: str) -> None:
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        f = (WEB / rel).resolve()
        if WEB.resolve() not in f.parents or not f.is_file():
            return self.fail("not found", 404)
        self.send_file(f)

    def send_file(self, f: Path) -> None:
        size = f.stat().st_size
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        if f.suffix in (".js", ".mjs"):
            ctype = "text/javascript"
        m = RANGE.match(self.headers.get("Range", "").strip())
        start, end = 0, size - 1
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            if start >= size or start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(f, "rb") as fh:
            fh.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = fh.read(min(1 << 16, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))          # no packet is sent; only picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Digital Sixth Sense: CCTV anomaly app")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--lan", action="store_true", help="accept other devices on the network (needs the token)")
    ap.add_argument("--open", action="store_true", help="open the browser")
    args = ap.parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is required (Ubuntu: sudo apt install ffmpeg)")
    app = App(args.lan, args.port)
    Handler.app = app
    srv = ThreadingHTTPServer(("0.0.0.0" if args.lan else "127.0.0.1", args.port), Handler)
    srv.daemon_threads = True
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Digital Sixth Sense CCTV  ->  {url}")
    if args.lan:
        print(f"Other devices on this network: http://{lan_ip()}:{args.port}/?token={app.token}")
        print("(webcams on other devices need HTTPS, so from them use IP cameras or uploads)")
    print("Ctrl+C to stop.")
    if args.open:
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for c in list(app.cameras.values()):
            c.stop()
        for w in list(app.webcams.values()):
            with w.lock:
                w.close_event()
        os._exit(0)


if __name__ == "__main__":
    main()
