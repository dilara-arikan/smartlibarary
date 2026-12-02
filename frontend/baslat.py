"""
KütüphaneGöz Frontend başlatıcı.
- Videoda ileri/geri sarma için HTTP Range (206) desteği sağlar.
- Masa editörü için /api/desks (GET/POST) uçlarını sunar ve ../config/desks_config.json
  dosyasını hem Vision (desk_mapper.py) hem Frontend ile uyumlu formatta kaydeder.
- Opsiyonel görseller için /api/assets (assets/bg-vice.*, banner-vice.*, logo.*) ucunu sunar.

Kullanım:  python baslat.py      (veya baslat.bat'a çift tıklayın)
"""
import http.server
import json
import os
import re
import subprocess
import sys
import threading
import webbrowser

PORT = int(os.environ.get("PORT", "8765"))
ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ROOT)
DESKS_PATH = os.path.join(REPO, "config", "desks_config.json")
ANALIZ_PY = os.path.join(REPO, "masa_analiz.py")
DET_CSV = os.path.join(REPO, "yolo_test_output", "detections.csv")
TIMELINE_JS = os.path.join(ROOT, "data", "timeline.js")


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._remaining = None
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        route = self.path.split("?")[0]
        if route == "/api/assets":
            assets_dir = os.path.join(ROOT, "assets")
            found = {}
            if os.path.isdir(assets_dir):
                for name in os.listdir(assets_dir):
                    stem, ext = os.path.splitext(name.lower())
                    if ext in (".jpg", ".jpeg", ".png", ".webp"):
                        if stem == "bg-vice":
                            found["bg"] = f"assets/{name}"
                        elif stem == "banner-vice":
                            found["banner"] = f"assets/{name}"
                        elif stem == "logo":
                            found["logo"] = f"assets/{name}"
            self._send_json(200, found)
            return
        if route == "/api/desks":
            try:
                with open(DESKS_PATH, encoding="utf-8") as f:
                    data = json.load(f)
                self._send_json(200, data)
            except Exception as e:
                self._send_json(500, {"error": str(e)})
            return
        super().do_GET()

    def do_POST(self):
        route = self.path.split("?")[0]
        if route != "/api/desks":
            self._send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            desks = payload.get("desks")
            if not isinstance(desks, list) or not desks:
                self._send_json(400, {"error": "En az 1 masa tanımlı olmalı."})
                return
            normalized = []
            for d in desks:
                poly = d.get("polygon", [])
                if len(poly) < 3:
                    self._send_json(400, {"error": f"{d.get('name', 'Masa')} en az 3 köşeli olmalı."})
                    return
                normalized.append({
                    "id": d["id"],
                    "desk_id": d["name"],
                    "name": d["name"],
                    "map": d.get("map", {"row": 0, "col": 0}),
                    "polygon": poly,
                    "table_polygon": poly,
                    "seating_polygon": poly,
                })

            os.makedirs(os.path.dirname(DESKS_PATH), exist_ok=True)
            out = {
                "image": "frame_0000.jpg",
                "image_width": 1920,
                "image_height": 1080,
                "image_size": [1920, 1080],
                "total_desks": len(normalized),
                "desks": normalized,
            }
            with open(DESKS_PATH, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)

            # Lokal analiz scripti varsa demo timeline.js'i de güncelle
            log = ""
            if os.path.isfile(ANALIZ_PY) and os.path.isfile(DET_CSV):
                limit = str(int(payload.get("limit", 60)))
                proc = subprocess.run(
                    [sys.executable, ANALIZ_PY, DET_CSV, "--desks", DESKS_PATH,
                     "--limit", limit, "--export", TIMELINE_JS],
                    cwd=REPO, capture_output=True, text=True, timeout=30
                )
                if proc.returncode != 0:
                    self._send_json(500, {"error": proc.stderr or proc.stdout or "Analiz hatası"})
                    return
                log = proc.stdout
            self._send_json(200, {"ok": True, "count": len(normalized), "log": log})
        except Exception as e:
            self._send_json(500, {"error": str(e)})

    def send_head(self):
        self._remaining = None
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            return super().send_head()

        rng = self.headers.get("Range")
        if not rng:
            return super().send_head()

        m = re.match(r"bytes=(\d*)-(\d*)", rng)
        if not m:
            return super().send_head()

        size = os.path.getsize(path)
        start = int(m.group(1)) if m.group(1) else 0
        end = int(m.group(2)) if m.group(2) else size - 1
        end = min(end, size - 1)
        if start > end or start >= size:
            self.send_error(416, "Requested Range Not Satisfiable")
            return None

        f = open(path, "rb")
        f.seek(start)
        length = end - start + 1
        self._remaining = length
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        return f

    def end_headers(self):
        if getattr(self, "_remaining", None) is None:
            self.send_header("Accept-Ranges", "bytes")
        route = self.path.split("?")[0]
        if route.endswith((".js", ".css", ".html")):
            self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        super().end_headers()

    def copyfile(self, source, outputfile):
        remaining = getattr(self, "_remaining", None)
        try:
            if remaining is None:
                super().copyfile(source, outputfile)
                return
            while remaining > 0:
                chunk = source.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                outputfile.write(chunk)
                remaining -= len(chunk)
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            pass

    def log_message(self, fmt, *args):
        if os.environ.get("VERBOSE") == "1":
            super().log_message(fmt, *args)


class Server(http.server.ThreadingHTTPServer):
    allow_reuse_address = False


if __name__ == "__main__":
    httpd = None
    port = PORT
    for p in range(PORT, PORT + 20):
        try:
            httpd = Server(("127.0.0.1", p), RangeHandler)
            port = p
            break
        except OSError:
            continue
    if httpd is None:
        raise RuntimeError(f"{PORT}-{PORT + 19} arası boş port bulunamadı.")
    url = f"http://127.0.0.1:{port}/index.html"
    with httpd:
        print(f"KutuphaneGoz calisiyor: {url}", flush=True)
        print("Kapatmak icin bu pencerede Ctrl+C", flush=True)
        if os.environ.get("NO_BROWSER") != "1":
            threading.Timer(0.8, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
