"""Screenshots of the StreamSafe window for the update tweet (13 Dec 2026).

The real page (streamsafe/app/webui/static) served with a fixed demo state, so every word, colour and font is the
shipped app's. The viewers' picture inside the Live screen is a drawn illustration (no game footage).
    python marketing/tweet_dec13/render.py OUT_DIR
"""

from __future__ import annotations

import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw, ImageFilter
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from streamsafe import sensitivity  # noqa: E402
from streamsafe.app import i18n  # noqa: E402

STATIC = ROOT / "streamsafe" / "app" / "webui" / "static"
CAM = [0.74, 0.60, 0.98, 0.95]
COVER = [0.03, 0.05, 0.31, 0.42]
LANG = {"v": "ar"}
VIEW = {"v": "live"}


def png(img: Image.Image) -> bytes:
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


def shield(d: ImageDraw.ImageDraw, cx: float, cy: float, s: float, fill) -> None:
    pts = [(0, -1), (0.62, -0.74), (0.62, -0.1), (0.42, 0.45), (0, 0.85), (-0.42, 0.45), (-0.62, -0.1), (-0.62, -0.74)]
    d.polygon([(cx + x * s, cy + y * s) for x, y in pts], fill=fill)


def preview() -> bytes:
    """A night city drawn in shapes, the streamer's webcam, and one always-covered part (opaque)."""
    W, H = 1280, 720
    img = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(img)
    for y in range(H):  # dusk sky
        t = y / H
        d.line([(0, y), (W, y)], fill=(int(40 + 160 * t), int(20 + 40 * t), int(90 + 40 * (1 - t))))
    d.ellipse([880, 90, 1010, 220], fill=(255, 190, 120))
    import random

    rnd = random.Random(7)
    x = 0
    while x < W:  # skyline
        w = rnd.randint(50, 120)
        h = rnd.randint(160, 420)
        d.rectangle([x, H - 170 - h, x + w, H - 170], fill=(24, 14, 48))
        for wy in range(H - 160 - h, H - 180, 22):
            for wx in range(x + 8, x + w - 10, 16):
                if rnd.random() < 0.35:
                    d.rectangle([wx, wy, wx + 7, wy + 10], fill=(255, 205, 120))
        x += w + rnd.randint(2, 10)
    for i in range(12):  # palms
        px = 40 + i * 115
        d.line([(px, H - 170), (px + 8, H - 330)], fill=(15, 8, 30), width=7)
        for a in (-60, -25, 15, 50):
            d.line([(px + 8, H - 330), (px + 8 + a, H - 300 + abs(a) // 3)], fill=(15, 8, 30), width=5)
    d.rectangle([0, H - 170, W, H], fill=(30, 26, 44))  # road
    for i in range(0, W, 90):
        d.rectangle([i, H - 88, i + 50, H - 80], fill=(240, 220, 160))
    d.rounded_rectangle([430, H - 150, 700, H - 95], 18, fill=(230, 60, 140))  # a car
    d.rounded_rectangle([480, H - 190, 640, H - 140], 16, fill=(200, 45, 120))
    for cx in (480, 650):
        d.ellipse([cx - 24, H - 118, cx + 24, H - 70], fill=(10, 10, 16))
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    d = ImageDraw.Draw(img)
    # webcam (illustration of a streamer): never covered
    x0, y0, x1, y1 = (int(CAM[0] * W), int(CAM[1] * H), int(CAM[2] * W), int(CAM[3] * H))
    cam = Image.new("RGB", (x1 - x0, y1 - y0), (36, 48, 70))
    c = ImageDraw.Draw(cam)
    cx, cw, ch = (x1 - x0) // 2, x1 - x0, y1 - y0
    c.ellipse([cx - 120, ch - 70, cx + 120, ch + 150], fill=(46, 230, 197))
    c.ellipse([cx - 55, 40, cx + 55, 150], fill=(240, 200, 170))
    c.arc([cx - 70, 25, cx + 70, 150], 180, 360, fill=(20, 20, 30), width=12)
    c.rectangle([cx - 82, 85, cx - 62, 125], fill=(20, 20, 30))
    c.rectangle([cx + 62, 85, cx + 82, 125], fill=(20, 20, 30))
    mask = Image.new("L", cam.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, cw - 1, ch - 1], 14, fill=255)
    img.paste(cam, (x0, y0), mask)
    d = ImageDraw.Draw(img)
    # always-covered part: opaque, as the engine draws a fixed cover
    x0, y0, x1, y1 = (int(COVER[0] * W), int(COVER[1] * H), int(COVER[2] * W), int(COVER[3] * H))
    d.rectangle([x0, y0, x1, y1], fill=(11, 7, 24))
    shield(d, (x0 + x1) / 2, (y0 + y1) / 2, 46, (255, 77, 158))
    return png(img)


def thumb(kind: str) -> bytes:
    img = Image.new("RGB", (480, 270), (20, 14, 40))
    d = ImageDraw.Draw(img)
    if kind == "phone":
        d.rounded_rectangle([170, 20, 310, 255], 22, fill=(12, 12, 18))
        d.rounded_rectangle([180, 34, 300, 240], 14, fill=(60, 120, 230))
        for i in range(4):
            d.rounded_rectangle([192, 52 + i * 44, 288, 84 + i * 44], 8, fill=(235, 240, 255))
    elif kind == "map":
        d.rectangle([0, 0, 480, 270], fill=(70, 110, 90))
        for i in range(8):
            d.line([(i * 70, 0), (i * 70 - 120, 270)], fill=(220, 220, 200), width=6)
        d.line([(0, 140), (480, 110)], fill=(220, 220, 200), width=8)
        shield(d, 300, 120, 22, (255, 77, 158))
    else:  # a sign-in box: dots for the password
        d.rounded_rectangle([90, 40, 390, 230], 16, fill=(240, 240, 248))
        d.rounded_rectangle([120, 80, 360, 115], 8, fill=(210, 212, 225))
        d.rounded_rectangle([120, 130, 360, 165], 8, fill=(210, 212, 225))
        for i in range(8):
            d.ellipse([135 + i * 22, 141, 147 + i * 22, 153], fill=(40, 40, 60))
        d.rounded_rectangle([180, 182, 300, 212], 10, fill=(130, 80, 240))
    return png(img)


def state() -> dict:
    lg = LANG["v"]
    tr = lambda k, **v: i18n.t(lg, k, **v)  # noqa: E731
    names = {
        "ar": [("GTA 6", "جوال الشخصية"), ("GTA 6", "الخريطة"), ("Discord", "شاشة الدخول")],
        "en": [("GTA 6", "Character's phone"), ("GTA 6", "The map"), ("Discord", "Sign-in screen")],
    }[lg]
    pics = [
        {"id": "phone", "game": names[0][0], "name": names[0][1], "rect": [0.6, 0.3, 0.8, 0.9], "full": False, "on": True},
        {"id": "map", "game": names[1][0], "name": names[1][1], "rect": [0.02, 0.7, 0.2, 0.97], "full": False, "on": True},
        {"id": "login", "game": names[2][0], "name": names[2][1], "rect": [0.3, 0.2, 0.7, 0.8], "full": True, "on": True},
    ]
    video = VIEW["v"] == "video"
    return {
        "lang": lg,
        "version": "3.0.0.64",
        "status": {"key": "protected", "label": tr("st_protected"), "hint": tr("st_hint_protected"), "look": "ok"}
        if not video
        else {"key": "stopped", "label": tr("st_stopped"), "hint": tr("st_hint_stopped"), "look": "idle"},
        "running": not video,
        "video": {"phase": "done", "name": "GTA6_stream_ep12.mp4", "percent": 100, "left_s": 0,
                  "output": "C:\\Videos\\GTA6_stream_ep12 - StreamSafe.mp4", "why": "",
                  "file": "C:\\Videos\\GTA6_stream_ep12.mp4", "weak": False}
        if video
        else {"phase": "idle", "file": "", "weak": False},
        "held": "",
        "preview_mode": False,
        "preview_at": 1.0 if not video else 0,
        "link": {"obs": {"text": tr("lk_obs_ok"), "look": "ok"},
                 "out": [{"name": tr("lk_prot"), "text": tr("lk_prot_ok"), "look": "ok"},
                         {"name": tr("plat_kick"), "text": tr("lk_plat_ok"), "look": "ok"}]}
        if not video
        else None,
        "message": {"text": "", "kind": "", "id": 0},
        "stopping": False,
        "report": None,
        "job": None,
        "test": {"text": "", "kind": ""},
        "setup": {"models": "", "nvidia": False, "nvidia_gb": 0, "obs_found": True, "obs_set": True, "key_ok": True},
        "settings": {"platform": "kick", "rtmp_url": "", "has_key": True, "platform2": "", "rtmp_url2": "", "has_key2": False,
                     "remember": True, "sens": 1.95, "sens_levels": sensitivity.LEVELS, "everyone": False, "cover_mode": "dress",
                     "panic_button": "F9", "zones": [CAM], "covers": [COVER], "follow_obs": True, "translate": False},
        "panic": False,
        "boxes": [],
        "pictures": pics,
        "allow": [],
        "platforms": [{"id": p, "name": tr("plat_" + p)} for p in ("kick", "twitch", "youtube", "custom")],
        "panic_keys": ["F9"],
        "obs_server": "srt://127.0.0.1:9000",
        "update": None,
        "check": {"verdict": "", "error": "", "items": []},
        "plan": {"pro": True, "text": "", "look": "ok"},
        "brand": {"pro": True, "set": False},
        "days_left": 30,
        "tab": "",
    }


IMAGES = {"preview": preview(), "phone": thumb("phone"), "map": thumb("map"), "login": thumb("login")}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a) -> None:
        pass

    def send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            self.send(200, (STATIC / "index.html").read_bytes().replace(b"__TOKEN__", b"demo"), "text/html; charset=utf-8")
        elif u.path.startswith("/static/"):
            f = STATIC / u.path[len("/static/"):]
            ct = {".css": "text/css", ".js": "text/javascript", ".woff2": "font/woff2"}.get(f.suffix, "application/octet-stream")
            self.send(200, f.read_bytes(), ct)
        elif u.path == "/api/state":
            self.send(200, json.dumps(state()).encode(), "application/json")
        elif u.path == "/api/preview":
            self.send(200, IMAGES["preview"], "image/png")
        elif u.path == "/api/picture":
            self.send(200, IMAGES.get(parse_qs(u.query).get("id", [""])[0], IMAGES["map"]), "image/png")
        else:
            self.send(404, b"", "text/plain")

    def do_POST(self) -> None:
        self.send(200, b'{"ok": true}', "application/json")


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/?t=demo"
    with sync_playwright() as p:
        b = p.chromium.launch()
        for lg in ("ar", "en"):
            for view in ("live", "pictures", "video"):
                LANG["v"], VIEW["v"] = lg, view
                width = 1440 if view == "live" else 1180
                page = b.new_page(viewport={"width": width, "height": 900}, device_scale_factor=2)
                page.goto(url)
                page.wait_for_timeout(2500)
                page.click(f"[data-view={view}]")
                page.wait_for_timeout(2500)
                hgt = page.evaluate("Math.max(document.documentElement.scrollHeight, document.body.scrollHeight)")
                if hgt > 900:
                    page.set_viewport_size({"width": width, "height": min(hgt, 1300)})
                    page.wait_for_timeout(800)
                page.screenshot(path=str(out / f"{lg}_{view}.png"))
                page.close()
        b.close()
    srv.shutdown()
    print("\n".join(sorted(str(f) for f in out.glob("*.png"))))


if __name__ == "__main__":
    main()
