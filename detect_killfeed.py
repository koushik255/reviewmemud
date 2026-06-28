#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import mimetypes
import re
import shutil
import socket
import subprocess
import tempfile
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np


@dataclass(frozen=True)
class Crop:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class Config:
    video: Path
    crop: Crop


def load_config(path: Path) -> Config:
    data = json.loads(path.read_text())
    crop_data = data["selected_crop"]
    return Config(
        video=Path(data["video"]),
        crop=Crop(
            x=int(crop_data["x"]),
            y=int(crop_data["y"]),
            width=int(crop_data["width"]),
            height=int(crop_data["height"]),
        ),
    )


def format_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = seconds - minutes * 60
    return f"{minutes:02d}:{secs:05.2f}"


def killfeed_color_mask(crop_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)

    # Valorant kill-feed rows are saturated team-color bars. Keep this broad so
    # it survives compression, fades, and different maps behind the transparent UI.
    saturated = hsv[:, :, 1] > 65
    bright = hsv[:, :, 2] > 80

    hue = hsv[:, :, 0]
    # Avoid orange/brown map tones. Enemy kill-feed red is usually pink/red
    # near the high end of OpenCV's hue range, while friendly bars are teal.
    red = hue > 160
    teal_green = (hue > 40) & (hue < 100)

    return (saturated & bright & (red | teal_green)).astype(np.uint8) * 255


def row_activity_score(crop_bgr: np.ndarray) -> float:
    rows = find_killfeed_rows(crop_bgr)
    return max((row["score"] for row in rows), default=0.0)


def row_activity_score_band(band_bgr: np.ndarray) -> float:
    mask = killfeed_color_mask(band_bgr)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    merged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = 0.0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 105 or h < 14 or h > 52:
            continue
        if y > 95:
            continue
        fill_ratio = float(cv2.contourArea(contour)) / float(w * h)
        if fill_ratio < 0.28:
            continue
        area_ratio = float(cv2.contourArea(contour)) / float(mask.size)
        width_ratio = w / mask.shape[1]
        height_score = min(h / 32.0, 1.0)
        best = max(best, (0.45 * width_ratio) + (0.35 * height_score) + (0.20 * area_ratio))

    return best


def find_killfeed_rows(crop_bgr: np.ndarray) -> list[dict]:
    mask = killfeed_color_mask(crop_bgr)

    # The selected crop intentionally has vertical room for stacked kills, but
    # the bottom can include network stat boxes and map background. Score only
    # the kill-feed band and require wide horizontal components.
    upper = mask[: min(125, mask.shape[0]), :]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    merged = cv2.morphologyEx(upper, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rows = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 105 or h < 14 or h > 52:
            continue
        if y < 30 or y > 95:
            continue
        fill_ratio = float(cv2.contourArea(contour)) / float(w * h)
        if fill_ratio < 0.28:
            continue
        area_ratio = float(cv2.contourArea(contour)) / float(upper.size)
        width_ratio = w / upper.shape[1]
        height_score = min(h / 32.0, 1.0)
        score = (0.45 * width_ratio) + (0.35 * height_score) + (0.20 * area_ratio)
        rows.append({"box": (x, y, w, h), "score": score})

    return sorted(rows, key=lambda row: row["score"], reverse=True)


def preprocess_for_ocr(image_bgr: np.ndarray) -> np.ndarray:
    scale = 6
    enlarged = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    sharp = cv2.GaussianBlur(gray, (0, 0), 1.0)
    sharp = cv2.addWeighted(gray, 1.8, sharp, -0.8, 0)
    _, binary = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def ocr_image(image_bgr: np.ndarray, psm: int) -> str:
    if shutil.which("tesseract") is None:
        return ""

    processed = preprocess_for_ocr(image_bgr)
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = Path(temp_dir) / "ocr.png"
        cv2.imwrite(str(image_path), processed)
        command = [
            "tesseract",
            str(image_path),
            "stdout",
            "--psm",
            str(psm),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            return ""
        return completed.stdout.strip()


def text_mentions_me(text: str) -> bool:
    tokens = re.findall(r"[A-Za-z]+", text)
    return any(token.lower() == "me" for token in tokens)


def ocr_me_score(crop_bgr: np.ndarray, rows: list[dict]) -> tuple[float, str, tuple[int, int, int, int] | None]:
    best_score = 0.0
    best_text = ""
    best_box = None

    for row in rows[:4]:
        x, y, w, h = row["box"]
        pad_y = 10
        row_y1 = max(0, y - pad_y)
        row_y2 = min(crop_bgr.shape[0], y + h + pad_y)

        # Victim label is on the right side of the kill-feed row, between the
        # kill icon/crosshair and the victim portrait. Avoid both icon areas;
        # they confuse OCR into hallucinating short words.
        victim_x1 = max(0, x + int(w * 0.73))
        victim_x2 = min(crop_bgr.shape[1], x + int(w * 0.92))
        victim = crop_bgr[row_y1:row_y2, victim_x1:victim_x2]
        if victim.size == 0:
            continue
        if not looks_like_me_badge_region(victim):
            continue

        for psm in (7, 8, 13):
            text = ocr_image(victim, psm=psm)
            if not text:
                continue
            score = 1.0 if text_mentions_me(text) else 0.0
            if score > best_score:
                best_score = score
                best_text = text
                best_box = (victim_x1, row_y1, victim_x2 - victim_x1, row_y2 - row_y1)

    return best_score, best_text, best_box


def looks_like_me_badge_region(image_bgr: np.ndarray) -> bool:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    colored = (saturation > 55) & (value > 75)
    if not np.any(colored):
        return False

    teal = colored & (hue > 40) & (hue < 100)
    red = colored & (hue > 155)
    teal_ratio = float(np.count_nonzero(teal)) / float(image_bgr.shape[0] * image_bgr.shape[1])
    red_ratio = float(np.count_nonzero(red)) / float(image_bgr.shape[0] * image_bgr.shape[1])

    return teal_ratio >= 0.08 and teal_ratio > red_ratio


def load_template(path: Path) -> np.ndarray:
    template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if template is None:
        raise ValueError(f"Could not read template image: {path}")
    if template.shape[0] < 4 or template.shape[1] < 4:
        raise ValueError(f"Template is too small: {path}")
    return template


def template_score(crop_bgr: np.ndarray, template_gray: np.ndarray) -> tuple[float, tuple[int, int]]:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    # Deaths show "Me" on the right side of the kill-feed row. Searching only the
    # right half reduces false positives from player names on the left.
    search_x = gray.shape[1] // 2
    search = gray[:, search_x:]
    if search.shape[0] < template_gray.shape[0] or search.shape[1] < template_gray.shape[1]:
        return 0.0, (0, 0)

    result = cv2.matchTemplate(search, template_gray, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    return float(max_val), (int(max_loc[0] + search_x), int(max_loc[1]))


def event_is_separate(time_seconds: float, events: list[dict], cooldown_seconds: float) -> bool:
    return not events or time_seconds - float(events[-1]["time_seconds"]) >= cooldown_seconds


def save_crop(path: Path, crop_bgr: np.ndarray, label: str, score: float) -> None:
    annotated = crop_bgr.copy()
    cv2.putText(
        annotated,
        f"{label} score={score:.3f}",
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(path), annotated)


def save_ocr_debug(path: Path, crop_bgr: np.ndarray, box: tuple[int, int, int, int] | None, text: str) -> None:
    annotated = crop_bgr.copy()
    if box is not None:
        x, y, w, h = box
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 255), 2)
    cv2.putText(
        annotated,
        f"OCR: {text[:30]}",
        (8, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(path), annotated)


def write_outputs(out_dir: Path, events: list[dict], candidates: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "death_timestamps.json").write_text(json.dumps(events, indent=2) + "\n")
    with (out_dir / "death_timestamps.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["time", "time_seconds", "score", "template_score", "image"])
        writer.writeheader()
        writer.writerows(events)

    with (out_dir / "killfeed_activity.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["time", "time_seconds", "score", "template_score", "image"])
        writer.writeheader()
        writer.writerows(candidates)

    make_contact_sheet(out_dir / "review", out_dir / "review_contact_sheet.jpg")


def build_viewer_html(video_path: Path, events: list[dict], out_dir: Path) -> str:
    event_json = json.dumps(events)
    video_name = html.escape(video_path.name)
    out_name = html.escape(str(out_dir))

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>VOD Death Timeline</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #111318;
      --panel: #191d24;
      --panel-2: #202631;
      --text: #eef2f7;
      --muted: #a8b0bd;
      --line: #343b49;
      --accent: #ff4d6d;
      --accent-2: #35c2ff;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--text);
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    main {{
      width: min(1440px, 100%);
      margin: 0 auto;
      padding: 24px;
      display: grid;
      grid-template-columns: minmax(0, 1fr) 320px;
      gap: 20px;
    }}
    header {{
      grid-column: 1 / -1;
      display: flex;
      align-items: end;
      justify-content: space-between;
      gap: 16px;
      border-bottom: 1px solid var(--line);
      padding-bottom: 14px;
    }}
    h1 {{
      margin: 0;
      font-size: 22px;
      line-height: 1.2;
      font-weight: 650;
      letter-spacing: 0;
    }}
    .meta {{
      color: var(--muted);
      font-size: 13px;
      line-height: 1.4;
      margin-top: 4px;
    }}
    .count {{
      color: var(--muted);
      font-size: 13px;
      white-space: nowrap;
    }}
    .video-column {{
      min-width: 0;
    }}
    video {{
      display: block;
      width: 100%;
      max-height: calc(100vh - 190px);
      background: #05070a;
      border: 1px solid var(--line);
      border-radius: 6px;
    }}
    .timeline {{
      position: relative;
      height: 28px;
      margin-top: 14px;
      border-radius: 4px;
      background: var(--panel);
      border: 1px solid var(--line);
      overflow: hidden;
    }}
    .marker {{
      position: absolute;
      top: 0;
      width: 10px;
      height: 100%;
      transform: translateX(-50%);
      border: 0;
      border-left: 2px solid rgba(255, 255, 255, 0.9);
      background: color-mix(in srgb, var(--accent) 70%, transparent);
      cursor: pointer;
    }}
    .marker:focus-visible {{
      outline: 2px solid var(--accent-2);
      outline-offset: -2px;
    }}
    .list {{
      min-height: 0;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--panel);
      overflow: hidden;
    }}
    .list-header {{
      display: grid;
      grid-template-columns: 64px 1fr;
      gap: 10px;
      padding: 10px 12px;
      color: var(--muted);
      font-size: 12px;
      border-bottom: 1px solid var(--line);
      background: var(--panel-2);
    }}
    .events {{
      max-height: calc(100vh - 132px);
      overflow: auto;
    }}
    .event {{
      width: 100%;
      min-height: 42px;
      display: grid;
      grid-template-columns: 64px 1fr;
      align-items: center;
      gap: 10px;
      border: 0;
      border-bottom: 1px solid var(--line);
      padding: 8px 12px;
      background: transparent;
      color: var(--text);
      text-align: left;
      cursor: pointer;
      font: inherit;
    }}
    .event:hover, .event.active {{
      background: #26303d;
    }}
    .time {{
      color: var(--accent-2);
      font-variant-numeric: tabular-nums;
      font-size: 13px;
    }}
    .detail {{
      color: var(--muted);
      font-size: 12px;
      min-width: 0;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    @media (max-width: 900px) {{
      main {{
        padding: 14px;
        grid-template-columns: 1fr;
      }}
      header {{
        align-items: start;
        flex-direction: column;
      }}
      video {{
        max-height: 62vh;
      }}
      .events {{
        max-height: 42vh;
      }}
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>{video_name}</h1>
        <div class="meta">Death timestamps from {out_name}</div>
      </div>
      <div class="count"><span id="event-count">0</span> deaths marked</div>
    </header>

    <section class="video-column" aria-label="VOD player">
      <video id="vod" src="/vod" controls preload="metadata"></video>
      <div id="timeline" class="timeline" aria-label="Death timeline"></div>
    </section>

    <aside class="list" aria-label="Death timestamps">
      <div class="list-header">
        <span>Time</span>
        <span>Match</span>
      </div>
      <div id="events" class="events"></div>
    </aside>
  </main>

  <script>
    const events = {event_json};
    const video = document.getElementById("vod");
    const timeline = document.getElementById("timeline");
    const eventList = document.getElementById("events");
    const eventCount = document.getElementById("event-count");
    const buttons = [];

    function seekTo(event, autoplay = true) {{
      video.currentTime = Number(event.time_seconds) || 0;
      if (autoplay) {{
        const play = video.play();
        if (play && typeof play.catch === "function") play.catch(() => {{}});
      }}
      setActive(event);
    }}

    function setActive(event) {{
      const seconds = Number(event.time_seconds) || 0;
      for (const button of buttons) {{
        button.classList.toggle("active", Math.abs(Number(button.dataset.seconds) - seconds) < 0.01);
      }}
    }}

    function renderList() {{
      eventCount.textContent = events.length;
      eventList.innerHTML = "";
      buttons.length = 0;

      for (const [index, event] of events.entries()) {{
        const button = document.createElement("button");
        button.className = "event";
        button.type = "button";
        button.dataset.seconds = event.time_seconds;
        button.innerHTML = `
          <span class="time">${{event.time}}</span>
          <span class="detail">Death ${{index + 1}} - score ${{event.template_score ?? event.score ?? "-"}}</span>
        `;
        button.addEventListener("click", () => seekTo(event));
        eventList.appendChild(button);
        buttons.push(button);
      }}
    }}

    function renderMarkers() {{
      const maxEventTime = events.reduce((max, event) => Math.max(max, Number(event.time_seconds) || 0), 0);
      const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : maxEventTime;
      timeline.innerHTML = "";
      if (!duration) return;

      for (const [index, event] of events.entries()) {{
        const seconds = Number(event.time_seconds) || 0;
        const marker = document.createElement("button");
        marker.className = "marker";
        marker.type = "button";
        marker.style.left = `${{Math.max(0, Math.min(100, (seconds / duration) * 100))}}%`;
        marker.title = `Death ${{index + 1}} at ${{event.time}}`;
        marker.setAttribute("aria-label", marker.title);
        marker.addEventListener("click", () => seekTo(event));
        timeline.appendChild(marker);
      }}
    }}

    video.addEventListener("loadedmetadata", renderMarkers);
    video.addEventListener("durationchange", renderMarkers);
    video.addEventListener("timeupdate", () => {{
      let closest = null;
      for (const event of events) {{
        const delta = Math.abs((Number(event.time_seconds) || 0) - video.currentTime);
        if (delta <= 2 && (!closest || delta < closest.delta)) closest = {{ event, delta }};
      }}
      if (closest) setActive(closest.event);
    }});

    renderList();
    renderMarkers();
  </script>
</body>
</html>
"""


def parse_range_header(header: str, file_size: int) -> tuple[int, int] | None:
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if not match:
        return None

    start_text, end_text = match.groups()
    if not start_text and not end_text:
        return None

    if start_text:
        start = int(start_text)
        end = int(end_text) if end_text else file_size - 1
    else:
        suffix_length = int(end_text)
        if suffix_length <= 0:
            return None
        start = max(0, file_size - suffix_length)
        end = file_size - 1

    if start >= file_size:
        return None

    return start, min(end, file_size - 1)


def run_viewer_server(video_path: Path, events: list[dict], out_dir: Path, port: int) -> None:
    video_path = video_path.resolve()
    out_dir = out_dir.resolve()
    page = build_viewer_html(video_path, events, out_dir).encode("utf-8")
    video_mime = mimetypes.guess_type(video_path.name)[0] or "video/mp4"

    class ViewerHandler(BaseHTTPRequestHandler):
        server_version = "KillfeedViewer/1.0"

        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
                return

            if parsed.path == "/events.json":
                payload = json.dumps(events, indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if parsed.path == "/vod":
                self.serve_video()
                return

            self.send_error(404)

        def do_HEAD(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/vod":
                self.serve_video(send_body=False)
                return
            if parsed.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                return
            self.send_error(404)

        def serve_video(self, send_body: bool = True) -> None:
            file_size = video_path.stat().st_size
            range_header = self.headers.get("Range")
            byte_range = parse_range_header(range_header, file_size) if range_header else None

            if range_header and byte_range is None:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.end_headers()
                return

            if byte_range:
                start, end = byte_range
                status = 206
            else:
                start, end = 0, file_size - 1
                status = 200

            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", video_mime)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.end_headers()

            if not send_body:
                return

            with video_path.open("rb") as f:
                f.seek(start)
                remaining = length
                try:
                    while remaining > 0:
                        chunk = f.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return

    server = bind_viewer_server(ViewerHandler, port)
    host, actual_port = server.server_address
    display_host = "127.0.0.1" if host in ("", "0.0.0.0") else host
    url = f"http://{display_host}:{actual_port}/"
    print(f"Viewer: {url}")
    print("Press Ctrl-C to stop the viewer.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nViewer stopped.")
    finally:
        server.server_close()


def bind_viewer_server(handler: type[BaseHTTPRequestHandler], port: int) -> ThreadingHTTPServer:
    host = "127.0.0.1"
    if port != 0:
        try:
            return ThreadingHTTPServer((host, port), handler)
        except OSError:
            pass

    start = port if port > 0 else 8000
    for candidate in range(start, start + 50):
        try:
            return ThreadingHTTPServer((host, candidate), handler)
        except OSError:
            continue

    with socket.socket() as sock:
        sock.bind((host, 0))
        free_port = sock.getsockname()[1]
    return ThreadingHTTPServer((host, free_port), handler)


def make_contact_sheet(review_dir: Path, out_path: Path, thumb_width: int = 240, cols: int = 4) -> None:
    images = sorted(review_dir.glob("activity_*.png"))
    if not images:
        return

    thumbs = []
    for path in images:
        image = cv2.imread(str(path))
        if image is None:
            continue
        scale = thumb_width / image.shape[1]
        thumb_height = max(1, int(image.shape[0] * scale))
        thumbs.append(cv2.resize(image, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA))

    if not thumbs:
        return

    rows = int(math.ceil(len(thumbs) / cols))
    thumb_height = max(thumb.shape[0] for thumb in thumbs)
    sheet = np.zeros((rows * thumb_height, cols * thumb_width, 3), dtype=np.uint8)
    sheet[:] = (30, 30, 30)

    for index, thumb in enumerate(thumbs):
        row = index // cols
        col = index % cols
        y = row * thumb_height
        x = col * thumb_width
        sheet[y : y + thumb.shape[0], x : x + thumb.shape[1]] = thumb

    cv2.imwrite(str(out_path), sheet)


def scan(args: argparse.Namespace) -> None:
    config = load_config(Path(args.config))
    video_path = Path(args.video) if args.video else config.video
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = Path(args.out)
    review_dir = out_dir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / source_fps if source_fps else 0.0
    sample_every = max(1, int(round(source_fps / args.sample_fps)))
    template = load_template(Path(args.me_template)) if args.me_template else None

    events: list[dict] = []
    candidates: list[dict] = []
    frame_index = 0
    saved_reviews = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % sample_every != 0:
            frame_index += 1
            continue

        time_seconds = frame_index / source_fps
        crop = config.crop
        crop_bgr = frame[crop.y : crop.y + crop.height, crop.x : crop.x + crop.width]
        if crop_bgr.shape[:2] != (crop.height, crop.width):
            raise RuntimeError(f"Crop is outside frame at {frame.shape[1]}x{frame.shape[0]}: {crop}")

        rows = find_killfeed_rows(crop_bgr)
        activity = max((row["score"] for row in rows), default=0.0)
        is_candidate = activity >= args.activity_threshold
        t_score = 0.0
        ocr_text = ""
        ocr_box = None
        should_record_candidate = is_candidate and event_is_separate(time_seconds, candidates, args.activity_cooldown)

        if should_record_candidate and template is not None:
            t_score, _ = template_score(crop_bgr, template)
        elif should_record_candidate and args.auto_ocr_me:
            t_score, ocr_text, ocr_box = ocr_me_score(crop_bgr, rows)

        is_death = is_candidate and t_score >= args.template_threshold

        if should_record_candidate:
            image = ""
            if saved_reviews < args.max_review_images:
                image_path = review_dir / f"activity_{len(candidates) + 1:03d}_{time_seconds:08.2f}.png"
                save_crop(image_path, crop_bgr, format_time(time_seconds), activity)
                image = str(image_path)
                saved_reviews += 1
            candidates.append(
                {
                    "time": format_time(time_seconds),
                    "time_seconds": round(time_seconds, 3),
                    "score": round(activity, 5),
                    "template_score": round(t_score, 5),
                    "image": image,
                }
            )

        if is_death and event_is_separate(time_seconds, events, args.death_cooldown):
            image_path = review_dir / f"death_{len(events) + 1:03d}_{time_seconds:08.2f}.png"
            if args.auto_ocr_me and template is None:
                save_ocr_debug(image_path, crop_bgr, ocr_box, ocr_text)
            else:
                save_crop(image_path, crop_bgr, f"DEATH {format_time(time_seconds)}", t_score)
            events.append(
                {
                    "time": format_time(time_seconds),
                    "time_seconds": round(time_seconds, 3),
                    "score": round(activity, 5),
                    "template_score": round(t_score, 5),
                    "image": str(image_path),
                }
            )

        frame_index += 1

    cap.release()
    write_outputs(out_dir, events, candidates)

    print(f"Video: {video_path}")
    print(f"Duration: {format_time(duration)} at {source_fps:.2f} fps")
    print(f"Crop: {config.crop.width}x{config.crop.height}+{config.crop.x}+{config.crop.y}")
    print(f"Activity candidates: {len(candidates)} -> {out_dir / 'killfeed_activity.csv'}")
    if template is None:
        if args.auto_ocr_me:
            print(f"Death events from automatic OCR: {len(events)} -> {out_dir / 'death_timestamps.csv'}")
        else:
            print("Death events: 0, because automatic OCR was disabled and no --me-template was provided")
    else:
        print(f"Death events: {len(events)} -> {out_dir / 'death_timestamps.csv'}")

    if args.viewer:
        run_viewer_server(video_path, events, out_dir, args.viewer_port)


def ocr_whole_crop_for_me(crop_bgr: np.ndarray) -> tuple[bool, str]:
    # OCR the whole kill-feed crop. This is intentionally simpler than row
    # detection and matches the "screenshot every second, look for Me" workflow.
    text_band = crop_bgr[30:125, :]
    combined = ocr_image(text_band, psm=6)
    return text_mentions_me(combined), combined


def simple_ocr_region(crop_bgr: np.ndarray) -> np.ndarray:
    return crop_bgr[30:126, :]


def killfeed_band_crop(crop: Crop) -> Crop:
    return Crop(x=crop.x, y=crop.y + 30, width=crop.width, height=96)


def find_right_side_me_badge(
    crop_bgr: np.ndarray,
    template_bgr: np.ndarray | None = None,
    template_threshold: float = 0.7,
) -> tuple[bool, tuple[int, int, int, int] | None, float]:
    band = simple_ocr_region(crop_bgr)
    return find_right_side_me_badge_in_band(band, template_bgr, template_threshold)


def find_right_side_me_badge_in_band(
    band_bgr: np.ndarray,
    template_bgr: np.ndarray | None = None,
    template_threshold: float = 0.7,
) -> tuple[bool, tuple[int, int, int, int] | None, float]:

    if template_bgr is not None:
        band_gray = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2GRAY)
        template_gray = template_bgr if len(template_bgr.shape) == 2 else cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
        search_x = 250
        search = band_gray[:, search_x:]
        if search.shape[0] >= template_gray.shape[0] and search.shape[1] >= template_gray.shape[1]:
            result = cv2.matchTemplate(search, template_gray, cv2.TM_CCOEFF_NORMED)
            _, max_score, _, max_loc = cv2.minMaxLoc(result)
            x, y = max_loc[0] + search_x, max_loc[1]
            if x >= 260 and max_score >= template_threshold:
                return True, (x, y, template_gray.shape[1], template_gray.shape[0]), float(max_score)

        return False, None, 0.0

    hsv = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    mask = ((hue > 40) & (hue < 100) & (saturation > 55) & (value > 80)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    merged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        fill_ratio = area / float(w * h) if w and h else 0.0

        # The victim-side "Me" badge is a small teal rectangle near the far
        # right of the kill-feed row. Larger teal bars are usually player names
        # or killer-side entries, not the victim badge.
        if x >= 285 and 20 <= w <= 50 and 16 <= h <= 32 and fill_ratio >= 0.45:
            return True, (x, y, w, h), 1.0

    return False, None, 0.0


def learn_me_badge_template(video_path: Path, config: Config, seconds: float, out_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(seconds * fps)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame at {seconds:.2f}s from {video_path}")

    crop = config.crop
    crop_bgr = frame[crop.y : crop.y + crop.height, crop.x : crop.x + crop.width]
    band = simple_ocr_region(crop_bgr)

    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    mask = ((hue > 40) & (hue < 100) & (saturation > 55) & (value > 80)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    merged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        fill_ratio = area / float(w * h) if w and h else 0.0
        if x >= 285 and 20 <= w <= 50 and 16 <= h <= 32 and fill_ratio >= 0.45:
            candidates.append((x, y, w, h, area))

    if not candidates:
        raise RuntimeError(f"Could not learn a right-side Me badge at {format_time(seconds)}")

    x, y, w, h, _ = sorted(candidates, key=lambda item: item[0], reverse=True)[0]
    pad_x = 4
    pad_y = 4
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(band.shape[1], x + w + pad_x)
    y2 = min(band.shape[0], y + h + pad_y)
    template = band[y1:y2, x1:x2]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), template)
    return template


def scan_seconds(args: argparse.Namespace) -> None:
    config = load_config(Path(args.config))
    video_path = Path(args.video) if args.video else config.video
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = Path(args.out)
    review_dir = out_dir / "second_review"
    out_dir.mkdir(parents=True, exist_ok=True)

    events: list[dict] = []
    all_rows: list[dict] = []
    step = max(args.every_seconds, 0.1)
    duration = probe_duration(video_path)
    end_time = min(args.end, duration) if args.end else duration
    template_path = Path(args.me_badge_template)
    if template_path.exists():
        me_badge_template = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)
    else:
        me_badge_template = cv2.cvtColor(
            learn_me_badge_template(video_path, config, args.learn_me_at, template_path),
            cv2.COLOR_BGR2GRAY,
        )
    if me_badge_template is None:
        raise RuntimeError(f"Could not read or learn Me badge template: {template_path}")

    if args.save_review or args.save_all:
        review_dir.mkdir(parents=True, exist_ok=True)

    frame_count = 0

    def scan_crop(crop_bgr: np.ndarray, current_time: float) -> None:
        nonlocal frame_count
        frame_count += 1
        if current_time > end_time + 0.001:
            return

        is_band_only = crop_bgr.shape[0] == killfeed_band_crop(config.crop).height
        band_bgr = crop_bgr if is_band_only else simple_ocr_region(crop_bgr)
        activity = row_activity_score_band(band_bgr) if is_band_only else row_activity_score(crop_bgr)
        if args.ocr_text:
            text = ocr_image(band_bgr, psm=6) if is_band_only else ocr_whole_crop_for_me(crop_bgr)[1]
            found_text = text_mentions_me(text)
        else:
            found_text, text = False, ""
        if is_band_only:
            found_badge, badge_box, badge_score = find_right_side_me_badge_in_band(
                band_bgr,
                template_bgr=me_badge_template,
                template_threshold=args.badge_threshold,
            )
        else:
            found_badge, badge_box, badge_score = find_right_side_me_badge(
                crop_bgr,
                template_bgr=me_badge_template,
                template_threshold=args.badge_threshold,
            )
        found = found_badge

        image = ""
        if args.save_all or (found and args.save_review):
            image_path = review_dir / f"second_{current_time:08.2f}.png"
            save_ocr_debug(image_path, band_bgr, badge_box, text if text else "-")
            image = str(image_path)

        if args.write_samples:
            all_rows.append(
                {
                    "time": format_time(current_time),
                    "time_seconds": round(current_time, 3),
                    "found_me": found,
                    "found_text": found_text,
                    "found_badge": found_badge,
                    "activity_score": round(activity, 5),
                    "template_score": round(badge_score, 5),
                    "ocr_text": " ".join(text.split()),
                    "image": image,
                }
            )

        if found and event_is_separate(current_time, events, args.cooldown):
            events.append(
                {
                    "time": format_time(current_time),
                    "time_seconds": round(current_time, 3),
                    "score": round(activity, 5),
                    "template_score": round(badge_score, 5),
                    "image": image,
                }
            )

    if args.frames_dir or args.keep_frames or args.reuse_frames:
        frames_dir = Path(args.frames_dir) if args.frames_dir else out_dir / "sampled_frames"
        if frames_dir.exists() and not args.reuse_frames:
            shutil.rmtree(frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)

        if not args.reuse_frames:
            extract_sampled_crops(
                video_path=video_path,
                crop=config.crop,
                frames_dir=frames_dir,
                start=args.start,
                end=end_time,
                every_seconds=step,
            )

        frame_paths = sorted(frames_dir.glob("frame_*.png"))
        if not frame_paths:
            raise RuntimeError(f"No sampled frames found in {frames_dir}")

        for index, frame_path in enumerate(frame_paths):
            current_time = args.start + (index * step)
            if current_time > end_time + 0.001:
                break
            crop_bgr = cv2.imread(str(frame_path))
            if crop_bgr is None:
                continue
            scan_crop(crop_bgr, current_time)
        frame_source_message = f"{frame_count} -> {frames_dir}"
    else:
        for index, crop_bgr in enumerate(
            iter_sampled_crops_raw(
                video_path=video_path,
                crop=killfeed_band_crop(config.crop),
                start=args.start,
                end=end_time,
                every_seconds=step,
            )
        ):
            current_time = args.start + (index * step)
            if current_time > end_time + 0.001:
                break
            scan_crop(crop_bgr, current_time)
        frame_source_message = f"{frame_count} raw pipe"

    (out_dir / "death_timestamps.json").write_text(json.dumps(events, indent=2) + "\n")
    with (out_dir / "death_timestamps.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["time", "time_seconds", "score", "template_score", "image"])
        writer.writeheader()
        writer.writerows(events)

    if args.write_samples:
        with (out_dir / "scan_samples.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "time",
                    "time_seconds",
                    "found_me",
                    "found_text",
                    "found_badge",
                    "activity_score",
                    "template_score",
                    "ocr_text",
                    "image",
                ],
            )
            writer.writeheader()
            writer.writerows(all_rows)

    if args.refine_step > 0 and events:
        events = refine_events(
            events=events,
            video_path=video_path,
            crop=killfeed_band_crop(config.crop),
            template_gray=me_badge_template,
            threshold=args.badge_threshold,
            search_radius=step,
            refine_step=args.refine_step,
            cooldown=args.cooldown,
            out_dir=out_dir,
            save_review=args.save_review,
        )
        (out_dir / "death_timestamps.json").write_text(json.dumps(events, indent=2) + "\n")
        with (out_dir / "death_timestamps.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["time", "time_seconds", "score", "template_score", "image"])
            writer.writeheader()
            writer.writerows(events)

    print(f"Video: {video_path}")
    print(f"Duration: {format_time(duration)}")
    print(f"Sampled every {step:.2f}s from {format_time(args.start)} to {format_time(end_time)}")
    print(f"Sampled frames: {frame_source_message}")
    print(f"Me badge template: {template_path}")
    print(f"Found right-side 'Me' badge timestamps: {len(events)} -> {out_dir / 'death_timestamps.csv'}")
    if args.refine_step > 0:
        print(f"Refinement: +/-{step:.2f}s at {args.refine_step:.2f}s steps")
    if args.write_samples:
        print(f"Sample details: {out_dir / 'scan_samples.csv'}")

    if args.viewer:
        run_viewer_server(video_path, events, out_dir, args.viewer_port)


def refine_events(
    events: list[dict],
    video_path: Path,
    crop: Crop,
    template_gray: np.ndarray,
    threshold: float,
    search_radius: float,
    refine_step: float,
    cooldown: float,
    out_dir: Path,
    save_review: bool,
) -> list[dict]:
    refined: list[dict] = []
    review_dir = out_dir / "refined_review"
    if save_review:
        review_dir.mkdir(parents=True, exist_ok=True)

    for event in events:
        coarse_time = float(event["time_seconds"])
        start = max(0.0, coarse_time - search_radius)
        end = coarse_time + search_radius
        best_event = None

        for index, band_bgr in enumerate(
            iter_sampled_crops_raw(
                video_path=video_path,
                crop=crop,
                start=start,
                end=end,
                every_seconds=refine_step,
            )
        ):
            current_time = start + (index * refine_step)
            found, badge_box, badge_score = find_right_side_me_badge_in_band(
                band_bgr,
                template_bgr=template_gray,
                template_threshold=threshold,
            )
            if not found:
                continue

            if best_event is None:
                image = ""
                if save_review:
                    image_path = review_dir / f"death_{len(refined) + 1:03d}_{current_time:08.2f}.png"
                    save_ocr_debug(image_path, band_bgr, badge_box, "-")
                    image = str(image_path)

                best_event = {
                    "time": format_time(current_time),
                    "time_seconds": round(current_time, 3),
                    "score": round(row_activity_score_band(band_bgr), 5),
                    "template_score": round(badge_score, 5),
                    "image": image,
                }

        if best_event is None:
            best_event = event

        refined.append(best_event)

    return refined


def probe_duration(video_path: Path) -> float:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    return float(completed.stdout.strip())


def extract_sampled_crops(
    video_path: Path,
    crop: Crop,
    frames_dir: Path,
    start: float,
    end: float,
    every_seconds: float,
) -> None:
    fps = 1.0 / every_seconds
    duration = max(0.0, end - start)
    vf = f"fps={fps:.8f},crop={crop.width}:{crop.height}:{crop.x}:{crop.y}"
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
    ]
    if start > 0:
        command += ["-ss", f"{start:.3f}"]
    command += ["-i", str(video_path)]
    if duration > 0:
        command += ["-t", f"{duration:.3f}"]
    command += ["-vf", vf, str(frames_dir / "frame_%06d.png")]
    subprocess.run(command, check=True)


def iter_sampled_crops_raw(
    video_path: Path,
    crop: Crop,
    start: float,
    end: float,
    every_seconds: float,
):
    fps = 1.0 / every_seconds
    duration = max(0.0, end - start)
    vf = f"fps={fps:.8f},crop={crop.width}:{crop.height}:{crop.x}:{crop.y},format=bgr24"
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
    ]
    if start > 0:
        command += ["-ss", f"{start:.3f}"]
    command += ["-i", str(video_path)]
    if duration > 0:
        command += ["-t", f"{duration:.3f}"]
    command += ["-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]

    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    if process.stdout is None:
        raise RuntimeError("Could not open ffmpeg stdout pipe")

    frame_size = crop.width * crop.height * 3
    try:
        while True:
            chunk = process.stdout.read(frame_size)
            if not chunk:
                break
            if len(chunk) != frame_size:
                break
            frame = np.frombuffer(chunk, dtype=np.uint8).reshape((crop.height, crop.width, 3))
            yield frame
    finally:
        process.stdout.close()
        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(f"ffmpeg raw frame extraction failed with exit code {return_code}")


def extract_template(args: argparse.Namespace) -> None:
    config = load_config(Path(args.config))
    source = cv2.imread(str(args.image))
    if source is None:
        raise ValueError(f"Could not read image: {args.image}")

    x, y, w, h = [int(part) for part in args.box.split(",")]
    template = source[y : y + h, x : x + w]
    if template.size == 0:
        raise ValueError(f"Template box is outside image: {args.box}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), template)
    print(f"Wrote template: {out}")
    print(f"Use it with: uv run python detect_killfeed.py scan --me-template {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect Valorant kill-feed activity and death timestamps.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan_parser = subparsers.add_parser("scan", help="Scan a VOD using the configured kill-feed crop.")
    scan_parser.add_argument("--config", default="killfeed_crop_config.json")
    scan_parser.add_argument("--video", default="")
    scan_parser.add_argument("--out", default="killfeed_output")
    scan_parser.add_argument("--sample-fps", type=float, default=4.0)
    scan_parser.add_argument("--activity-threshold", type=float, default=0.45)
    scan_parser.add_argument("--activity-cooldown", type=float, default=3.0)
    scan_parser.add_argument("--death-cooldown", type=float, default=4.0)
    scan_parser.add_argument("--max-review-images", type=int, default=80)
    scan_parser.add_argument("--me-template", default="")
    scan_parser.add_argument("--template-threshold", type=float, default=0.72)
    scan_parser.add_argument("--auto-ocr-me", action=argparse.BooleanOptionalAction, default=True)
    scan_parser.add_argument("--viewer", action=argparse.BooleanOptionalAction, default=True)
    scan_parser.add_argument("--viewer-port", type=int, default=8000)
    scan_parser.set_defaults(func=scan)

    seconds_parser = subparsers.add_parser("scan-seconds", help="Fast-scan sampled kill-feed crops for the right-side Me badge.")
    seconds_parser.add_argument("--config", default="killfeed_crop_config.json")
    seconds_parser.add_argument("--video", default="")
    seconds_parser.add_argument("--out", default="killfeed_second_output")
    seconds_parser.add_argument("--every-seconds", type=float, default=1.0)
    seconds_parser.add_argument("--start", type=float, default=0.0)
    seconds_parser.add_argument("--end", type=float, default=0.0)
    seconds_parser.add_argument("--cooldown", type=float, default=8.0)
    seconds_parser.add_argument("--activity-threshold", type=float, default=0.45)
    seconds_parser.add_argument("--me-badge-template", default="templates/auto_me_badge.png")
    seconds_parser.add_argument("--learn-me-at", type=float, default=31.0)
    seconds_parser.add_argument("--badge-threshold", type=float, default=0.7)
    seconds_parser.add_argument("--refine-step", type=float, default=0.0)
    seconds_parser.add_argument("--ocr-text", action="store_true")
    seconds_parser.add_argument("--save-review", action="store_true")
    seconds_parser.add_argument("--save-all", action="store_true")
    seconds_parser.add_argument("--write-samples", action="store_true")
    seconds_parser.add_argument("--frames-dir", default="")
    seconds_parser.add_argument("--keep-frames", action="store_true")
    seconds_parser.add_argument("--reuse-frames", action="store_true")
    seconds_parser.add_argument("--viewer", action=argparse.BooleanOptionalAction, default=True)
    seconds_parser.add_argument("--viewer-port", type=int, default=8000)
    seconds_parser.set_defaults(func=scan_seconds)

    template_parser = subparsers.add_parser("extract-template", help="Crop a small template from a review image.")
    template_parser.add_argument("image", help="Review image path to crop from.")
    template_parser.add_argument("--box", required=True, help="x,y,width,height inside the review image.")
    template_parser.add_argument("--out", default="me_template.png")
    template_parser.add_argument("--config", default="killfeed_crop_config.json")
    template_parser.set_defaults(func=extract_template)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
