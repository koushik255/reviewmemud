#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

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


def event_is_separate(time_seconds: float, events: list[dict], cooldown_seconds: float) -> bool:
    return not events or time_seconds - float(events[-1]["time_seconds"]) >= cooldown_seconds


def save_badge_debug(path: Path, crop_bgr: np.ndarray, box: tuple[int, int, int, int] | None) -> None:
    annotated = crop_bgr.copy()
    if box is not None:
        x, y, w, h = box
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 255), 2)
    cv2.imwrite(str(path), annotated)


def killfeed_band_region(crop_bgr: np.ndarray) -> np.ndarray:
    return crop_bgr[30:126, :]


def killfeed_band_crop(crop: Crop) -> Crop:
    return Crop(x=crop.x, y=crop.y + 30, width=crop.width, height=96)


def find_right_side_me_badge(
    crop_bgr: np.ndarray,
    template_bgr: np.ndarray | None = None,
    template_threshold: float = 0.7,
) -> tuple[bool, tuple[int, int, int, int] | None, float]:
    band = killfeed_band_region(crop_bgr)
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
    band = killfeed_band_region(crop_bgr)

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
        band_bgr = crop_bgr if is_band_only else killfeed_band_region(crop_bgr)
        activity = row_activity_score_band(band_bgr) if is_band_only else row_activity_score(crop_bgr)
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
            save_badge_debug(image_path, band_bgr, badge_box)
            image = str(image_path)

        if args.write_samples:
            all_rows.append(
                {
                    "time": format_time(current_time),
                    "time_seconds": round(current_time, 3),
                    "found_me": found,
                    "found_badge": found_badge,
                    "activity_score": round(activity, 5),
                    "template_score": round(badge_score, 5),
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
                    "found_badge",
                    "activity_score",
                    "template_score",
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

    if args.summary_json:
        print(
            json.dumps(
                {
                    "video": str(video_path.resolve()),
                    "out_dir": str(out_dir.resolve()),
                    "duration": duration,
                    "events": events,
                    "death_timestamps_json": str((out_dir / "death_timestamps.json").resolve()),
                    "death_timestamps_csv": str((out_dir / "death_timestamps.csv").resolve()),
                }
            )
        )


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
                    save_badge_debug(image_path, band_bgr, badge_box)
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
    print(f"Use it with: uv run python detect_killfeed.py scan-seconds --me-badge-template {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect Valorant kill-feed activity and death timestamps.")
    subparsers = parser.add_subparsers(dest="command", required=True)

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
    seconds_parser.add_argument("--save-review", action="store_true")
    seconds_parser.add_argument("--save-all", action="store_true")
    seconds_parser.add_argument("--write-samples", action="store_true")
    seconds_parser.add_argument("--frames-dir", default="")
    seconds_parser.add_argument("--keep-frames", action="store_true")
    seconds_parser.add_argument("--reuse-frames", action="store_true")
    seconds_parser.add_argument("--summary-json", action="store_true")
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
