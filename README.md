# Valorant Kill Feed Detector

This project analyzes `vod.mp4` using the locked top-right kill-feed crop in
`killfeed_crop_config.json`.

## Setup

Use `uv` for all Python dependencies:

```bash
uv sync
```

## Scan For Kill-Feed Activity

```bash
uv run python detect_killfeed.py scan
```

Outputs:

- `killfeed_output/killfeed_activity.csv`: likely kill-feed moments.
- `killfeed_output/review/*.png`: cropped review images around detected activity.
- `killfeed_output/review_contact_sheet.jpg`: a grid of the review images.
- `killfeed_output/death_timestamps.csv`: death events after a `Me` template is provided.
- A local VOD viewer, usually at `http://127.0.0.1:8000/`, with death
  markers on the timeline and a clickable timestamp list.

## Legacy OCR Scan

The older `scan` command still exists for kill-feed activity review and OCR
experiments:

```bash
uv run python detect_killfeed.py scan
```

For normal death detection, prefer the faster `scan-seconds` command below.

## Fast Death Scan

This mode streams one cropped kill-feed band per second from `ffmpeg` directly
into Python, then matches the learned right-side `Me` badge template. It does
not run OCR or write frame images by default.

```bash
uv run python detect_killfeed.py scan-seconds
```

Outputs:

- `killfeed_second_output/death_timestamps.csv`: detected death timestamps.
- `killfeed_second_output/death_timestamps.json`: same data as JSON.
- A local VOD viewer, usually at `http://127.0.0.1:8000/`, with death
  markers on the timeline and a clickable timestamp list. Press `Ctrl-C` in
  the terminal to stop it.

Optional debug flags:

```bash
# Write timestamps only and do not start the local viewer.
uv run python detect_killfeed.py scan-seconds --no-viewer

# Start the viewer on a specific port.
uv run python detect_killfeed.py scan-seconds --viewer-port 8080

# Save review images for detected deaths.
uv run python detect_killfeed.py scan-seconds --save-review

# Refine each detected timestamp by scanning nearby frames at 0.25s steps.
uv run python detect_killfeed.py scan-seconds --refine-step 0.25

# Keep extracted 1fps crop frames instead of using the raw pipe.
uv run python detect_killfeed.py scan-seconds --keep-frames

# Use a lower sample cadence. This may miss short-lived entries and does not
# always run faster because video decoding is the main cost.
uv run python detect_killfeed.py scan-seconds --every-seconds 2

# Write per-sample debug scores.
uv run python detect_killfeed.py scan-seconds --write-samples
```

## Current Crop

The selected crop is:

```text
crop=360:320:900:20
```

That came from `killfeed_crops_vertical/killfeed_vertical_tall_360x320.png`.
# reviewmemud
