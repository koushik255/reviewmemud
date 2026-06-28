# ReviewMeMud

ReviewMeMud is an Electron desktop app for scanning full Valorant VODs and
jumping straight to detected deaths. The desktop app plays the selected video
directly from disk and runs the Python detector in the background.

## Windows Requirements

Install these on the Windows device that will run the app:

- Node.js 20 or newer
- Python 3.11 or newer
- `uv`, recommended for Python dependency setup
- `ffmpeg` and `ffprobe`

Recommended Windows install commands:

```powershell
winget install OpenJS.NodeJS.LTS
winget install Python.Python.3.12
winget install astral-sh.uv
winget install Gyan.FFmpeg
```

Close and reopen PowerShell after installing these so `node`, `npm`, `uv`,
`python`, `ffmpeg`, and `ffprobe` are available on `PATH`.

## First Run On Windows

From the project folder:

```bash
uv sync
npm install
npm run verify
```

Then start the desktop app:

```bash
npm start
```

Use **Choose VOD**, select a full match recording, then press **Scan**. When
the scan finishes, the death list and timeline markers appear next to the
video player.

The app checks for `uv` or Python, `ffmpeg`, and `ffprobe` at startup and
disables scanning until the backend is ready. Scan output and `uv` runtime
files are stored in the app user-data directory, not beside the installed app
files.

## Build On Windows

Build an unpacked Windows app:

```bash
npm run package:win
```

The output is:

```text
dist/win-unpacked/ReviewMeMud.exe
```

Build a Windows installer:

```bash
npm run package:win-installer
```

For Windows ARM64:

```bash
npm run package:win-arm64
```

## Development On macOS

You can run the Electron app on macOS for development:

```bash
uv sync
npm install
npm run verify
npm start
```

You do not need to build the Windows app on macOS. If you do want to check the
cross-build output, `npm run package:win` creates an unpacked Windows x64 app,
but the `.exe` cannot be run on macOS.

## Troubleshooting

If `npm run verify` fails on Windows:

- Missing `ffmpeg` or `ffprobe`: install FFmpeg and reopen PowerShell.
- Missing `uv`: install `uv`, or install Python packages manually.
- Missing Python modules without `uv`: run `pip install numpy opencv-python`.
- App opens but Scan is disabled: click **Refresh** in the dependency status
  bar after fixing the missing tool.

If video playback fails, use an MP4 recording encoded with H.264/AAC. Electron
can play common MP4 files directly from disk.

## CLI Scanner

The Electron app uses this command internally:

```bash
uv run python detect_killfeed.py scan-seconds --video vod.mp4 --summary-json
```

Outputs:

- `killfeed_second_output/death_timestamps.csv`: detected death timestamps.
- `killfeed_second_output/death_timestamps.json`: same data as JSON.

Optional debug flags:

```bash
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
