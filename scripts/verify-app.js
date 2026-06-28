const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');

const root = path.resolve(__dirname, '..');
const requiredFiles = [
  'detect_killfeed.py',
  'killfeed_crop_config.json',
  path.join('templates', 'auto_me_badge.png'),
  path.join('electron', 'main.js'),
  path.join('electron', 'preload.js'),
  path.join('electron', 'renderer', 'index.html'),
  path.join('electron', 'renderer', 'renderer.js'),
  path.join('electron', 'renderer', 'styles.css')
];

let failed = false;

for (const relativePath of requiredFiles) {
  const fullPath = path.join(root, relativePath);
  if (!fs.existsSync(fullPath)) {
    failed = true;
    console.error(`Missing required file: ${relativePath}`);
  }
}

const ffmpeg = commandExists('ffmpeg');
const ffprobe = commandExists('ffprobe');
const uv = commandExists('uv');
const python = pythonHasModules('python');
const py = process.platform === 'win32' ? pythonHasModules('py', ['-3']) : false;

if (!ffmpeg) {
  failed = true;
  console.error('Missing ffmpeg on PATH.');
}

if (!ffprobe) {
  failed = true;
  console.error('Missing ffprobe on PATH.');
}

if (!uv && !python && !py) {
  failed = true;
  console.error('Missing uv or Python with numpy and opencv-python installed.');
}

if (failed) {
  process.exit(1);
}

console.log('ReviewMeMud verification passed.');

function commandExists(command) {
  const probe = process.platform === 'win32' ? 'where' : 'which';
  const result = spawnSync(probe, [command], {
    stdio: 'ignore'
  });
  return result.status === 0;
}

function pythonHasModules(command, prefixArgs = []) {
  if (!commandExists(command)) return false;
  const result = spawnSync(command, [...prefixArgs, '-c', 'import cv2, numpy'], {
    encoding: 'utf8',
    windowsHide: true
  });
  return result.status === 0;
}
