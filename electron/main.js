const { app, BrowserWindow, dialog, ipcMain } = require('electron');
const { pathToFileURL } = require('url');
const path = require('path');
const fs = require('fs');
const { spawn, spawnSync } = require('child_process');

let mainWindow;
let activeScan = null;

function projectRoot() {
  return app.getAppPath();
}

function pythonScriptPath() {
  return path.join(projectRoot(), 'detect_killfeed.py');
}

function templatePath() {
  return path.join(projectRoot(), 'templates', 'auto_me_badge.png');
}

function configPath() {
  return path.join(projectRoot(), 'killfeed_crop_config.json');
}

function scannerRuntimeDir() {
  const runtimeDir = path.join(app.getPath('userData'), 'scanner-runtime');
  fs.mkdirSync(runtimeDir, { recursive: true });
  return runtimeDir;
}

function makeWindow() {
  mainWindow = new BrowserWindow({
    width: 1280,
    height: 820,
    minWidth: 960,
    minHeight: 640,
    title: 'ReviewMeMud',
    backgroundColor: '#101317',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false
    }
  });

  mainWindow.loadFile(path.join(__dirname, 'renderer', 'index.html'));
}

app.whenReady().then(() => {
  makeWindow();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      makeWindow();
    }
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

app.on('before-quit', () => {
  if (activeScan) {
    activeScan.kill();
    activeScan = null;
  }
});

ipcMain.handle('vod:choose', async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    title: 'Choose a VOD',
    properties: ['openFile'],
    filters: [
      { name: 'Video files', extensions: ['mp4', 'mov', 'mkv', 'avi', 'webm'] },
      { name: 'All files', extensions: ['*'] }
    ]
  });

  if (result.canceled || result.filePaths.length === 0) {
    return null;
  }

  const filePath = result.filePaths[0];
  return {
    path: filePath,
    name: path.basename(filePath),
    url: pathToFileURL(filePath).toString()
  };
});

ipcMain.handle('deps:check', async () => dependencyStatus());

ipcMain.handle('scan:start', async (_event, options) => {
  if (activeScan) {
    throw new Error('A scan is already running.');
  }

  const videoPath = options && options.videoPath;
  if (!videoPath || !fs.existsSync(videoPath)) {
    throw new Error('Choose a VOD before scanning.');
  }

  const dependencies = dependencyStatus();
  if (!dependencies.ready) {
    throw new Error(dependencyErrorMessage(dependencies));
  }

  const runId = new Date().toISOString().replace(/[:.]/g, '-');
  const outDir = path.join(app.getPath('userData'), 'runs', runId);
  fs.mkdirSync(outDir, { recursive: true });

  const args = [
    pythonScriptPath(),
    'scan-seconds',
    '--config',
    configPath(),
    '--video',
    videoPath,
    '--out',
    outDir,
    '--me-badge-template',
    templatePath(),
    '--summary-json'
  ];

  if (options && Number(options.refineStep) > 0) {
    args.push('--refine-step', String(Number(options.refineStep)));
  }

  if (options && Number(options.everySeconds) > 0) {
    args.push('--every-seconds', String(Number(options.everySeconds)));
  }

  const scanner = scannerCommand(args);

  return runScanner(scanner.command, scanner.args, outDir);
});

ipcMain.handle('scan:cancel', async () => {
  if (!activeScan) {
    return false;
  }

  activeScan.kill();
  activeScan = null;
  return true;
});

function runScanner(command, args, outDir) {
  return new Promise((resolve, reject) => {
    const runtimeDir = scannerRuntimeDir();
    const child = spawn(command, args, {
      cwd: runtimeDir,
      windowsHide: true,
      env: scannerEnvironment(runtimeDir)
    });

    activeScan = child;
    let stdout = '';
    let stderr = '';

    child.stdout.on('data', (chunk) => {
      const text = chunk.toString();
      stdout += text;
      mainWindow.webContents.send('scan:log', text);
    });

    child.stderr.on('data', (chunk) => {
      const text = chunk.toString();
      stderr += text;
      mainWindow.webContents.send('scan:log', text);
    });

    child.on('error', (error) => {
      activeScan = null;
      reject(new Error(`Could not start scanner: ${error.message}`));
    });

    child.on('close', (code, signal) => {
      activeScan = null;
      if (signal) {
        reject(new Error(`Scan stopped: ${signal}`));
        return;
      }
      if (code !== 0) {
        reject(new Error(`Scan failed with exit code ${code}.\n${stderr || stdout}`));
        return;
      }

      try {
        resolve(readScanSummary(stdout, outDir));
      } catch (error) {
        reject(error);
      }
    });
  });
}

function scannerEnvironment(runtimeDir) {
  return {
    ...process.env,
    UV_PROJECT: projectRoot(),
    UV_PROJECT_ENVIRONMENT: path.join(runtimeDir, '.venv'),
    UV_CACHE_DIR: path.join(runtimeDir, 'uv-cache')
  };
}

function scannerCommand(args) {
  const dependencies = dependencyStatus();
  if (dependencies.uv.available) {
    return { command: 'uv', args: ['run', 'python', ...args] };
  }

  if (dependencies.python.available && dependencies.python.hasModules) {
    return { command: 'python', args };
  }

  if (process.platform === 'win32' && dependencies.py.available && dependencies.py.hasModules) {
    return { command: 'py', args: ['-3', ...args] };
  }

  throw new Error(dependencyErrorMessage(dependencies));
}

function commandExists(command) {
  const probe = process.platform === 'win32' ? 'where' : 'which';
  const result = spawnSync(probe, [command], {
    stdio: 'ignore'
  });
  return result.status === 0;
}

function dependencyStatus() {
  const uv = { available: commandExists('uv') };
  const python = pythonStatus('python', []);
  const py = process.platform === 'win32' ? pythonStatus('py', ['-3']) : { available: false, hasModules: false };
  const ffmpeg = { available: commandExists('ffmpeg') };
  const ffprobe = { available: commandExists('ffprobe') };
  const assets = {
    detector: fs.existsSync(pythonScriptPath()),
    config: fs.existsSync(configPath()),
    template: fs.existsSync(templatePath())
  };

  const hasRunnablePython = uv.available || python.hasModules || py.hasModules;
  return {
    ready: hasRunnablePython && ffmpeg.available && ffprobe.available && assets.detector && assets.config && assets.template,
    uv,
    python,
    py,
    ffmpeg,
    ffprobe,
    assets
  };
}

function pythonStatus(command, prefixArgs) {
  if (!commandExists(command)) {
    return { available: false, hasModules: false };
  }

  const version = spawnSync(command, [...prefixArgs, '--version'], {
    encoding: 'utf8',
    windowsHide: true
  });
  const modules = spawnSync(command, [...prefixArgs, '-c', 'import cv2, numpy'], {
    encoding: 'utf8',
    windowsHide: true
  });

  return {
    available: true,
    version: (version.stdout || version.stderr || '').trim(),
    hasModules: modules.status === 0,
    moduleError: modules.status === 0 ? '' : (modules.stderr || modules.stdout || '').trim()
  };
}

function dependencyErrorMessage(dependencies) {
  const missing = [];
  if (!dependencies.uv.available && !dependencies.python.hasModules && !dependencies.py.hasModules) {
    missing.push('uv, or Python 3.11+ with numpy and opencv-python installed');
  }
  if (!dependencies.ffmpeg.available) missing.push('ffmpeg');
  if (!dependencies.ffprobe.available) missing.push('ffprobe');
  if (!dependencies.assets.detector) missing.push('detect_killfeed.py');
  if (!dependencies.assets.config) missing.push('killfeed_crop_config.json');
  if (!dependencies.assets.template) missing.push('templates/auto_me_badge.png');

  return `Scanner is not ready. Missing: ${missing.join(', ')}.`;
}

function readScanSummary(stdout, outDir) {
  const lines = stdout
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  const jsonLine = [...lines].reverse().find((line) => line.startsWith('{') && line.endsWith('}'));

  if (jsonLine) {
    return JSON.parse(jsonLine);
  }

  const eventsPath = path.join(outDir, 'death_timestamps.json');
  if (!fs.existsSync(eventsPath)) {
    throw new Error('Scan finished, but no death_timestamps.json file was written.');
  }

  return {
    out_dir: outDir,
    death_timestamps_json: eventsPath,
    events: JSON.parse(fs.readFileSync(eventsPath, 'utf8'))
  };
}
