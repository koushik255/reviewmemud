const state = {
  vod: null,
  events: [],
  duration: 0,
  scanning: false,
  dependenciesReady: false
};

const chooseButton = document.getElementById('choose-vod');
const scanButton = document.getElementById('scan-vod');
const cancelButton = document.getElementById('cancel-scan');
const video = document.getElementById('vod-player');
const timeline = document.getElementById('timeline');
const deathList = document.getElementById('death-list');
const statusText = document.getElementById('status');
const deathCount = document.getElementById('death-count');
const scanLog = document.getElementById('scan-log');
const vodName = document.getElementById('vod-name');
const dependencyPanel = document.getElementById('dependency-panel');
const dependencySummary = document.getElementById('dependency-summary');
const refreshDepsButton = document.getElementById('refresh-deps');

window.reviewApi.onScanLog((text) => {
  scanLog.textContent += text;
  scanLog.scrollTop = scanLog.scrollHeight;
});

refreshDepsButton.addEventListener('click', () => {
  refreshDependencies();
});

chooseButton.addEventListener('click', async () => {
  const vod = await window.reviewApi.chooseVod();
  if (!vod) return;

  state.vod = vod;
  state.events = [];
  video.src = vod.url;
  vodName.textContent = vod.name;
  scanLog.textContent = '';
  setStatus('Ready to scan');
  updateButtonState();
  renderEvents();
});

scanButton.addEventListener('click', async () => {
  if (!state.vod || state.scanning) return;

  setScanning(true);
  scanLog.textContent = '';
  setStatus('Scanning VOD...');

  try {
    const result = await window.reviewApi.startScan({
      videoPath: state.vod.path,
      everySeconds: 1,
      refineStep: 0
    });

    state.events = Array.isArray(result.events) ? result.events : [];
    if (Number(result.duration) > 0) {
      state.duration = Number(result.duration);
    }
    setStatus(`Scan complete: ${state.events.length} deaths found`);
    renderEvents();
  } catch (error) {
    setStatus(error.message || 'Scan failed');
  } finally {
    setScanning(false);
  }
});

cancelButton.addEventListener('click', async () => {
  await window.reviewApi.cancelScan();
  setStatus('Scan canceled');
  setScanning(false);
});

video.addEventListener('loadedmetadata', () => {
  state.duration = Number.isFinite(video.duration) ? video.duration : state.duration;
  renderTimeline();
});

video.addEventListener('durationchange', () => {
  state.duration = Number.isFinite(video.duration) ? video.duration : state.duration;
  renderTimeline();
});

video.addEventListener('timeupdate', () => {
  let active = null;
  for (const event of state.events) {
    const delta = Math.abs(Number(event.time_seconds) - video.currentTime);
    if (delta <= 2 && (!active || delta < active.delta)) {
      active = { event, delta };
    }
  }
  highlightEvent(active ? active.event : null);
});

function setScanning(scanning) {
  state.scanning = scanning;
  chooseButton.disabled = scanning;
  cancelButton.disabled = !scanning;
  updateButtonState();
}

function setStatus(text) {
  statusText.textContent = text;
}

function updateButtonState() {
  scanButton.disabled = state.scanning || !state.vod || !state.dependenciesReady;
}

function seekTo(event) {
  video.currentTime = Number(event.time_seconds) || 0;
  const play = video.play();
  if (play && typeof play.catch === 'function') {
    play.catch(() => {});
  }
  highlightEvent(event);
}

function renderEvents() {
  deathList.innerHTML = '';
  deathCount.textContent = `${state.events.length} deaths`;
  renderTimeline();

  if (!state.events.length) {
    const empty = document.createElement('div');
    empty.className = 'empty';
    empty.textContent = state.vod ? 'Scan this VOD to populate deaths.' : 'Choose a VOD first.';
    deathList.appendChild(empty);
    return;
  }

  for (const [index, event] of state.events.entries()) {
    const row = document.createElement('button');
    row.type = 'button';
    row.className = 'death-row';
    row.dataset.seconds = String(event.time_seconds);
    row.innerHTML = `
      <span class="death-time">${event.time}</span>
      <span class="death-meta">Death ${index + 1} - match ${formatScore(event.template_score)}</span>
    `;
    row.addEventListener('click', () => seekTo(event));
    deathList.appendChild(row);
  }
}

function renderTimeline() {
  timeline.innerHTML = '';
  const maxEventTime = state.events.reduce((max, event) => Math.max(max, Number(event.time_seconds) || 0), 0);
  const duration = state.duration > 0 ? state.duration : maxEventTime;
  if (!duration) return;

  for (const [index, event] of state.events.entries()) {
    const seconds = Number(event.time_seconds) || 0;
    const marker = document.createElement('button');
    marker.type = 'button';
    marker.className = 'marker';
    marker.style.left = `${Math.max(0, Math.min(100, (seconds / duration) * 100))}%`;
    marker.title = `Death ${index + 1} at ${event.time}`;
    marker.addEventListener('click', () => seekTo(event));
    timeline.appendChild(marker);
  }
}

function highlightEvent(event) {
  const seconds = event ? Number(event.time_seconds) : null;
  for (const row of deathList.querySelectorAll('.death-row')) {
    row.classList.toggle('active', seconds !== null && Math.abs(Number(row.dataset.seconds) - seconds) < 0.01);
  }
}

function formatScore(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(3) : '-';
}

async function refreshDependencies() {
  dependencySummary.textContent = 'Checking scanner dependencies...';
  dependencyPanel.classList.remove('ready', 'blocked');
  refreshDepsButton.disabled = true;

  try {
    const dependencies = await window.reviewApi.checkDependencies();
    state.dependenciesReady = Boolean(dependencies.ready);
    dependencyPanel.classList.toggle('ready', state.dependenciesReady);
    dependencyPanel.classList.toggle('blocked', !state.dependenciesReady);
    dependencySummary.textContent = dependencyText(dependencies);
  } catch (error) {
    state.dependenciesReady = false;
    dependencyPanel.classList.add('blocked');
    dependencySummary.textContent = error.message || 'Could not check scanner dependencies.';
  } finally {
    refreshDepsButton.disabled = false;
    updateButtonState();
  }
}

function dependencyText(dependencies) {
  if (dependencies.ready) {
    const runner = dependencies.uv.available ? 'uv' : (dependencies.python.hasModules ? 'python' : 'py -3');
    return `Scanner ready: ${runner}, ffmpeg, and ffprobe found.`;
  }

  const missing = [];
  if (!dependencies.uv.available && !dependencies.python.hasModules && !dependencies.py.hasModules) {
    missing.push('uv or Python with numpy/opencv-python');
  }
  if (!dependencies.ffmpeg.available) missing.push('ffmpeg');
  if (!dependencies.ffprobe.available) missing.push('ffprobe');
  if (!dependencies.assets.detector) missing.push('detector file');
  if (!dependencies.assets.config) missing.push('crop config');
  if (!dependencies.assets.template) missing.push('Me badge template');

  return `Scanner not ready: ${missing.join(', ')} missing.`;
}

refreshDependencies();
