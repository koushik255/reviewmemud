const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('reviewApi', {
  chooseVod: () => ipcRenderer.invoke('vod:choose'),
  checkDependencies: () => ipcRenderer.invoke('deps:check'),
  startScan: (options) => ipcRenderer.invoke('scan:start', options),
  cancelScan: () => ipcRenderer.invoke('scan:cancel'),
  onScanLog: (callback) => {
    const listener = (_event, text) => callback(text);
    ipcRenderer.on('scan:log', listener);
    return () => ipcRenderer.removeListener('scan:log', listener);
  }
});
