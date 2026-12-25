// The camera source stays detached. Only the selected preview leaves the worker.
export function startDevice(config, facing, mode, onResult, onError) {
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  let worker, wakeLock, timer, watchdog, stopped = false;
  let lastCapture, frames, fps, clock, frameWidth, frameHeight;
  const interval = 1000 / Math.max(1, config.processing.max_fps);

  function stopPipeline() {
    clearTimeout(timer);
    clearTimeout(watchdog);
    worker?.terminate();
    worker = null;
  }

  function stop() {
    stopped = true;
    stopPipeline();
    video.srcObject?.getTracks().forEach(track => track.stop());
    video.srcObject = null;
    wakeLock?.release().catch(() => {});
  }

  function fail(message) {
    if (!stopped) onError(message);
  }

  async function capture(owner) {
    if (stopped || owner !== worker) return;
    if (video.readyState < 2 || video.paused) {
      timer = setTimeout(() => capture(owner), 100);
      return;
    }
    const time = performance.now();
    lastCapture = time;
    const width = Math.min(video.videoWidth, config.processing.target_width);
    const height = Math.max(1, Math.floor(video.videoHeight * width / video.videoWidth));
    try {
      if (frameWidth && (frameWidth !== width || frameHeight !== height)) {
        startPipeline();
        return;
      }
      frameWidth = width;
      frameHeight = height;
      const frame = await createImageBitmap(video, {resizeWidth: width, resizeHeight: height});
      if (stopped || owner !== worker) return frame.close();
      owner.postMessage({frame, time}, [frame]);
    } catch {
      if (owner === worker) fail('Camera capture failed. Restart the camera or try another browser.');
    }
  }

  function resetWatchdog() {
    clearTimeout(watchdog);
    watchdog = setTimeout(() => fail('Monitoring stalled. Tap Start camera to retry.'), 20000);
  }

  function receive(owner, data) {
    if (stopped || owner !== worker) {
      data.image?.close();
      return;
    }
    if (!data.error && data.mode !== mode) {
      data.image?.close();
      return fail('Unexpected detector input. Restart the camera.');
    }
    if (data.error) {
      fail(data.error === 'load' ? 'Could not load the detector. Check your connection and sign in again.'
                                : 'Detector failed. Restart the camera or try another browser.');
      return;
    }
    resetWatchdog();
    if (data.ready) {
      clock = performance.now();
      capture(owner);
      return;
    }
    const now = performance.now();
    frames++;
    if (now - clock >= 1000) {
      fps = (frames * 1000 / (now - clock)).toFixed(1);
      frames = 0;
      clock = now;
    }
    onResult(data.image, {...data.status, fps, latency_ms: Math.round(data.latency_ms)});
    if (stopped || owner !== worker) return;
    // Schedule only after the previous result. Slow devices never build up a frame queue.
    timer = setTimeout(() => capture(owner), Math.max(0, interval - (now - lastCapture)));
  }

  async function open() {
    if (!window.isSecureContext) return fail('Open this page over HTTPS to use your camera.');
    if (!navigator.mediaDevices?.getUserMedia || !window.Worker || !window.createImageBitmap || !window.OffscreenCanvas) {
      return fail('On-device detection needs a browser with camera and OffscreenCanvas support. Try a recent Safari or Chrome.');
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: {ideal: facing},
          width: {ideal: config.processing.target_width},
          frameRate: {ideal: config.processing.max_fps},
        },
      });
      if (stopped) return stream.getTracks().forEach(track => track.stop());
      video.srcObject = stream;
      stream.getVideoTracks()[0].onended = () => fail('Camera disconnected. Tap Start camera to reconnect.');
      resetWatchdog();
      await video.play();
    } catch (error) {
      const messages = {
        NotAllowedError: 'Camera access denied. Allow camera access in site settings and try again.',
        NotFoundError: 'No camera found. Check your camera settings and try again.',
        NotReadableError: 'Camera is busy. Close other camera apps and try again.',
      };
      return fail(messages[error.name] || 'Could not open the camera. Check permissions and retry.');
    }
    if (stopped) return;
    navigator.wakeLock?.request('screen').then(lock => {
      if (stopped) lock.release().catch(() => {});
      else wakeLock = lock;
    }).catch(() => {});
    startPipeline();
  }

  function startPipeline() {
    stopPipeline();
    frames = fps = lastCapture = frameWidth = frameHeight = 0;
    resetWatchdog();
    worker = new Worker(new URL('./pose-worker.js', import.meta.url), {type: 'module'});
    const owner = worker;
    worker.onerror = () => {
      if (owner === worker) fail('Detector unavailable. Check the installation and reload the page.');
    };
    worker.onmessage = ({data}) => receive(owner, data);
    worker.postMessage({config, mode});
  }

  function switchMode(next) {
    if (stopped || mode === next) return;
    mode = next;
    // During getUserMedia or play, open() will pick up the latest selection.
    if (!worker) return;
    try {
      startPipeline();
    } catch {
      fail('Could not switch inputs. Restart the camera.');
    }
  }

  open().catch(() => fail('Unable to start on-device detection. Reload and try again.'));
  return {stop, switchMode};
}
