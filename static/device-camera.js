export function startDevice(config, facing, onResult, onError) {
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  let wakeLock, timer, watchdog, stopped = false;
  let lastCapture = 0, frames = 0, fps = 0, clock = performance.now();
  const interval = 1000 / Math.max(1, config.processing.max_fps);

  function stop() {
    stopped = true;
    clearTimeout(timer);
    clearTimeout(watchdog);
    video.srcObject?.getTracks().forEach(track => track.stop());
    video.srcObject = null;
    model?.close();
    wakeLock?.release().catch(() => {});
  }

  function fail(message) {
    if (!stopped) onError(message);
  }

  async function capture() {
    if (stopped) return;
    if (video.readyState < 2 || video.paused) {
      timer = setTimeout(capture, 100);
      return;
    }
    const time = performance.now();
    lastCapture = time;
    const width = Math.min(video.videoWidth, config.processing.target_width);
    const height = Math.max(1, Math.floor(video.videoHeight * width / video.videoWidth));
    try {
      const frame = await createImageBitmap(video, {resizeWidth: width, resizeHeight: height});
      if (stopped) return frame.close();
      try {
        processFrame(frame, time);
      } finally {
        frame.close();
      }
      if (!stopped) timer = setTimeout(capture, interval);
    } catch {
      fail('Camera capture failed. Restart the camera or try another browser.');
    }
  }

  function resetWatchdog() {
    clearTimeout(watchdog);
    watchdog = setTimeout(() => fail('Monitoring stalled. Tap Start camera to retry.'), 20000);
  }

  let model, threshold;

  async function load(config) {
    const runtime = new URL(config.runtime, location.href);
    const {FilesetResolver, PoseLandmarker} = await import(runtime.href);
    const files = await FilesetResolver.forVisionTasks(new URL('wasm', runtime).href, true);
    const pose = config.pose;
    model = await PoseLandmarker.createFromOptions(files, {
      baseOptions: {modelAssetPath: new URL(config.model, runtime).href},
      runningMode: 'VIDEO',
      numPoses: 1,
      minPoseDetectionConfidence: pose.min_detection_confidence,
      minPosePresenceConfidence: pose.min_presence_confidence,
      minTrackingConfidence: pose.min_tracking_confidence,
      outputSegmentationMasks: true,
    });
    threshold = pose.segmentation_threshold;

  }

  function processFrame(frame, time) {
    const started = performance.now();
    // MediaPipe owns the mask for the duration of the callback.
    model.detectForVideo(frame, time, result => {
      const mask = result.segmentationMasks?.[0];
      const width = mask?.width || frame.width;
      const height = mask?.height || frame.height;
      const pixels = mask?.getAsFloat32Array();
      const image = new ImageData(width, height);
      const rgba = new Uint32Array(image.data.buffer);
      rgba.fill(0xff000000);
      if (pixels) {
        for (let i = 0; i < pixels.length; i++) {
          if (pixels[i] >= threshold) rgba[i] = 0xffffffff;
        }
      }
      onResult(image, {latency_ms: performance.now() - started});
    });
  }

  async function open() {
    if (!window.isSecureContext) return fail('Open this page over HTTPS to use your camera.');
    if (!navigator.mediaDevices?.getUserMedia || !window.createImageBitmap || !window.OffscreenCanvas) {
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
    await load(config);
    if (stopped) return model.close();
    capture();
    navigator.wakeLock?.request('screen').then(lock => {
      if (stopped) lock.release().catch(() => {});
      else wakeLock = lock;
    }).catch(() => {});
  }

  open().catch(() => fail('Unable to start on-device detection. Reload and try again.'));
  return stop;
}
