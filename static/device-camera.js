export function startDevice(config, facing, onResult, onError) {
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  let wakeLock, stopped = false;

  function stop() {
    stopped = true;
    video.srcObject?.getTracks().forEach(track => track.stop());
    video.srcObject = null;
    wakeLock?.release().catch(() => {});
  }

  function fail(message) {
    if (!stopped) onError(message);
  }

  async function open() {
    if (!window.isSecureContext) return fail('Open this page over HTTPS to use your camera.');
    if (!navigator.mediaDevices?.getUserMedia) {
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
    navigator.wakeLock?.request('screen').then(lock => {
      if (stopped) lock.release().catch(() => {});
      else wakeLock = lock;
    }).catch(() => {});
  }

  open().catch(() => fail('Unable to start on-device detection. Reload and try again.'));
  return stop;
}
