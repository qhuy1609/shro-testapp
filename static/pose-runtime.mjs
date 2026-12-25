export async function createTracker(config, masks = true) {
  const runtime = new URL(config.runtime, self.location.href);
  const {FilesetResolver, PoseLandmarker} = await import(runtime.href);
  const files = await FilesetResolver.forVisionTasks(new URL('wasm', runtime).href, true);
  // Each instance consumes the loader's factory. Give the second module a fresh import.
  if (config.secondTracker) files.wasmLoaderPath += '?second';
  const pose = config.pose;
  return PoseLandmarker.createFromOptions(files, {
    baseOptions: {modelAssetPath: new URL(config.model, runtime).href},
    runningMode: 'VIDEO',
    numPoses: 1,
    minPoseDetectionConfidence: pose.min_detection_confidence,
    minPosePresenceConfidence: pose.min_presence_confidence,
    minTrackingConfidence: pose.min_tracking_confidence,
    outputSegmentationMasks: masks,
  });
}

export function binaryImage(width, height, pixels, threshold) {
  const image = new ImageData(width, height);
  const rgba = new Uint32Array(image.data.buffer);
  rgba.fill(0xff000000);
  if (pixels) {
    for (let i = 0; i < pixels.length; i++) {
      if (pixels[i] >= threshold) rgba[i] = 0xffffffff;
    }
  }
  return image;
}
