import {FallDetector, observe} from './fall-logic.mjs';

let model, detector, threshold, previous;

async function load(config) {
  const runtime = new URL(config.runtime, self.location.href);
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
  detector = new FallDetector(config.logic);
  self.postMessage({ready: true});
}

function processFrame(frame, time) {
  const started = performance.now();
  // MediaPipe owns the mask for the duration of the callback.
  model.detectForVideo(frame, time, result => {
    const points = result.landmarks[0] || [];
    const mask = result.segmentationMasks?.[0];
    const width = mask?.width || frame.width;
    const height = mask?.height || frame.height;
    const pixels = mask?.getAsFloat32Array();
    const obs = observe(points, width, height, pixels, threshold, time / 1000, previous);
    if (points.length) previous = obs;
    const status = detector.update(obs);
    const image = new ImageData(width, height);
    const rgba = new Uint32Array(image.data.buffer);
    rgba.fill(0xff000000);
    if (pixels) {
      for (let i = 0; i < pixels.length; i++) {
        if (pixels[i] >= threshold) rgba[i] = 0xffffffff;
      }
    }
    self.postMessage({image, status, latency_ms: performance.now() - started}, [image.data.buffer]);
  });
}

self.onmessage = async ({data}) => {
  try {
    if (data.config) await load(data.config);
    else processFrame(data.frame, data.time);
  } catch (error) {
    console.error(error);
    self.postMessage({error: data.config ? 'load' : 'inference'});
  } finally {
    data.frame?.close();
  }
};
