import {PoseTemporal, poseFeatures} from './temporal.mjs';

export async function createTracker(config, mode) {
  if (mode !== 'rgb' && mode !== 'silhouette') throw Error('Unknown input mode.');
  const runtime = new URL(config.runtime, self.location.href);
  const {FilesetResolver, ImageSegmenter, PoseLandmarker} = await import(runtime.href);
  const files = await FilesetResolver.forVisionTasks(new URL('wasm', runtime).href, true);
  // Each instance consumes the loader's factory. Give the second module a fresh import.
  let segment;
  if (mode === 'silhouette') {
    segment = await ImageSegmenter.createFromOptions(files, {
      baseOptions: {modelAssetPath: new URL(config.segmenter, runtime).href},
      runningMode: 'VIDEO',
      outputCategoryMask: false,
      outputConfidenceMasks: true,
    });
    if (!segment) throw Error('Person segmentation unavailable.');
    files.wasmLoaderPath += '?pose';
  }
  const pose = config.pose;
  try {
    const model = await PoseLandmarker.createFromOptions(files, {
      baseOptions: {modelAssetPath: new URL(config.model, runtime).href},
      runningMode: 'VIDEO',
      numPoses: 1,
      minPoseDetectionConfidence: pose.min_detection_confidence,
      minPosePresenceConfidence: pose.min_presence_confidence,
      minTrackingConfidence: pose.min_tracking_confidence,
    });
    return {model, segment};
  } catch (err) {
    segment?.close();
    throw err;
  }
}

const now = () => performance.now();

export function canvas(width, height) {
  const context = new OffscreenCanvas(width, height).getContext('2d', {alpha: false});
  if (!context) throw Error('Canvas unavailable.');
  return context;
}

export function tracker(model, config, segment, width, height) {
  const rules = config.rules;
  const detector = new PoseTemporal(rules);
  const mask = segment && canvas(width, height);
  function process(frame, timestamp, preview = false) {
    if (frame.width !== width || frame.height !== height) throw Error('Input dimensions changed.');
    const clock = Math.round(timestamp) + 1;
    const start = now();
    let available = null;
    if (segment) {
      // Only the person segmenter sees RGB here. Pose always gets a fresh binary frame.
      const image = new ImageData(width, height);
      const rgba = new Uint32Array(image.data.buffer);
      rgba.fill(0xff000000);
      available = false;
      segment.segmentForVideo(frame, clock, result => {
        const pixels = result.confidenceMasks?.[0]?.getAsFloat32Array();
        if (!pixels) return;
        if (pixels.length !== rgba.length) throw Error('Unexpected mask size.');
        for (let i = 0; i < pixels.length; i++) {
          if (pixels[i] >= config.pose.segmentation_threshold) {
            rgba[i] = 0xffffffff;
            available = true;
          }
        }
      });
      mask.putImageData(image, 0, 0);
      frame = mask.canvas;
    }
    const inference = now();
    let points = [];
    model.detectForVideo(frame, clock, result => { points = result.landmarks[0] || []; });
    const features = now();
    const obs = poseFeatures(available === false ? [] : points, width, height, rules);
    const decision = now();
    const {time, ...result} = detector.update(timestamp / 1000, obs);
    const end = now();
    if (available === false) result.reason = 'empty mask';
    if (preview) result.image = segment ? mask.canvas.transferToImageBitmap() : frame;
    return {
      ...result, timestamp_ms: timestamp, pose_available: !!points.length && available !== false,
      mask_available: available, extrapolated: available === false && !!points.length,
      segmentation_ms: segment ? inference - start : null, pose_ms: features - inference,
      feature_ms: decision - features, decision_ms: end - decision,
    };
  }
  return process;
}
