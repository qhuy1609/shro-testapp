import {PoseTemporal, poseFeatures} from './temporal.mjs';
import {binaryImage, createTracker} from './pose-runtime.mjs';

const now = () => performance.now();

function canvas(width, height) {
  const context = new OffscreenCanvas(width, height).getContext('2d', {alpha: false});
  if (!context) throw Error('Canvas unavailable.');
  return context;
}

function tracker(model, config, segment, width, height) {
  const rules = config.rules;
  const detector = new PoseTemporal(rules);
  const mask = segment && canvas(width, height);
  function process(frame, timestamp) {
    const clock = Math.round(timestamp) + 1;
    const start = now();
    let available = null;
    if (segment) {
      available = false;
      segment.detectForVideo(frame, clock, result => {
        const pixels = result.segmentationMasks?.[0]?.getAsFloat32Array();
        const image = binaryImage(width, height, pixels, config.pose.segmentation_threshold);
        available = pixels?.some(value => value >= config.pose.segmentation_threshold) ?? false;
        mask.putImageData(image, 0, 0);
      });
      frame = mask.canvas;
    }
    const inference = now();
    let points;
    model.detectForVideo(frame, clock, result => { points = result.landmarks[0] || []; });
    const features = now();
    const obs = poseFeatures(available === false ? [] : points, width, height, rules);
    const decision = now();
    const {time, ...result} = detector.update(timestamp / 1000, obs);
    const end = now();
    if (available === false) result.reason = 'empty mask';
    return {
      ...result, timestamp_ms: timestamp, pose_available: !!points.length && available !== false,
      mask_available: available, extrapolated: available === false && !!points.length,
      segmentation_ms: segment ? inference - start : null, pose_ms: features - inference,
      feature_ms: decision - features, decision_ms: end - decision,
    };
  }
  return process;
}

export function summarize(representation, times, duration, frameTime, generation) {
  const count = times.length;
  const mean = times.reduce((a, b) => a + b, 0) / count;
  times.sort((a, b) => a - b);
  const middle = Math.floor(count / 2);
  return {
    representation, frames: count, duration_ms: duration, mean_frame_ms: frameTime / count,
    mean_silhouette_ms: generation / count, mean_inference_ms: mean,
    median_inference_ms: (times[middle] + times[count - 1 - middle]) / 2,
    p95_inference_ms: times[Math.ceil(0.95 * count) - 1],
  };
}

async function measure(track, Sink, config, representation, retain, model, segment) {
  const source_width = await track.getDisplayWidth();
  const source_height = await track.getDisplayHeight();
  if (source_width * source_height > 4096 * 2160) throw Error('Use up to 4K resolution.');
  const width = Math.min(source_width, config.width);
  const height = Math.max(1, Math.floor(source_height * width / source_width));
  const rgb = canvas(width, height);
  // A blank warm-up cannot arm the temporal detector or carry a person into the clip.
  tracker(model, config, segment, width, height)(rgb.canvas, -1);
  const process = tracker(model, config, segment, width, height);
  const frames = [];
  const times = [];
  const timeline = [];
  let origin, last = -1, generation = 0, frameTime = 0;
  const sink = new Sink(track);
  const start = now();
  let frameStart = start;
  for await (const sample of sink.samples()) {
    try {
      origin ??= sample.timestamp;
      const timestamp = (sample.timestamp - origin) * 1000;
      if (times.length >= 5400 || Math.round(timestamp) <= last ||
          sample.displayWidth !== source_width || sample.displayHeight !== source_height) {
        throw Error('Check clip length, timestamps and dimensions.');
      }
      last = Math.round(timestamp);
      sample.draw(rgb, 0, 0, width, height);
      const result = process(rgb.canvas, timestamp);
      frameTime += now() - frameStart;
      generation += result.segmentation_ms ?? 0;
      timeline.push(timestamp);
      times.push(result.pose_ms);
      if (retain) frames.push(result);
      if (times.length % 30 === 0) self.postMessage({progress: times.length});
    } finally {
      sample.close();
    }
    frameStart = now();
  }
  const duration = now() - start;
  if (!times.length || !duration) throw Error('No timed frames.');
  const run = summarize(representation, times, duration, frameTime, generation);
  return {source_width, source_height, frames, timeline: timeline.join(','), run};
}

async function runPass({file, config, representation, retain}) {
  const {Input, BlobSource, ALL_FORMATS, VideoSampleSink} = await import(config.decoder);
  const input = new Input({source: new BlobSource(file), formats: ALL_FORMATS});
  let model, segment;
  try {
    const track = await input.getPrimaryVideoTrack();
    if (!track || !(await track.canDecode())) throw Error('Unsupported video codec.');
    if (representation === 'silhouette') segment = await createTracker(config);
    model = await createTracker({...config, secondTracker: !!segment});
    return await measure(track, VideoSampleSink, config, representation, retain, model, segment);
  } finally {
    model?.close();
    segment?.close();
    input.dispose();
  }
}

self.onmessage = async ({data}) => {
  try {
    self.postMessage(await runPass(data));
  } catch (error) {
    console.error(error);
    self.postMessage({failed: true});
  }
};
