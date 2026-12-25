import {createTracker, tracker} from './pose-runtime.mjs';

let models, config, process, mode;

async function load(settings, inputMode) {
  config = settings;
  mode = inputMode;
  if (mode === 'rgb' && config.allowRGB !== true) throw Error('RGB preview disabled.');
  models = await createTracker(config, mode);
  self.postMessage({ready: true, mode});
}

function processFrame(frame, time) {
  const started = performance.now();
  // The worker owns one representation and one fresh temporal history for its lifetime.
  process ??= tracker(models.model, config, models.segment, frame.width, frame.height);
  const result = process(frame, time, true);
  const image = result.image;
  const states = {
    normal: 'safe', possible_fall: 'falling', confirmed_fall: 'fall_confirmed',
    recovery: 'recovery', tracking_unavailable: 'no_pose',
  };
  const status = {
    state: states[result.state], score: result.score ?? 0, confirmed_now: result.confirmed_now,
    message: result.state === 'confirmed_fall' ? 'Fall confirmed' :
      result.reason || result.state.replaceAll('_', ' '),
  };
  self.postMessage({mode, image, status, latency_ms: performance.now() - started}, [image]);
}

self.onmessage = async ({data}) => {
  try {
    if (data.config) await load(data.config, data.mode);
    else processFrame(data.frame, data.time);
  } catch {
    self.postMessage({error: data.config ? 'load' : 'inference'});
  } finally {
    // In RGB mode ownership moves to the preview. Mask mode always releases the source here.
    data.frame?.close();
  }
};
