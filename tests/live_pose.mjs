// Exercise the deployed input boundary and Pose v2 with deterministic synthetic landmarks.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {tracker} from '../static/pose-runtime.mjs';
import {startDevice} from '../static/device-camera.js';

const rules = JSON.parse(readFileSync(0, 'utf8'));
const config = {rules, pose: {segmentation_threshold: .55}};
const width = 160, height = 90;
globalThis.ImageData = class {
  constructor(w, h) { this.data = new Uint8ClampedArray(w * h * 4); }
};
globalThis.OffscreenCanvas = class {
  getContext() {
    return {canvas: this, putImageData: img => { this.pixels = img.data; }};
  }
  transferToImageBitmap() {
    return {pixels: this.pixels};
  }
};

function pose(upright) {
  const pts = Array(33).fill(null);
  const body = upright ?
    [[.5,.1],[.4,.3],[.6,.3],[.45,.55],[.55,.55],[.45,.9],[.55,.9]] :
    [[.05,.85],[.2,.8],[.2,.9],[.5,.8],[.5,.9],[.95,.78],[.95,.92]];
  [0, 11, 12, 23, 24, 27, 28].forEach((id, i) => {
    const [x, y] = body[i];
    pts[id] = {x, y, visibility: 1};
  });
  return pts;
}

const source = {width, height, colour: [30, 90, 160]};
const foreground = new Float32Array(width * height);
foreground[0] = .54;
foreground[1] = .56;
let pixels = foreground;
let points;
const segment = {
  segmentForVideo(input, clock, callback) {
    assert.equal(input, source);
    callback({confidenceMasks: pixels ? [{getAsFloat32Array: () => pixels}] : []});
  },
};
for (const masks of [null, segment]) {
  const model = {
    detectForVideo(input, clock, callback) {
      if (!masks) assert.equal(input, source);
      else {
        assert.notEqual(input, source);
        assert.deepEqual([...input.pixels.slice(0, 8)],
          pixels ? [0,0,0,255,255,255,255,255] : [0,0,0,255,0,0,0,255]);
      }
      callback({landmarks: points ? [points] : []});
    },
  };
  const live = tracker(model, config, masks, width, height);
  const batch = tracker(model, config, masks, width, height);
  let alerts = 0;
  for (let i = 0; i < 32; i++) {
    points = pose(i < 12);
    const result = live(source, i * 100, true);
    const study = batch(source, i * 100);
    assert.equal(result.state, study.state);
    assert.equal(result.score, study.score);
    assert.equal(result.confirmed_now, study.confirmed_now);
    if (result.confirmed_now) alerts++;
    if (masks) assert.notEqual(result.image, source);
    else assert.equal(result.image, source);
  }
  assert.equal(alerts, 1);
  const fresh = tracker(model, config, masks, width, height);
  // Lying down immediately after switching cannot reuse an upright calibration.
  for (let i = 0; i < 15; i++) assert.equal(fresh(source, i*100).state, 'normal');
  // Even extrapolated landmarks must be discarded on an empty mask.
  if (masks) pixels = null;
  else points = null;
  const lost = fresh(source, 1500, true);
  assert.equal(lost.state, 'tracking_unavailable');
  assert.equal(lost.confirmed_now, false);
  assert.equal(lost.pose_available, false);
  if (masks) assert.equal(lost.image.pixels.some((value, i) => i%4 !== 3 && value !== 0), false);
  pixels = foreground;
  // A second genuine transition after switching is independent of the old cooldown.
  let nextAlerts = 0;
  for (let i = 0; i < 32; i++) {
    points = pose(i < 12);
    if (fresh(source, 1600 + i * 100).confirmed_now) nextAlerts++;
  }
  assert.equal(nextAlerts, 1);
}

// Exercise a pending bitmap and a queued result from a terminated worker.
const instances = [];
const pending = [];
const callbacks = [];
const stream = {getTracks: () => [track], getVideoTracks: () => [track]};
const track = {stop() { this.stopped = true; }};
globalThis.window = globalThis;
window.isSecureContext = true;
Object.defineProperty(globalThis, 'navigator', {
  value: {mediaDevices: {getUserMedia: async () => stream}},
});
globalThis.document = {createElement: () => ({
  readyState: 3, videoWidth: width, videoHeight: height, play: async () => {},
})};
globalThis.createImageBitmap = () => new Promise(resolve => pending.push(resolve));
globalThis.Worker = class {
  constructor() {
    assert.ok(instances.every(w => w.terminated));
    instances.push(this);
    this.frames = 0;
  }
  postMessage(data) {
    if (data.config) this.mode = data.mode;
    else this.frames++;
  }
  terminate() { this.terminated = true; }
  ready() { this.onmessage({data: {ready: true, mode: this.mode}}); }
};
const session = startDevice({...config, processing: {max_fps: 15, target_width: width}},
  'environment', 'silhouette', image => callbacks.push(image), assert.fail);
await new Promise(resolve => setImmediate(resolve));
const first = instances[0];
first.ready();
session.switchMode('rgb');
session.switchMode('rgb');
assert.equal(instances.length, 2);
const stale = {close() { this.closed = true; }};
pending.shift()(stale);
await Promise.resolve();
assert.ok(stale.closed);
assert.equal(instances[1].frames, 0);
const oldImage = {close() { this.closed = true; }};
first.onmessage({data: {mode: 'silhouette', image: oldImage, status: {confirmed_now: true}}});
assert.ok(oldImage.closed);
assert.equal(callbacks.length, 0);
instances[1].ready();
pending.shift()({});
await Promise.resolve();
assert.equal(instances[1].frames, 1);
session.switchMode('silhouette');
assert.equal(instances.length, 3);
assert.equal(instances.filter(w => !w.terminated).length, 1);
session.stop();
assert.ok(track.stopped && instances.every(w => w.terminated));

