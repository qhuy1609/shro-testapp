// Keep live pose-v2 geometry and timing aligned with the Python reference.
function median(values) {
  values.sort((a, b) => a - b);
  const mid = Math.floor(values.length / 2);
  return (values[mid] + values[values.length - 1 - mid]) / 2;
}

export function poseFeatures(points, width, height, cfg) {
  const visible = (p) => p && p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1 &&
    p.visibility >= cfg.visibility && p.visibility <= 1;
  const core = [11, 12, 23, 24];
  const confidence = Math.min(...core.map(i => points[i]?.visibility ?? 0));
  if (!core.every(i => visible(points[i]))) {
    return {valid: false, confidence, reason: 'unreliable torso'};
  }
  function midpoint(i, j) {
    return [(points[i].x + points[j].x) * width / 2, (points[i].y + points[j].y) * height / 2];
  }
  const [sx, sy] = midpoint(11, 12);
  const [hx, hip] = midpoint(23, 24);
  const body = points.filter(visible);
  const xs = body.map(p => p.x * width);
  const ys = body.map(p => p.y * height);
  const size = Math.max(...ys) - Math.min(...ys);
  if (size < cfg.min_height * height || (sx === hx && sy === hip)) {
    return {valid: false, confidence, reason: 'degenerate pose'};
  }
  const face = points.slice(0, 11).filter(visible);
  return {
    valid: true, confidence, angle: Math.atan2(Math.abs(sx - hx), Math.abs(sy - hip)) * 180 / Math.PI,
    aspect: (Math.max(...xs) - Math.min(...xs)) / size, height: size, hip,
    head: face.length ? median(face.map(p => p.y)) * height : null,
    head_confidence: face.length ? Math.min(...face.map(p => p.visibility)) : null,
    reason: face.length ? '' : 'head unavailable',
  };
}

export class PoseTemporal {
  constructor(settings) {
    this.cfg = settings;
    this.active = false;
    this.latest = -Infinity;
    this.lastAlert = -Infinity;
    this.resetHistory();
  }

  resetHistory() {
    this.previous = null;
    this.reference = [];
    this.start = this.since = this.recovery = null;
    this.armed = false;
    this.path = '';
    this.peak = 0;
  }

  recoverPosture(t, upright, r) {
    if (upright) {
      this.recovery ??= t;
      if (t - this.recovery >= this.cfg.recover) {
        this.active = false;
        this.resetHistory();
        return {...r, state: 'normal'};
      }
      return {...r, state: 'recovery'};
    }
    this.recovery = null;
    return {...r, state: 'confirmed_fall'};
  }

  update(t, obs) {
    const c = this.cfg;
    const r = {...obs, score: null, confirmed_now: false, path: '', persistence: 0};
    let prev = this.previous;
    if (!Number.isFinite(t) || t <= this.latest) throw Error('Time must increase.');
    this.latest = t;
    if (prev && t - prev.time > c.gap + 1e-9) {
      this.resetHistory();
      prev = null;
    }
    if (!obs.valid) {
      this.since = this.start = this.recovery = null;
      this.peak = 0;
      this.path = '';
      return {...r, state: 'tracking_unavailable'};
    }
    const dt = prev ? t - prev.time : null;
    const alpha = dt ? 1 - Math.exp(-dt / c.smoothing) : 1;
    for (const key of ['hip', 'head', 'angle', 'height', 'aspect']) {
      if (obs[key] != null && prev?.[key] != null) r[key] = prev[key] + alpha * (obs[key] - prev[key]);
    }
    if (prev && r.angle != null && prev.angle != null) r.angle_rate = (r.angle - prev.angle) / dt;
    r.time = t;
    this.previous = r;
    const upright = r.angle != null && r.angle <= c.upright_angle && r.aspect <= c.upright_ratio;
    if (upright && !this.active && (!this.armed || r.height >= this.scale * (1 - c.loss[0]))) {
      this.start ??= t;
      if (!this.armed && this.start === t) this.reference = [];
      this.reference.push(r);
      this.reference = this.reference.filter(item => t - item.time <= c.reference);
      this.scale = median(this.reference.map(item => item.height));
      this.armed = this.armed || t - this.start + 1e-9 >= c.arm;
      this.origin = t;
      this.peak = 0;
    } else this.start = null;
    if (!this.armed && this.active) return this.recoverPosture(t, upright, r);
    if (!this.armed) {
      return {...r, state: 'normal',
        reason: obs.reason || 'awaiting upright reference'};
    }
    const elapsed = t - this.origin;
    r.scale = this.scale;
    r.loss = 1 - r.height / this.scale;
    for (const key of ['hip', 'head']) {
      if (r[key] == null) continue;
      const ref = this.reference.map(item => item[key]).filter(v => v != null);
      if (ref.length) r[key + '_drop'] = (r[key] - median(ref)) / this.scale;
      if (prev?.[key] != null) r[key + '_velocity'] = (r[key] - prev[key]) / dt / this.scale;
    }
    r.motion_drop = r.hip_drop;
    if (r.head_drop != null) r.motion_drop += c.head_weight * (r.head_drop - r.hip_drop);
    let speed = r.hip_velocity ?? 0;
    if (r.head_velocity != null) speed += c.head_weight * (r.head_velocity - speed);
    this.peak = Math.max(this.peak, speed);
    r.peak_speed = this.peak;
    r.transition_seconds = elapsed;
    const parts = ['angle', 'aspect', 'loss', 'drop'].map(key => {
      const [low, high] = c[key];
      const v = key === 'drop' ? r.motion_drop : r[key];
      r[key + '_component'] = v == null ? 0 : Math.min(1, Math.max(0, (v - low) / (high - low)));
      return r[key + '_component'];
    });
    r.score = parts.reduce((sum, p, i) => sum + c.weights[i] * p, 0);
    const posture = parts[0] > 0 || (parts[1] > 0 && parts[2] > 0);
    const abnormal = posture && r.score >= c.gate;
    if (this.active) return this.recoverPosture(t, upright, r);
    if (!abnormal || t - this.lastAlert < c.cooldown) {
      this.since = null;
      this.path = '';
      if (posture) r.reason = 'transient or uncertain posture';
      return {...r, state: 'normal'};
    }
    if (this.since == null) {
      if (elapsed <= c.fast_window && r.motion_drop >= c.fast_drop && this.peak >= c.speed) {
        this.path = 'rapid';
      } else if (elapsed <= c.slow_window && r.motion_drop >= c.slow_drop) {
        this.path = 'slow';
      }
      if (this.path) this.since = t;
    }
    if (this.since == null) return {...r, state: 'normal', reason: 'insufficient transition evidence'};
    r.path = this.path;
    r.persistence = t - this.since;
    if (r.persistence < (this.path === 'rapid' ? c.fast_hold : c.slow_hold)) {
      return {...r, state: 'possible_fall'};
    }
    this.active = true;
    this.lastAlert = t;
    return {...r, state: 'confirmed_fall', confirmed_now: true,
      reason: 'intent indistinguishable from posture alone'};
  }
}
