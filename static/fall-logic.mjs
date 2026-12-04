// Keep the observation and decision rules aligned with shro_testapp.geometry and state_machine.
export function observe(points, width, height, mask, threshold, timestamp, previous) {
  let left = width, right = -1, top = height, bottom = -1;
  function include(x, y) {
    left = Math.min(left, x);
    right = Math.max(right, x);
    top = Math.min(top, y);
    bottom = Math.max(bottom, y);
  }
  if (mask) {
    for (let i = 0; i < mask.length; i++) {
      if (mask[i] >= threshold) include(i % width, Math.floor(i / width));
    }
  }
  let visibility = 0;
  const usePoints = right < 0;
  for (const {x, y, visibility: v = 0} of points) {
    visibility += Math.max(0, Math.min(1, v));
    if (usePoints && v >= 0.3 && x >= 0 && x <= 1 && y >= 0 && y <= 1) {
      include(Math.min(width - 1, Math.floor(x * width)), Math.min(height - 1, Math.floor(y * height)));
    }
  }
  let torso_angle_deg = 0, hip_y_norm = 0, downward_velocity = 0;
  if (points[11] && points[12] && points[23] && points[24]) {
    const shoulderX = (points[11].x + points[12].x) / 2;
    const shoulderY = (points[11].y + points[12].y) / 2;
    const hipX = (points[23].x + points[24].x) / 2;
    hip_y_norm = (points[23].y + points[24].y) / 2;
    const dx = Math.abs(shoulderX - hipX), dy = Math.abs(shoulderY - hip_y_norm);
    if (dx >= 1e-9 || dy >= 1e-9) torso_angle_deg = Math.atan2(dx, dy) * 180 / Math.PI;
    if (previous) {
      downward_velocity = (hip_y_norm - previous.hip_y_norm) / Math.max(0.001, timestamp - previous.timestamp);
    }
  }
  return {
    timestamp, pose_found: points.length > 0, confidence: points.length ? visibility / points.length : 0,
    torso_angle_deg, hip_y_norm, downward_velocity,
    aspect_ratio: right < 0 ? 0 : (right - left + 1) / (bottom - top + 1),
  };
}

function scale(value, start, full) {
  if (full <= start) return Number(value >= full);
  return Math.max(0, Math.min(1, (value - start) / (full - start)));
}

export class FallDetector {
  constructor(config) {
    this.config = config;
    this.state = 'safe';
    this.lastConfirmed = -Infinity;
    this.recent = [];
  }

  update(obs) {
    const c = this.config;
    const {timestamp: now, torso_angle_deg: angle, aspect_ratio: aspect,
           hip_y_norm: hip, downward_velocity: velocity} = obs;
    this.recent = this.recent.filter(item => now - item.timestamp <= 1.25).slice(-44);
    this.recent.push(obs);
    if (!obs.pose_found || obs.confidence < c.minimum_pose_confidence) {
      const missing = this.state === 'safe';
      return {state: missing ? 'no_pose' : this.state, score: 0, confirmed_now: false,
              message: missing ? 'Pose unavailable' : 'Pose temporarily unavailable'};
    }
    const score = 0.38 * scale(angle, c.torso_angle_start_deg, c.torso_angle_full_deg)
                + 0.25 * scale(aspect, c.aspect_ratio_start, c.aspect_ratio_full)
                + 0.22 * scale(hip, c.hip_low_start, c.hip_low_full)
                + 0.15 * scale(Math.max(0, velocity), c.downward_velocity_start, c.downward_velocity_full);
    const dynamic = this.recent.some(item => Math.max(0, item.downward_velocity) >= c.downward_velocity_start);
    const floor = hip >= c.hip_low_start && angle >= c.torso_angle_start_deg;
    const candidate = score >= c.candidate_score && (!c.require_dynamic_or_floor_evidence || dynamic || floor);
    let confirmed_now = false;
    let message = 'Normal posture';
    switch (this.state) {
      case 'safe':
        if (candidate) {
          this.state = 'falling';
          this.candidateSince = now;
          message = 'Possible fall. Checking posture…';
        }
        break;
      case 'falling':
        if (!candidate) {
          this.state = 'safe';
          message = 'Transient posture rejected';
        } else if (now - this.candidateSince >= c.confirm_seconds && now - this.lastConfirmed >= c.cooldown_seconds) {
          this.state = 'fall_confirmed';
          this.lastConfirmed = now;
          confirmed_now = true;
          message = 'Fall confirmed';
        } else {
          message = 'Possible fall. Checking posture…';
        }
        break;
      case 'fall_confirmed':
        if (candidate) {
          message = 'Confirmed fall remains active';
        } else {
          this.safeSince = now;
          this.state = 'recovery';
          message = 'Recovery posture observed';
        }
        break;
      case 'recovery':
        if (candidate) {
          this.state = 'fall_confirmed';
          message = 'Fall posture returned';
        } else if (now - this.safeSince >= c.recovery_seconds) {
          this.state = 'safe';
          message = 'Recovered to safe state';
        } else {
          message = 'Checking recovery…';
        }
        break;
    }
    return {state: this.state, score, confirmed_now, message};
  }
}
