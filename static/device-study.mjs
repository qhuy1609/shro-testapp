export function deviceSettings(deviceId, repetitions) {
  if (!window.isSecureContext || !window.Worker || !window.OffscreenCanvas || !window.VideoDecoder) {
    throw Error('Device measurements require HTTPS or localhost, WebCodecs and OffscreenCanvas. Try a current browser.');
  }
  const ua = navigator.userAgent;
  const mobile = /Android|iPhone|iPad|iPod/.exec(ua)?.[0];
  const os = mobile || navigator.userAgentData?.platform || navigator.platform || 'Unknown';
  return {
    device_id: deviceId.trim() || 'Unlabelled', repetitions, browser: ua, os,
    cores: navigator.hardwareConcurrency || null,
  };
}

export async function sequentialPasses(repetitions, execute) {
  const runs = [];
  const frames = {};
  let source;
  for (let i = 0; i < repetitions; i++) {
    const order = i % 2 ? ['silhouette', 'rgb'] : ['rgb', 'silhouette'];
    for (const representation of order) {
      const result = await execute(representation, i + 1);
      if (result.failed) return {failed: true};
      source ??= result;
      if (source.source_width !== result.source_width || source.source_height !== result.source_height ||
          source.run.frames !== result.run.frames || source.timeline !== result.timeline) {
        throw Error('Decoded frames changed across passes. Retry this clip.');
      }
      if (i === 0) frames[representation + '-pose'] = result.frames;
      runs.push(result.run);
    }
  }
  return {frames, runs, source_width: source.source_width, source_height: source.source_height};
}

function pass(request, progress, signal) {
  return new Promise(resolve => {
    // Termination releases WASM memory and prevents tracker history crossing passes.
    const worker = new Worker(new URL('./comparison-worker.mjs', import.meta.url), {type: 'module'});
    function finish(result) {
      worker.terminate();
      signal.removeEventListener('abort', stop);
      resolve(result);
    }
    const stop = () => finish(null);
    signal.addEventListener('abort', stop);
    worker.onerror = () => finish({failed: true});
    worker.onmessage = ({data}) => {
      if (data.progress) progress(data.progress);
      else finish(data);
    };
    worker.postMessage(request);
  });
}

export async function measureClip(file, data, lab, progress, signal) {
  if (navigator.userAgent !== data.device.browser) {
    throw Error('Resume in the original browser or start a new comparison for this device.');
  }
  signal.throwIfAborted();
  const bytes = await crypto.subtle.digest('SHA-256', await file.arrayBuffer());
  signal.throwIfAborted();
  const sha256 = Array.from(new Uint8Array(bytes), b => b.toString(16).padStart(2, '0')).join('');
  if (data.role === 'evaluation' && (data.local.excluded.includes(sha256) ||
      data.rows.some(row => row.sha256 === sha256))) return {sha256};
  const {pose, width, rules} = data.local;
  const config = {pose, width, rules, runtime: lab.runtime, model: lab.model,
    segmenter: lab.segmenter,
    decoder: new URL(lab.decoder, location.href).href};
  const result = await sequentialPasses(data.device.repetitions, async (representation, repetition) => {
    signal.throwIfAborted();
    const label = file.name + ' · ' + repetition + '/' + data.device.repetitions + ' · ' +
      (representation === 'rgb' ? 'RGB' : 'Silhouette-only');
    progress(label + ' · Preparing');
    const output = await pass({file, config, representation, retain: repetition === 1},
      count => progress(label + ' · ' + count + ' frames'), signal);
    signal.throwIfAborted();
    return output;
  });
  return {...result, sha256};
}

export function showDevice(data, el, node, table) {
  el('deviceResults').hidden = !data.device;
  if (!data.device) return;
  const {device_id, browser, os, cores} = data.device;
  const results = data.measurements;
  const client = browser.match(/(?:EdgA?|Firefox|FxiOS|CriOS|Chrome|Version)\/[\d.]+/g);
  const version = client?.at(-1)?.replace('Version/', 'Safari/').replace('/', ' ') || browser;
  el('deviceInfo').textContent = [device_id, os, version, cores && cores + ' logical cores'].filter(Boolean).join(' · ');
  const charts = el('deviceCharts');
  charts.replaceChildren();
  const label = mode => mode === 'rgb' ? 'RGB' : 'Silhouette-only';
  const fmt = n => n == null ? '—' : n.toFixed(2);
  if (results.length) {
    for (const [title, field, unit] of [
      ['Batch throughput', 'effective_fps', 'FPS'], ['Pose inference', 'mean_inference_ms', 'ms'],
      ['Frame processing', 'mean_frame_ms', 'ms'], ['Silhouette generation', 'mean_silhouette_ms', 'ms'],
    ]) {
      const chart = node('figure');
      chart.append(node('figcaption', title));
      const values = ['rgb', 'silhouette'].map(mode => {
        const rows = results.filter(r => r.representation === mode);
        const frames = rows.reduce((n, r) => n + r.processed_frames, 0);
        if (field === 'effective_fps') return frames * 1000 / rows.reduce((n, r) => n + r.duration_ms, 0);
        return rows.reduce((n, r) => n + r[field] * r.processed_frames, 0) / frames;
      });
      values.forEach((v, i) => {
        const name = label(i ? 'silhouette' : 'rgb');
        const bar = node('progress');
        bar.max = Math.max(...values) || 1;
        bar.value = v;
        bar.setAttribute('aria-label', name + ' ' + title);
        chart.append(node('small', name + ' · ' + fmt(v) + ' ' + unit), bar);
      });
      charts.append(chart);
    }
  }
  table('deviceTable', ['Video and input', 'Effective FPS', 'Mean pose ms',
    'Median pose ms', 'P95 pose ms', 'End-to-end ms/frame', 'Silhouette ms/frame', 'Total ms', 'Frames',
    'Repeat', 'Order', 'Source size', 'Source FPS', 'Processed size'], results.map(r => [
      r.filename + ' / ' + label(r.representation), fmt(r.effective_fps),
      fmt(r.mean_inference_ms), fmt(r.median_inference_ms), fmt(r.p95_inference_ms),
      fmt(r.mean_frame_ms), fmt(r.mean_silhouette_ms), fmt(r.duration_ms), r.processed_frames,
      r.repetition, r.order,
      r.source_width + ' × ' + r.source_height, fmt(r.source_fps), r.width + ' × ' + r.height,
    ]));
}
