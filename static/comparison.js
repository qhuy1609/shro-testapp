import { parseCsv } from './parse-csv.js';
import {deviceSettings, measureClip, showDevice} from './device-study.mjs';
const el = (id) => document.getElementById(id);
const lab = el('lab').dataset;
const files = new Map();
const records = new Map();
const keys = [
  'ground_truth', 'participant_id', 'recording_id', 'activity', 'onset_ms', 'end_ms',
  'source_dataset', 'lighting', 'camera_angle', 'distance_m', 'condition', 'notes',
];
let current,
  polling,
  uploading = false;

function node(tag, text) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  return element;
}
function notice(message = '') {
  el('notice').textContent = message;
}
async function api(suffix, body, method) {
  const options = {
    method: method || (body ? 'POST' : 'GET'),
    headers: { 'X-Research-Token': lab.token },
  };
  if (body instanceof File) options.body = body;
  else if (body) {
    options.headers['Content-Type'] = 'application/json';
    options.body = JSON.stringify(body);
  }
  const result = await fetch(lab.api + '/' + suffix, options);
  if (!result.ok) {
    const data = await result.json().catch(() => ({}));
    if (result.status === 403) {
      clearTimeout(polling);
      current = null;
      files.clear();
      records.clear();
      el('workspace').hidden = true;
      throw Error('Session expired. Sign in again.');
    }
    throw Error(data.error || 'Request failed (' + result.status + '). Check your dataset or reload.');
  }
  return result.json();
}
const run = (fn) => async (event) => {
  try {
    notice();
    await fn(event);
  } catch (error) {
    uploading = false;
    if (current) {
      if (!current.busy && current.phase === 'upload') el('resume').hidden = false;
      if (current.busy) polling = setTimeout(run(watch), 3000);
    }
    notice(error.message);
  }
};
function number(value) {
  return value === null || value === undefined
    ? '-'
    : typeof value === 'number'
      ? Number(value.toFixed(4))
      : value;
}
function table(id, headers, rows) {
  el(id).replaceChildren();
  if (!rows.length) {
    el(id).textContent = 'No matching clips.';
    return;
  }
  const div = node('div');
  div.className = 'scroll';
  const grid = node('table');
  const header = grid.createTHead().insertRow();
  for (const h of headers) header.append(node('th', h.replaceAll('_', ' ')));
  const body = grid.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    for (const value of row) {
      const cell = tr.insertCell();
      if (value instanceof Node) cell.append(value);
      else cell.textContent = number(value);
    }
  }
  div.append(grid);
  el(id).append(div);
}
function grid(id, rows, names) {
  table(
    id,
    names,
    rows.map((row) => names.map((key) => row[key])),
  );
}
function labels() {
  const rows = [...records.values()].map((row) => [
    row.filename,
    ...keys.map((key) => {
      const choices = key === 'ground_truth' ? ['', 'fall', 'non-fall'] : null;
      const input = node(choices ? 'select' : 'input');
      if (choices) {
        for (const value of choices)
          input.add(new Option(value || 'Choose label', value));
      }
      input.setAttribute('aria-label', row.filename + ' ' + key);
      if (!choices) input.maxLength = 240;
      input.value = row[key] || '';
      input.required = key === 'ground_truth';
      input.oninput = () => (row[key] = input.value.trim());
      return input;
    }),
  ]);
  table('labels', ['filename', ...keys], rows);
  el('selection').textContent =
    records.size +
    ' selected · ' +
    [...records.values()].filter((r) => r.ground_truth === 'fall').length +
    ' labelled falls';
}

function add(selected) {
  const errors = [];
  for (const file of selected) {
    const name = file.name;
    if (
      !/\.(mp4|mov|avi|webm)$/i.test(name) ||
      !file.size ||
      file.size > Number(lab.limit) ||
      files.has(name) ||
      files.size >= 100
    ) {
      errors.push(name);
      continue;
    }
    files.set(name, file);
    const [
      source_dataset,
      participant_id,
      recording_id,
      label,
      activity,
      lighting,
      camera_angle,
      distance_m,
      condition,
    ] = name.slice(0, name.lastIndexOf('.')).split('__');
    records.set(name, {
      filename: name,
      source_dataset: participant_id ? source_dataset : '',
      participant_id,
      recording_id,
      ground_truth: label?.toLowerCase(),
      activity,
      lighting,
      camera_angle,
      distance_m,
      condition,
    });
  }
  labels();
  if (errors.length) notice('Invalid, duplicate or over limit: ' + errors.join(', '));
}
el('videos').onchange = run((event) => {
  add(event.target.files);
  event.target.value = '';
});
el('drop').ondragover = (event) => {
  event.preventDefault();
  el('drop').classList.add('over');
};
el('drop').ondragleave = () => el('drop').classList.remove('over');
el('drop').ondrop = (event) => {
  event.preventDefault();
  el('drop').classList.remove('over');
  if (!el('setup').disabled) add(event.dataTransfer.files);
};
el('reset').onclick = () => {
  files.clear();
  records.clear();
  labels();
};
function match(items, strict) {
  const seen = new Set();
  for (const item of items) {
    if (!records.has(item.filename) && !strict) continue;
    if (seen.has(item.filename) || !records.has(item.filename))
      throw Error('Unmatched or duplicate name: ' + item.filename);
    seen.add(item.filename);
  }
  for (const item of items) {
    if (!records.has(item.filename)) continue;
    const row = records.get(item.filename);
    for (const key of keys) {
      if (item[key] != null && item[key] !== '') row[key] = String(item[key]);
    }
    row.ground_truth = row.ground_truth?.toLowerCase();
  }
  labels();
  notice(seen.size + ' matched. Verify all fields before generating.');
}
el('reuse').onclick = run(async () => match(await api('labels'), false));
el('manifest').onchange = run(async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  event.target.value = '';
  if (file.size > 524288) throw Error('Use a CSV under 512 KiB.');
  const [head, ...rows] = parseCsv(await file.text());
  if (!head?.includes('filename') || new Set(head).size !== head.length)
    throw Error('Use the CSV template.');
  match(
    rows.map((values) => {
      if (values.length !== head.length) throw Error('CSV columns do not match header.');
      return Object.fromEntries(head.map((key, i) => [key, values[i]]));
    }),
    true,
  );
});

const deviceBox = el('collectDevice');
const locationHelp = el('locationHelp').textContent;
function toggleDevice() {
  el('deviceOptions').hidden = el('deviceOptions').disabled = !deviceBox.checked;
  el('locationHelp').textContent = deviceBox.checked
    ? 'This browser processes videos locally. Only annotations, metadata, hashes and numeric results go to Flask.'
    : locationHelp;
}
deviceBox.onchange = toggleDevice;
toggleDevice();

function links(id, names) {
  el(id).replaceChildren();
  for (const name of names) {
    const link = node('a', name.replace(/^rq2_/, ''));
    link.href = lab.api + '/' + current.id + '/download/' + link.textContent;
    link.download = link.textContent;
    el(id).append(link);
  }
}

{
  const changeRole = () => {
    const role = el('role').value;
    el('tuning').hidden = role !== 'development';
    el('importSettings').hidden = role === 'exploratory';
    el('attestation').hidden = role !== 'evaluation';
    el('unseen').checked = false;
    el('unseen').required = role === 'evaluation';
    el('lockFile').required = role === 'evaluation';
    el('lockFile').value = '';

    el('pose-v2').value = el('pose-v2').defaultValue;
    el('roleHelp').textContent = {
      exploratory: 'Use default thresholds for previously reviewed clips. Results are exploratory.',
      development: 'Use grouped development data. Import the previous development config to carry forward calibration attempts.',
      evaluation: 'Import the experiment config JSON. Locked settings apply automatically. Supply consistent participant or recording IDs.',
    }[role];
  };
  el('role').onchange = changeRole;
  changeRole();
  el('lockFile').onchange = run(async () => {
    const config = await readConfig();
    if (!config) return;
    el('pose-v2').value = JSON.stringify(config.thresholds['pose-v2'], null, 2);
  });
}

async function readConfig() {
  const file = el('lockFile').files[0];
  if (!file) return null;
  if (file.size > 8 * 1024 * 1024) throw Error('Use a smaller development history.');
  const config = JSON.parse(await file.text());
  if (!config.rq2 || !config.lock || config.role !== 'development') throw Error('Select a completed development config.');
  return config;
}

async function studySettings() {
  const role = el('role').value;
  const config = role === 'exploratory' ? null : await readConfig();
  if (role === 'evaluation' && !config) throw Error('Import the experiment config JSON.');
  const thresholds = {};
  if (role === 'development') {
    thresholds['pose-v2'] = JSON.parse(el('pose-v2').value);
  }
  return {role, thresholds,
    lock: config?.lock, unseen: el('unseen').checked};
}
function drawStudy(data) {
  const [rgb, silhouette, pair] = data.summary;
  const format = (v, unit = '') => v == null ? 'undefined' : v.toFixed(2) + unit;
  const pct = v => v == null ? 'undefined' : format(100 * v, '%');
  const loss = pair.relative_drop_percent;
  const accuracyLabel = pair.rgb_accuracy === 0 ? 'Zero RGB accuracy' : 'No common completed pairs';
  const observed = loss == null ? accuracyLabel + '. Relative loss is undefined.' :
    'Observed relative loss ' + format(loss, '%') + (loss < 10 ? ' is below 10%.' : ' is at least 10%.');
  el('roleTitle').textContent = ({exploratory: 'Exploratory', development: 'Development', evaluation: 'Locked evaluation'})[data.role] + ' · ' + pair.paired + ' of ' + data.total + ' paired recordings';
  el('finding').textContent = 'Full RGB ' + pct(pair.rgb_accuracy) + ' · Silhouette-only ' +
    pct(pair.silhouette_accuracy) + ' · Absolute drop ' + format(pair.absolute_drop_pp, ' pp') +
    ' · Excluded ' + pair.excluded + ' (' + pct(pair.excluded_fraction) + ').';
  el('inference').textContent = observed + ' ' + (loss < 0 ? 'Silhouette accuracy is higher. ' : '') +
    'The point estimate alone cannot establish the hypothesis.';
  const ci = pair.relative_ci_low_percent == null ? pair.interval_note :
    '95% paired cluster bootstrap interval [' + format(pair.relative_ci_low_percent, '%') +
      ', ' + format(pair.relative_ci_high_percent, '%') + '].';
  el('interval').textContent = ci + ' ' + pair.evidence;
  const metrics = ['TP', 'FN', 'FP', 'TN', 'accuracy', 'sensitivity', 'specificity', 'precision',
    'f1', 'balanced_accuracy', 'false_positive_rate', 'tracking_success', 'median_delay_ms',
    'technical_failures', 'technical_failure_rate'];
  table('performance', ['Metric', 'Full RGB', 'Silhouette-only'], metrics.map(key => [
    key === 'tracking_success' ? 'Tracking availability' : key === 'f1' ? 'F1' : key.replaceAll('_', ' '), ...[rgb, silhouette].map(row => key === 'median_delay_ms'
      ? format(row[key], ' ms') : (/^[TF][PN]$/.test(key) || key === 'technical_failures' ? row[key] : pct(row[key]))),
  ]));
  function decision(row, prefix) {
    const value = key => row[prefix + '_' + key];
    if (value('error')) return 'Failed · ' + value('error');
    const latency = value('delay_ms') == null ? '—' : format(value('delay_ms'), ' ms');
    return [value('prediction'), value('classification'), value('correct') ? 'correct' : 'incorrect',
      'tracking ' + pct(value('tracking_success')), 'delay ' + latency].join(' · ');
  }
  table('pairs', ['Filename', 'Ground truth', 'Full RGB', 'Silhouette-only', 'Status', 'Disagreement'],
    data.predictions.map(row => [row.filename, row.ground_truth, decision(row, 'rgb'),
      decision(row, 'silhouette'), row.processing_status, row.disagreement == null ? '—' : row.disagreement ? 'Yes' : 'No']));
  el('keepConfig').textContent = data.role === 'development'
    ? 'Save the experiment config JSON for the next development run or locked evaluation.' : '';
  showDevice(data, el, node, table);
  links('exports', data.exports);
}

function draw(data) {
  current = data;
  el('study').hidden = !!data;
  el('workspace').hidden = !data;
  if (!data) return;
  if (!data.rq2) {
    el('outcome').hidden = !data.exports?.length;
    el('delete').hidden = false;
    el('cancel').hidden = !data.busy;
    el('workspace').hidden = false;
    el('status').textContent = 'An earlier experiment is open.';
    if (data.phase === 'complete') links('exports', data.exports || []);
    return;
  }
  const { phase, busy, done, total, rows, predictions, summary } = data;
  const completed = phase === 'complete';
  el('status').textContent = data.message;
  el('details').textContent = done + ' / ' + total + ' clips';
  el('progress').max = total;
  el('progress').value = done;
  el('cancel').hidden = !busy && !uploading;
  el('resume').hidden = busy || uploading || phase !== 'upload';
  el('resume').textContent = 'Reselect remaining videos';
  if (data.error) notice(data.error);
  grid('prepared', rows.slice(0, phase === 'upload' ? done : total),
    ['filename', 'ground_truth', 'frames', 'empty_masks', 'error']);
  el('outcome').hidden = !completed;
  if (!completed) return;
  drawStudy(data);
}

let cancelled = false;
let localTask;
document.addEventListener('visibilitychange', () => {
  if (document.hidden && localTask) {
    localTask.abort(Error('Measurement interrupted. Keep this tab visible and reselect remaining videos.'));
  }
});
async function watch() {
  clearTimeout(polling);
  const data = await api('status');
  draw(data);
  if (!data || !data.rq2) return;
  if (data.busy) {
    polling = setTimeout(run(watch), 900);
  } else if (uploading && data.phase === 'upload' && !cancelled && !data.error) {
    const file = files.get(data.rows[data.done].filename);
    if (!file) throw Error('Reselect the indexed RGB files.');
    let payload = file;
    if (data.device) {
      if (document.hidden) throw Error('Keep this tab visible and reselect remaining videos.');
      localTask = new AbortController();
      try {
        payload = await measureClip(file, data, lab, message => {
          el('status').textContent = message;
        }, localTask.signal);
      } finally {
        localTask = null;
      }
      if (cancelled) return;
    }
    await api(data.id + '/clip/' + data.done, payload);
    files.delete(file.name);
    await watch();
  } else {
    uploading = false;
    files.clear();
    records.clear();
    el('labels').replaceChildren();
    el('videos').value = '';
    draw(data);
  }
}

el('study').onsubmit = run(async (event) => {
  event.preventDefault();
  el('setup').disabled = true;
  try {
    const settings = await studySettings();
    if (deviceBox.checked) {
      settings.device = deviceSettings(el('deviceId').value, el('repetitions').valueAsNumber);
    }
    await api('new', { mode: lab.mode, ...settings, clips: [...records.values()],
      consent: el('consent').checked });
    cancelled = false;
    uploading = true;
    el('videos').value = '';
    await watch();
  } finally {
    el('setup').disabled = false;
  }
});
el('resume').onclick = run(async () => {
  if (current.phase === 'upload') {
    const picker = node('input');
    picker.type = 'file';
    picker.multiple = true;
    picker.onchange = run(async () => {
      for (const file of picker.files) files.set(file.name, file);
      for (const row of current.rows.slice(current.done))
        if (!files.has(row.filename))
          throw Error('Reselect all remaining clips including ' + row.filename);
      cancelled = false;
      uploading = true;
      await watch();
    });
    picker.click();
  }
});
el('cancel').onclick = run(async () => {
  cancelled = true;
  localTask?.abort(Error('Cancelled. Reselect remaining videos to resume.'));
  uploading = false;
  await api(current.id + '/cancel', {});
  await watch();
});
el('delete').onclick = run(async () => {
  if (!confirm('Cancel processing and remove all inputs and measurements from memory?'))
    return;
  clearTimeout(polling);
  cancelled = true;
  localTask?.abort();
  uploading = false;
  await api(current.id + '/delete', {});
  location.reload();
});
run(watch)();
