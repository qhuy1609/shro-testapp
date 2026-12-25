import {parseCsv} from './parse-csv.js';
const el = (id) => document.getElementById(id);
const lab = el('lab').dataset;
const clips = new Map();
const fields = {
  ground_truth: 'Ground truth',
  activity: 'Activity',
  participant_id: 'Participant ID',
  lighting: 'Lighting',
  camera_angle: 'Camera angle',
  distance_m: 'Distance (m)',
  condition: 'Other condition',
  notes: 'Notes',
  onset_ms: 'Onset (ms)',
  end_ms: 'End (ms)',
};
let path,
  cancelled,
  trials = [];

function node(tag, text) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  return element;
}

function input(key) {
  const label = node('label', fields[key]);
  const control = node(key === 'ground_truth' ? 'select' : 'input');
  if (key === 'ground_truth') {
    control.add(new Option('Choose label', ''));
    control.add(new Option('Fall', 'fall'));
    control.add(new Option('Non-fall', 'non-fall'));
  } else {
    control.maxLength = 240;
    if (key.endsWith('_ms') || key === 'distance_m') control.inputMode = 'decimal';
  }
  control.name = key;
  label.append(control);
  return label;
}

function annotations(row) {
  for (const key of ['onset_ms', 'end_ms']) {
    const control = row.querySelector('[name=' + key + ']');
    control.disabled = row.querySelector('select').value !== 'fall';
    if (control.disabled) control.value = '';
  }
}

function count() {
  el('count').textContent = clips.size + ' clips selected';
  el('run').disabled = !clips.size;
}

function addFiles(files) {
  const errors = [];
  for (const file of files) {
    if (
      !/\.(mp4|avi|mov|webm)$/i.test(file.name) ||
      !file.size ||
      file.size > Number(lab.limit) ||
      clips.size >= Number(lab.max) ||
      clips.has(file.name)
    ) {
      errors.push(file.name + ' (check format, size, limit or duplicate name)');
      continue;
    }
    const row = node('article');
    row.className = 'clip';
    const header = node('div');
    header.className = 'controls';
    const remove = node('button', 'Remove');
    remove.className = 'secondary';
    remove.type = 'button';
    remove.onclick = () => {
      clips.delete(file.name);
      row.remove();
      count();
    };
    const duration = node('small');
    const preview = document.createElement('video');
    const url = URL.createObjectURL(file);
    preview.preload = 'metadata';
    function release() {
      URL.revokeObjectURL(url);
      preview.removeAttribute('src');
    }
    preview.onloadedmetadata = () => {
      const seconds = preview.duration;
      if (Number.isFinite(seconds)) {
        duration.textContent = seconds.toFixed(2) + ' s' + (seconds < 8 ? ' · Short clip' : '');
        if (seconds < 8) duration.className = 'warning';
      }
      release();
    };
    preview.onerror = () => {
      duration.textContent = 'Duration pending decode';
      release();
    };
    preview.src = url;
    const label = input('ground_truth');
    label.querySelector('select').required = true;
    label.onchange = () => annotations(row);
    header.append(node('strong', file.name), duration, label, remove);
    const more = node('details');
    const inputs = node('div');
    inputs.className = 'fields';
    for (const key of Object.keys(fields).slice(1)) inputs.append(input(key));
    more.append(node('summary', 'Conditions and annotations'), inputs);
    row.append(header, more);
    el('clips').append(row);
    clips.set(file.name, { file, row });
    annotations(row);
  }
  el('info').textContent = errors.length ? 'Skipped: ' + errors.join(', ') : '';
  count();
}

function apply(row, values) {
  for (const control of row.querySelectorAll('input,select')) {
    if (Object.hasOwn(values, control.name)) control.value = values[control.name];
  }
  annotations(row);
}

function values(row) {
  return Object.fromEntries(
    Array.from(row.querySelectorAll('input,select'), (c) => [c.name, c.value.trim()]),
  );
}

for (const key of Object.keys(fields)) el('bulk').append(input(key));
el('apply').onclick = () => {
  const data = Object.fromEntries(Object.entries(values(el('bulk'))).filter(([, value]) => value));
  for (const { row } of clips.values()) apply(row, data);
};
el('clear').onclick = () => {
  clips.clear();
  el('clips').replaceChildren();
  count();
};
el('videos').onchange = (event) => {
  addFiles(event.target.files);
  event.target.value = '';
};
const drop = el('drop');
drop.ondragover = (event) => {
  event.preventDefault();
  drop.classList.add('over');
};
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = (event) => {
  event.preventDefault();
  drop.classList.remove('over');
  if (!el('setup').disabled) addFiles(event.dataTransfer.files);
};

// Parse quoted commas, escaped quotes, CRLF and embedded line breaks without a CDN.


el('manifest').onchange = async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  event.target.value = '';
  try {
    if (file.size > 512 * 1024) throw Error('Manifest exceeds 512 KiB.');
    const [headers, ...rows] = parseCsv(await file.text());
    if (
      !headers?.includes('filename') ||
      new Set(headers).size !== headers.length ||
      headers.some((k) => k !== 'filename' && !Object.hasOwn(fields, k))
    )
      throw Error('Use the CSV template column names.');
    const entries = new Map();
    for (const row of rows) {
      if (row.length !== headers.length) throw Error('CSV column count mismatch.');
      const data = Object.fromEntries(headers.map((k, i) => [k, row[i]]));
      if (row.some((value) => value.length > 240))
        throw Error('CSV values must be 240 characters or fewer.');
      if (!clips.has(data.filename) || entries.has(data.filename))
        throw Error('Unmatched or duplicate filename: ' + data.filename);
      if ('ground_truth' in data) {
        data.ground_truth = data.ground_truth.toLowerCase();
        if (!['fall', 'non-fall'].includes(data.ground_truth))
          throw Error('Expected Fall or Non-fall for ' + data.filename);
      }
      entries.set(data.filename, data);
    }
    if (el('setup').disabled) return;
    for (const [name, data] of entries) apply(clips.get(name).row, data);
    el('info').textContent = entries.size + ' matching annotations imported.';
  } catch (error) {
    el('info').textContent = error.message;
  }
};
async function api(url, body) {
  const options = { headers: { 'X-Research-Token': lab.token } };
  if (body !== undefined) {
    options.method = 'POST';
    if (body instanceof File) options.body = body;
    else {
      options.headers['Content-Type'] = 'application/json';
      options.body = JSON.stringify(body);
    }
  }
  const response = await fetch(url, options);
  if (response.status === 403) throw Error('Session expired. Sign in again.');
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw Error(
      error.error || 'Request failed (' + response.status + '). Check the upload limit and session.',
    );
  }
  return response.json();
}

const rates = [
  'accuracy',
  'sensitivity',
  'specificity',
  'precision',
  'f1',
  'false_positive_rate',
  'pose_success_rate',
];
function display(key, value) {
  if (value == null || value === '') return '-';
  if (rates.includes(key)) return (100 * value).toFixed(2) + '%';
  if (typeof value === 'number') return Number(value.toFixed(3));
  return value;
}
function table(id, rows, keys) {
  const parent = el(id);
  parent.replaceChildren();
  if (!rows.length) {
    parent.textContent = 'No matching trials or sufficient groups.';
    return;
  }
  const wrapper = node('div');
  wrapper.className = 'scroll';
  const grid = node('table');
  const head = grid.createTHead().insertRow();
  for (const key of keys) head.append(node('th', key.replaceAll('_', ' ')));
  const body = grid.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    if (['FP', 'FN'].includes(row.classification) || row.error) tr.className = 'error';
    for (const key of keys) tr.insertCell().textContent = display(key, row[key]);
  }
  wrapper.append(grid);
  parent.append(wrapper);
}

function review() {
  const selected = trials.filter(
    (r) => !el('mistakes').checked || ['FP', 'FN'].includes(r.classification),
  );
  table('trials', selected, [
    'filename',
    'ground_truth',
    'predicted_label',
    'classification',
    'error',
    'warning',
    'activity',
    'participant_id',
    'max_score',
    'mean_score',
    'alerts',
    'first_alert_ms',
    'onset_ms',
    'end_ms',
    'delay_ms',
    'processing_fps',
    'median_latency_ms',
    'p95_latency_ms',
    'pose_success_rate',
    'duration_ms',
    'frame_count',
    'lighting',
    'camera_angle',
    'distance_m',
    'condition',
    'notes',
    'status',
    'trial_id',
  ]);
}
el('mistakes').onchange = review;

function results(data) {
  trials = data.trials;
  const [all, ...groups] = data.metrics;
  table(
    'matrix',
    [
      {
        'Ground truth': 'Fall',
        'Predicted fall': 'TP · ' + all.TP,
        'Predicted non-fall': 'FN · ' + all.FN,
      },
      {
        'Ground truth': 'Non-fall',
        'Predicted fall': 'FP · ' + all.FP,
        'Predicted non-fall': 'TN · ' + all.TN,
      },
    ],
    ['Ground truth', 'Predicted fall', 'Predicted non-fall'],
  );
  const metrics = [
    'completed',
    'failed',
    ...rates.slice(0, 6),
    'median_delay_ms',
    'delay_count',
    'median_latency_ms',
    'p95_latency_ms',
  ];
  table(
    'metrics',
    metrics.map((k) => ({ Metric: k.replaceAll('_', ' '), Value: display(k, all[k]) })),
    ['Metric', 'Value'],
  );
  table('groups', groups, ['group', 'value', ...metrics, 'TP', 'TN', 'FP', 'FN']);
  el('mistakes').checked = false;
  review();
  el('downloads').replaceChildren();
  for (const file of [
    'trial_results.csv',
    'frame_metrics.csv',
    'summary_metrics.csv',
    'results.zip',
  ]) {
    const link = node('a', file === 'results.zip' ? 'Download ZIP' : file);
    link.href = path + '/download/' + file;
    link.download = file;
    el('downloads').append(link);
  }
  el('results').hidden = false;
}

el('cancel').onclick = async () => {
  cancelled = true;
  el('cancel').disabled = true;
  el('current').textContent = 'Cancelling…';
  try {
    await api(path + '/cancel', {});
  } catch (error) {
    el('info').textContent = error.message;
  }
};

el('experiment').onsubmit = async (event) => {
  event.preventDefault();
  if (
    !el('results').hidden &&
    !confirm('Replace these measurements? Download them before continuing.')
  )
    return;
  const entries = Array.from(clips.values());
  const metadata = entries.map(({ row, file }) => ({ filename: file.name, ...values(row) }));
  el('setup').disabled = el('run').disabled = true;
  el('progress').hidden = false;
  el('results').hidden = true;
  el('errors').replaceChildren();
  el('info').textContent = '';
  el('current').textContent = 'Preparing experiment…';
  const total = entries.length;
  let failed = 0,
    completed = 0;
  cancelled = false;
  function progress() {
    el('meter').max = total;
    el('meter').value = completed + failed;
    el('counts').textContent =
      completed +
      ' completed · ' +
      failed +
      ' failed or cancelled · ' +
      (total - completed - failed) +
      ' remaining';
  }
  progress();
  try {
    const settings = await api(lab.api, { experiment: el('name').value, clips: metadata });
    path = lab.api.slice(0, lab.api.lastIndexOf('/')) + '/' + settings.batch_id;
    el('settings').textContent = JSON.stringify(settings, null, 2);
    el('cancel').disabled = false;
    for (const [index, { file }] of entries.entries()) {
      if (cancelled) break;
      el('current').textContent = 'Processing ' + (index + 1) + ' of ' + total + ' · ' + file.name;
      const row = await api(path + '/trial/' + index, file);
      if (row.status === 'completed') completed++;
      else failed++;
      if (row.error || row.warning)
        el('errors').append(node('p', file.name + ' · ' + (row.error || row.warning)));
      progress();
    }
    el('cancel').disabled = true;
    const data = await api(path + '/results');
    el('current').textContent = data.cancelled ? 'Batch cancelled' : 'Batch complete';
    results(data);
    el('results').scrollIntoView();
  } catch (error) {
    el('current').textContent = 'Batch interrupted';
    el('info').textContent = error.message;
  } finally {
    el('cancel').disabled = true;
    el('setup').disabled = el('run').disabled = false;
  }
};
