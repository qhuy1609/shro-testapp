import { parseCsv } from './parse-csv.js';
const el = (id) => document.getElementById(id);
const lab = el('lab').dataset;
const files = new Map();
const records = new Map();
const study = lab.mode === 'study';
const detector = lab.mode !== 'advanced';
const keys = study ? [
  'ground_truth', 'participant_id', 'recording_id', 'activity', 'onset_ms', 'end_ms',
  'source_dataset', 'lighting', 'camera_angle', 'distance_m', 'condition', 'notes',
] : detector ? ['ground_truth'] : [
  'ground_truth',
  'participant_id',
  'recording_id',
  'source_dataset',
  'activity',
  'lighting',
  'camera_angle',
  'distance_m',
  'condition',
  'split',
  'notes',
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
      const choices =
        key === 'ground_truth'
          ? ['', 'fall', 'non-fall']
          : key === 'split'
            ? ['', 'train', 'validation', 'test']
            : null;
      const input = node(choices ? 'select' : 'input');
      if (choices) {
        for (const value of choices)
          input.add(new Option(value || (key === 'split' ? 'Seeded' : 'Choose label'), value));
      }
      input.setAttribute('aria-label', row.filename + ' ' + key);
      if (!choices) input.maxLength = 240;
      input.value = row[key] || '';
      input.required = key === 'ground_truth' || (!study && key === 'source_dataset');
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
    records.set(name, detector && !study ? { filename: name, ground_truth: label?.toLowerCase() } : {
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
    for (const key of keys) if (item[key] != null && item[key] !== '') row[key] = String(item[key]);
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

function curves(history) {
  el('plots').replaceChildren();
  for (const seed of current.options.seeds)
    for (const mode of ['rgb', 'silhouette']) {
      const rows = history.filter((r) => r.training_seed === seed && r.representation === mode);
      if (!rows.length) continue;
      const fig = node('figure');
      fig.append(
        node(
          'figcaption',
          mode.toUpperCase() + ' · seed ' + seed + ' · training (teal), validation (violet)',
        ),
      );
      const graph = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      graph.setAttribute('viewBox', '0 0 340 176');
      const top = Math.max(...rows.flatMap((r) => [r.training_loss, r.validation_loss]), 0.001);
      function shape(tag, attributes, text) {
        const obj = document.createElementNS(graph.namespaceURI, tag);
        for (const [key, v] of Object.entries(attributes)) obj.setAttribute(key, v);
        if (text !== undefined) obj.textContent = text;
        graph.append(obj);
      }
      for (let i = 0; i <= 2; i++) {
        shape('line', { x1: 50, x2: 320, y1: 20 + i * 60, y2: 20 + i * 60, stroke: 'var(--line)' });
        shape(
          'text',
          { x: 0, y: 25 + i * 60, fill: 'currentColor', 'font-size': 12 },
          ((top * (2 - i)) / 2).toFixed(3),
        );
      }
      shape('text', { x: 50, y: 164, fill: 'currentColor', 'font-size': 12 }, 'Epoch 1');
      if (rows.length > 1)
        shape('text', { x: 260, y: 164, fill: 'currentColor', 'font-size': 12 }, 'Epoch ' + rows.length);
      for (const [key, color] of [
        ['training_loss', 'var(--training)'],
        ['validation_loss', 'var(--validation)'],
      ]) {
        const pts = rows.map((r, i) => [
          50 + (i * 270) / Math.max(rows.length - 1, 1),
          140 - (120 * r[key]) / top,
        ]);
        shape('polyline', { points: pts.join(' '), fill: 'none', stroke: color, 'stroke-width': 2 });
        for (const [cx, cy] of pts) shape('circle', { cx, cy, r: 2.8, fill: color });
      }
      fig.append(graph);
      el('plots').append(fig);
    }
  grid('history', history, [
    'training_seed',
    'representation',
    'epoch',
    'training_loss',
    'validation_loss',
    'training_accuracy',
    'validation_accuracy',
  ]);
}

function review() {
  const seed = Number(el('seed').value);
  const metrics = current.summary.filter((r) => r.training_seed === seed);
  const all = metrics.filter((r) => r.group === 'overall');
  const acc = all.find((r) => r.metric === 'accuracy');
  const groups = acc.groups;
  const amount = acc.relative_loss_pct;
  const verdict =
    amount == null
      ? 'Undefined relative loss (zero baseline).'
      : (acc.observed_under_10pct ? 'Below' : 'At or above') +
        ' the observed 10% relative-loss target.';
  el('target').textContent =
    'Accuracy reduction: ' +
    number(acc.loss_pp) +
    ' pp · ' +
    (amount == null ? '-' : number(amount) + '% relative') +
    '. ' +
    verdict;
  function interval(prefix, scale) {
    if (acc[prefix + '_low'] == null) return '-';
    return [acc[prefix + '_low'], acc[prefix + '_high']].map((v) => number(v * scale)).join(' to ');
  }
  el('uncertainty').textContent =
    acc.clips +
    ' paired clips · ' +
    groups +
    ' independent groups. 95% accuracy intervals: RGB ' +
    interval('rgb', 100) +
    '%, silhouette ' +
    interval('silhouette', 100) +
    '%, paired loss ' +
    interval('loss_pp', 1) +
    ' pp. ' +
    acc.limitation +
    ' The observed difference does not establish equivalence or non-inferiority.';
  if (acc.relative_loss_pct_low != null) {
    el('uncertainty').textContent +=
      ' Paired relative loss interval: ' + interval('relative_loss_pct', 1) + '%.';
  }
  const summaryKeys = [
    'metric',
    'rgb',
    'silhouette',
    'loss_pp',
    'relative_loss_pct',
    'difference',
    'absolute_difference',
  ];
  const isCount = (r) => ['TP', 'TN', 'FP', 'FN'].includes(r.metric);
  grid(
    'overall',
    all.filter((r) => !isCount(r)),
    summaryKeys,
  );
  grid(
    'activities',
    metrics.filter((r) => r.group === 'activity' && !isCount(r)),
    ['value', 'clips', 'groups', ...summaryKeys],
  );
  el('matrices').replaceChildren();
  for (const model of ['rgb', 'silhouette']) {
    const count = (id) => all.find((r) => r.metric === id)[model];
    const div = node('div'),
      id = model + '-matrix';
    div.append(node('h3', model.toUpperCase()), node('div'));
    div.lastChild.id = id;
    el('matrices').append(div);
    table(
      id,
      ['Actual', 'Predicted fall', 'Predicted non-fall'],
      [
        ['Fall', count('TP'), count('FN')],
        ['Non-fall', count('FP'), count('TN')],
      ],
    );
  }
  const rows = current.predictions.filter(
    (r) => r.training_seed === seed && (!el('only').checked || r.disagreement),
  );
  grid('predictions', rows, [
    'filename',
    'ground_truth',
    'activity',
    'rgb_probability',
    'rgb_threshold',
    'rgb_prediction',
    'rgb_correct',
    'silhouette_probability',
    'silhouette_threshold',
    'silhouette_prediction',
    'silhouette_correct',
    'disagreement',
    'participant_id',
    'source_dataset',
    'rgb_latency_ms',
    'silhouette_latency_ms',
  ]);
}
if (!detector) el('only').onchange = review;
if (!detector) el('seed').onchange = review;

function links(id, names) {
  el(id).replaceChildren();
  for (const name of names) {
    const link = node('a', name);
    link.href = lab.api + '/' + current.id + '/download/' + name;
    link.download = name;
    el(id).append(link);
  }
}

const modes = () => [...el('detectors').querySelectorAll('input')];
if (study) {
  const changeRole = () => {
    const role = el('role').value;
    el('tuning').hidden = role !== 'development';
    el('importSettings').hidden = role === 'exploratory';
    el('attestation').hidden = role !== 'evaluation';
    el('unseen').checked = false;
    el('unseen').required = role === 'evaluation';
    el('lockFile').required = role === 'evaluation';
    el('lockFile').value = '';
    for (const input of modes()) {
      input.disabled = role === 'evaluation';
      input.checked = role !== 'evaluation' && input.defaultChecked;
    }
    for (const key of ['pose-v2', 'mask-v1']) el(key).value = el(key).defaultValue;
    el('roleHelp').textContent = {
      exploratory: 'Use default thresholds for previously reviewed clips. Results are exploratory.',
      development: 'Use grouped development data. Import the previous development config to carry forward calibration attempts.',
      evaluation: 'Import experiment_config.json. Locked settings apply automatically. Supply consistent participant or recording IDs.',
    }[role];
  };
  el('role').onchange = changeRole;
  changeRole();
  el('lockFile').onchange = run(async () => {
    const config = await readConfig();
    if (!config) return;
    for (const input of modes()) input.checked = config.modes.includes(input.value);
    for (const key of ['pose-v2', 'mask-v1']) el(key).value = JSON.stringify(config.thresholds[key], null, 2);
  });
}

async function readConfig() {
  const file = el('lockFile').files[0];
  if (!file) return null;
  if (file.size > 8 * 1024 * 1024) throw Error('Use a smaller development history.');
  const config = JSON.parse(await file.text());
  if (!config.lock || config.role !== 'development') throw Error('Select a completed development config.');
  return config;
}

async function studySettings() {
  const role = el('role').value;
  const config = role === 'exploratory' ? null : await readConfig();
  if (role === 'evaluation' && !config) throw Error('Import experiment_config.json.');
  const thresholds = {};
  if (role === 'development') {
    for (const key of ['pose-v2', 'mask-v1']) thresholds[key] = JSON.parse(el(key).value);
  }
  const selected = modes().filter(input => input.checked).map(input => input.value);
  if (!selected.length) throw Error('Choose at least one detector.');
  return {role, thresholds, modes: role === 'evaluation' ? config.modes : selected,
    lock: config?.lock, unseen: el('unseen').checked};
}

function drawStudy(data) {
  const titles = { exploratory: 'Exploratory', development: 'Development', evaluation: 'Locked evaluation' };
  el('roleTitle').textContent = titles[data.role] + ' · clip decisions';
  const byVideo = new Map(data.rows.map(row => [row.video_id, new Map()]));
  for (const row of data.predictions) byVideo.get(row.video_id).set(row.configuration, row);
  table('side', ['Clip', 'Truth', ...data.modes], data.rows.map(row => [
    row.filename, row.ground_truth, ...data.modes.map(mode => {
      const item = byVideo.get(row.video_id).get(mode);
      if (item.error) return item.error;
      const alert = item.first_alert_ms == null ? 'no alert' : number(item.first_alert_ms) + ' ms';
      return [item.classification, alert, (100 * item.tracking_success).toFixed(1) + '%'].join(' · ');
    }),
  ]));
  const metrics = ['configuration', 'completed', 'failed', 'TP', 'FN', 'FP', 'TN', 'accuracy',
    'sensitivity', 'specificity', 'precision', 'f1', 'false_positive_rate', 'balanced_accuracy',
    'pose_rate', 'mask_rate', 'completion', 'zero_pose', 'zero_masks', 'no_tracking', 'no_alert', 'median_delay_ms', 'false_alerts_hour'];
  const group = (kind) => data.summary.filter(item => item.kind === kind);
  grid('overallStudy', group('overall'), metrics);
  grid('activitiesStudy', group('activity'), ['activity', ...metrics]);
  grid('differences', group('paired'), ['configuration', 'comparator', 'paired', 'excluded',
    'difference_pp', 'relative_reduction_pct', 'reference_only', 'other_only', 'both_correct',
    'both_wrong', 'interval_low_pp', 'interval_high_pp', 'interval_note']);
  grid('trialsStudy', data.predictions, ['filename', 'configuration', 'status', 'error',
    'classification', 'max_score', 'alerts', 'early_alert', 'delay_ms', 'unavailable_frames',
    'uncertain_frames', 'review_intent', 'event_review', 'segmentation_ms', 'pose_ms', 'feature_ms', 'decision_ms']);
  el('keepConfig').textContent = data.role === 'development'
    ? 'Save experiment_config.json before deleting. Import it for the next attempt or locked evaluation.'
    : 'The data role and settings are recorded in the archive.';
  links('exports', data.exports);
}

function drawDetector(data) {
  const { phase, busy, done, total, rows, predictions, summary } = data;
  const completed = phase === 'complete';
  el('status').textContent = data.message;
  el('details').textContent = done + ' / ' + total + ' clips';
  el('progress').max = total;
  el('progress').value = done;
  el('cancel').hidden = !busy && !uploading;
  el('resume').hidden = busy || uploading || phase !== 'upload';
  el('resume').textContent = 'Reselect remaining videos';
  el('compare').hidden = busy || !['review', 'comparing'].includes(phase);
  el('compare').textContent = phase === 'review' ? 'Run comparison' : 'Resume comparison';
  if (data.error) notice(data.error);
  grid('prepared', rows.slice(0, phase === 'upload' ? done : total),
    ['filename', 'ground_truth', 'frames', 'empty_masks', 'error']);
  el('outcome').hidden = !completed;
  if (!completed) return;
  if (data.study) return drawStudy(data);
  const percent = (value) => value == null ? '-' : (value * 100).toFixed(2) + '%';
  const [rgb] = summary;
  const delta = rgb.rgb_minus_silhouette_pp;
  el('gap').textContent = rgb.paired + ' of ' + total + ' pairs completed. ' +
    (delta == null ? 'Accuracy difference unavailable.' :
      'RGB accuracy minus silhouette accuracy: ' + delta.toFixed(2) + ' percentage points.');
  table('pairs', ['Video', 'Truth', 'RGB', 'Silhouette', 'RGB pose', 'Silhouette pose', 'RGB error', 'Silhouette error'],
    predictions.map((r) => [r.filename, r.ground_truth, r.rgb_prediction, r.silhouette_prediction,
      percent(r.rgb_pose_rate), percent(r.silhouette_pose_rate), r.rgb_error, r.silhouette_error]));
  for (const item of summary) {
    table(item.input, ['Actual', 'Predicted fall', 'Predicted non-fall'],
      [['Fall', item.TP, item.FN], ['Non-fall', item.FP, item.TN]]);
  }
  table('scores', ['Input', 'Accuracy', 'Precision', 'Recall', 'Specificity', 'F1', 'Pose success', 'Failures'],
    summary.map((m) => [m.input, ...[m.accuracy, m.precision, m.sensitivity, m.specificity,
      m.f1, m.pose_success_rate].map(percent), m.failures]));
  links('exports', ['detector_pairs.csv', 'detector_metrics.csv']);
}

function draw(data) {
  const previous = current;
  current = data;
  el('study').hidden = !!data;
  el('workspace').hidden = !data;
  if (!data) return;
  if (lab.mode !== (data.study ? 'study' : data.options === null ? 'detector' : 'advanced')) {
    el('workspace').hidden = true;
    const target = data.study ? '?study=1' : data.options === null ? '' : '/advanced';
    const link = node('a', 'Open current experiment');
    link.href = lab.api + target;
    notice('An experiment is already open. ');
    el('notice').append(link);
    return;
  }
  if (detector) return drawDetector(data);
  const { busy, phase, rows, history, options } = data;
  const completed = phase === 'complete';
  el('status').textContent = data.message;
  el('details').textContent =
    data.done +
    ' / ' +
    data.total +
    (phase === 'training' ? ' epochs and paired tests' : ' clips') +
    (data.eta == null ? '' : ' · Rough ETA ' + data.eta + ' s') +
    ' · ' +
    options.size +
    ' px · ' +
    options.frames +
    ' frames · Seeds ' +
    options.seeds.join(', ');
  el('progress').max = data.total;
  el('progress').value = data.done;
  el('cancel').hidden = !busy && !uploading;
  el('resume').hidden = busy || uploading || completed || phase === 'review';
  el('resume').textContent = phase === 'upload' ? 'Continue pairing' : 'Resume training';
  if (data.error) notice(data.error);
  const warnings = rows.filter((r) => r.missing_masks || r.low_quality_masks);
  el('quality').textContent =
    (data.grouping_warning
      ? 'Missing participant IDs: recording groups cannot rule out the same person in different recordings. '
      : '') +
    warnings.length +
    ' clips with missing or suspect masks. Empty masks stay black. Every pair is included.';
  if (!previous || previous.done !== data.done || previous.phase !== phase) {
    const parts = ['train', 'validation', 'test'].map((split) => {
      const items = rows.filter((r) => r.split === split);
      const falls = items.filter((r) => r.ground_truth === 'fall').length;
      return [split, new Set(items.map((r) => r.independent_group)).size, falls, items.length - falls];
    });
    table('partitions', ['Partition', 'Groups', 'Falls', 'Non-falls'], parts);
    grid('review', rows, [
      'filename',
      'ground_truth',
      'participant_id',
      'recording_id',
      'independent_group',
      'split',
      'frame_count',
      'missing_masks',
      'low_quality_masks',
      'duration_ms',
      'source_dataset',
      'activity',
    ]);
    el('groups').textContent =
      rows.filter((r) => r.frame_count).length +
      ' / ' +
      rows.length +
      ' paired · empty or <1% / >90% foreground masks flagged';
  }
  el('approval').hidden = phase !== 'review' || busy;
  el('curves').hidden = !history.length;
  if (history.length && previous?.history.length !== history.length) curves(history);
  links(
    'checkpoint',
    data.checkpoints.map((k) => k + '.pt'),
  );
  el('results').hidden = !completed;
  if (completed && previous?.phase !== 'complete') {
    el('seed').replaceChildren(
      ...options.seeds.map((s, i) => new Option(s + (i === 0 ? ' · primary' : ''), s)),
    );
    links('exports', [
      'comparison_predictions.csv',
      'comparison_summary.csv',
      'training_history.csv',
      'dataset_manifest.csv',
      'experiment_config.json',
      'comparison.zip',
    ]);
    review();
  }
}

let cancelled = false;
async function watch() {
  clearTimeout(polling);
  const data = await api('status');
  draw(data);
  if (!data || lab.mode !== (data.study ? 'study' : data.options === null ? 'detector' : 'advanced')) return;
  if (data.busy) {
    polling = setTimeout(run(watch), 900);
  } else if (uploading && data.phase === 'upload' && !cancelled && !data.error) {
    const file = files.get(data.rows[data.done].filename);
    if (!file) throw Error('Reselect the indexed RGB files.');
    await api(data.id + '/clip/' + data.done, file);
    if (study) files.delete(file.name);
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
    const options = detector ? undefined : Object.fromEntries(
      [...el('options').querySelectorAll('[name]')].map((input) => [input.name, input.value]),
    );
    const settings = study ? await studySettings() : {};
    await api('new', { mode: lab.mode, options, ...settings, clips: [...records.values()],
      consent: el('consent').checked });
    cancelled = false;
    uploading = true;
    if (study) el('videos').value = '';
    await watch();
  } finally {
    el('setup').disabled = false;
  }
});
if (detector) el('compare').onclick = run(async () => {
  el('compare').hidden = true;
  await api(current.id + '/compare', {});
  await watch();
});
else el('train').onclick = run(async () => {
  if (!el('verified').checked) throw Error('Confirm your partition and mask review first.');
  await api(current.id + '/train', { reviewed: true });
  await watch();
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
  } else {
    await api(current.id + '/train', {});
    await watch();
  }
});
el('cancel').onclick = run(async () => {
  cancelled = true;
  uploading = false;
  await api(current.id + '/cancel', {});
  await watch();
});
el('delete').onclick = run(async () => {
  if (!confirm('Cancel processing and remove all inputs, checkpoints and measurements from memory?'))
    return;
  clearTimeout(polling);
  uploading = false;
  await api(current.id + '/delete', {});
  location.reload();
});
run(watch)();
