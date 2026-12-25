import {startDevice} from './device-camera.js';

const el = id => document.getElementById(id);
const config = JSON.parse(el('device-config').textContent);
const canvas = el('silhouette');
const localEvents = [];
let device;
const input = el('input-mode');
// Browser history may restore an old form value. Always begin with the private input.
input.value = 'silhouette';
let selected = input.value;

function resetPreview() {
  canvas.width = 640;
  canvas.height = 360;
  canvas.setAttribute('aria-label', (input.value === 'rgb' ? 'RGB' : 'Silhouette') + ' camera preview');
  el('alert').hidden = true;
  status();
}

function status({state = 'idle', message = 'Idle', score = 0, fps = 0, latency_ms = 0} = {}) {
  el('state-pill').textContent = state.replaceAll('_', ' ').toUpperCase();
  el('state-pill').dataset.state = state;
  el('message').textContent = message;
  el('score').textContent = Number(score).toFixed(3);
  el('fps').textContent = fps;
  el('latency').textContent = latency_ms + ' ms';
}

function notice(text = '') {
  el('notice').textContent = text;
  el('notice').hidden = !text;
}

function renderEvents(items) {
  const list = el('events');
  list.replaceChildren();
  if (!items.length) list.textContent = 'No events recorded.';
  for (const item of items.slice(0, 10)) {
    const card = document.createElement('article');
    card.className = 'event-card';
    const title = document.createElement('strong');
    title.textContent = item.event_type.replaceAll('_', ' ').toUpperCase();
    const time = document.createElement('time');
    time.textContent = new Date(item.created_at).toLocaleString();
    const score = document.createElement('span');
    score.textContent = 'Score ' + Number(item.score).toFixed(2);
    card.append(title, time, score);
    list.append(card);
  }
}

function stopLocal(message = '') {
  device?.stop();
  device = null;
  resetPreview();
  el('start').disabled = false;
  el('stop').disabled = true;
  status({message: message || 'Idle'});
  notice(message);
}

function showFrame(image, result) {
  if (canvas.width !== image.width || canvas.height !== image.height) {
    canvas.width = image.width;
    canvas.height = image.height;
  }
  try {
    canvas.getContext('2d').drawImage(image, 0, 0);
  } finally {
    image.close();
  }
  notice();
  status(result);
  if (result.confirmed_now) {
    const now = new Date();
    localEvents.unshift({created_at: now, event_type: 'fall_confirmed', score: result.score});
    localEvents.splice(10);
    renderEvents(localEvents);
    el('alert').textContent = 'Fall detected at ' + now.toLocaleTimeString() + '. Check on the person.';
    el('alert').hidden = false;
  }
  if (result.state === 'safe') el('alert').hidden = true;
}

function startLocal() {
  stopLocal();
  el('start').disabled = true;
  el('stop').disabled = false;
  notice('Opening camera and loading the detector…');
  // Defer synchronous capability errors until the cleanup function is assigned.
  const session = startDevice(config, el('facing').value, input.value, showFrame, error => queueMicrotask(() => {
    if (device === session) stopLocal(error);
  }));
  device = session;
}

input.oninput = input.onchange = () => {
  if (input.value === selected) return;
  selected = input.value;
  resetPreview();
  if (device) {
    notice('Switching input. Stand upright to establish a new reference.');
    device.switchMode(input.value);
  }
};
el('facing').onchange = () => {
  if (device) startLocal();
};
el('start').onclick = startLocal;
el('stop').onclick = () => stopLocal('Monitoring stopped.');
window.addEventListener('pagehide', pause);

function pause() {
  if (device) stopLocal('Monitoring paused. Tap Start camera to resume.');
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden) pause();
});
window.addEventListener('pageshow', event => {
  if (event.persisted) location.reload();
});
document.querySelector('.topbar a').addEventListener('click', pause);

resetPreview();
renderEvents(localEvents);
if (!isSecureContext) notice('Open this page over HTTPS or localhost to use your camera.');
