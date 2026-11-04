import {startDevice} from './device-camera.js';

const el = id => document.getElementById(id);
const config = JSON.parse(el('device-config').textContent);
const canvas = el('silhouette');
const localEvents = [];
let stopDevice;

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
  stopDevice?.();
  stopDevice = null;
  canvas.width = 640;
  canvas.height = 360;
  el('start').disabled = false;
  el('stop').disabled = true;
  el('alert').hidden = true;
  status({message: message || 'Idle'});
  notice(message);
}

function showFrame(image, result) {
  if (canvas.width !== image.width || canvas.height !== image.height) {
    canvas.width = image.width;
    canvas.height = image.height;
  }
  canvas.getContext('2d').putImageData(image, 0, 0);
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
  stopDevice = startDevice(config, el('facing').value, showFrame, error => queueMicrotask(() => stopLocal(error)));
}

el('facing').onchange = () => {
  if (stopDevice) startLocal();
};
el('start').onclick = startLocal;
el('stop').onclick = () => stopLocal('Monitoring stopped.');
window.addEventListener('pagehide', pause);

function pause() {
  if (stopDevice) stopLocal('Monitoring paused. Tap Start camera to resume.');
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden) pause();
});
window.addEventListener('pageshow', event => {
  if (event.persisted) location.reload();
});
document.querySelector('.topbar a').addEventListener('click', pause);

renderEvents(localEvents);
if (!isSecureContext) notice('Open this page over HTTPS or localhost to use your camera.');
