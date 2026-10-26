const el = id => document.getElementById(id);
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
renderEvents(localEvents);
