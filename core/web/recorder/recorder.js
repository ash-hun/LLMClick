// The wake word recorder: shows what to say, records it through the microphone settings of the agent's wake word, stores it.
const RATE = 16000;
const WORD_SECONDS = 2;
const PIECE_SECONDS = 60;
const LEAST_PIECE_SECONDS = 2;
const KINDS = { word: '이름', near: '비슷한 말', conversation: '일상 대화', background: '말 없는 배경음' };
// the same as the agent's wake.js: the detector must train on what it will hear
const AUDIO = { channelCount: 1, echoCancellation: true, noiseSuppression: true };
const $ = (id) => document.getElementById(id);

let plan = null;
let mic = null;         // {ctx, stream, track, node}
let taking = null;      // {slot, scene, frames, samples}
let busy = false;       // a short take is being stored
let last = null;        // id of the last stored take
let uploads = Promise.resolve();

function say(text, bad = false) {
  $('message').textContent = text;
  $('message').toggleAttribute('data-bad', bad);
}

async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if ($('token').value) headers.Authorization = `Bearer ${$('token').value}`;
  const response = await fetch(`/api/recordings${path}`, { ...options, headers });
  if (response.ok) return response;
  const body = await response.json().catch(() => ({}));
  const detail = Array.isArray(body.detail) ? body.detail.map((item) => item.msg).join('; ') : body.detail;
  throw new Error(detail || `서버 오류 ${response.status}`);
}

const long = (slot) => slot.kind === 'conversation' || slot.kind === 'background';
const slots = () => (plan ? plan.progress.filter((item) => item.split === $('split').value) : []);
const key = (item) => `${item.kind}/${item.word || ''}`;
const current = () => slots().find((item) => key(item) === $('slot').value);

function title(item) {
  const word = plan.words.find((candidate) => candidate.id === item.word);
  return word ? `${word.phrase} ${KINDS[item.kind]}` : KINDS[item.kind];
}

function options(select, entries) {
  const kept = select.value;
  select.replaceChildren(...entries.map(([value, text]) => new Option(text, value)));
  if (entries.some(([value]) => value === kept)) select.value = kept;
}

function draw() {
  options($('slot'), slots().map((item) => [key(item), title(item)]));
  options($('scene'), plan.scenes.map((scene) => [scene, scene]));
  const slot = current();
  $('say').textContent = slot ? slot.next_text || KINDS[slot.kind] : '';
  $('hint').textContent = !slot ? '' : long(slot)
    ? '다시 누를 때까지 60초씩 나눠 저장합니다. 다른 사람이 있으면 동의를 받고 녹음하세요. 이 안에서 에이전트 이름을 부르지 마세요.'
    : '누르면 2초 동안 녹음하고 바로 저장합니다.';
  $('progress').replaceChildren(...slots().map((item) => {
    const row = document.createElement('tr');
    const unit = long(item) ? '분' : '회';
    for (const text of [title(item), `${long(item) ? item.done.toFixed(1) : item.done} / ${item.goal}${unit}`]) {
      row.append(Object.assign(document.createElement('td'), { textContent: text }));
    }
    return row;
  }));
  buttons();
}

function buttons() {
  $('record').disabled = !mic || !plan || (busy && !taking);
  $('record').classList.toggle('on', !!taking);
  $('record').textContent = taking ? (long(taking.slot) ? '멈추기(스페이스)' : '녹음 중') : '녹음(스페이스)';
  for (const id of ['split', 'slot', 'scene', 'device', 'mic']) $(id).disabled = !!taking || busy;
  for (const id of ['listen', 'remove']) $(id).disabled = !last || !!taking || busy;
}

async function load() {
  try {
    plan = await (await api('/plan')).json();
    draw();
    return true;
  } catch (error) {
    say(error.message, true);
    return false;
  }
}

async function listDevices() {
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter((device) => device.kind === 'audioinput' && device.deviceId !== 'default');
  options($('device'), [['', '기본 마이크'], ...devices.map((device) => [device.deviceId, device.label || '이름 없는 마이크'])]);
}

async function closeMic() {
  if (!mic) return;
  const { ctx, stream, node } = mic;
  mic = null;
  node.port.onmessage = null;
  stream.getTracks().forEach((track) => track.stop());
  await ctx.close();
  $('level').value = 0;
}

async function openMic() {
  await closeMic();
  let stream = null;
  let ctx = null;
  try {
    const chosen = $('device').value;
    stream = await navigator.mediaDevices.getUserMedia({ audio: { ...AUDIO, ...(chosen ? { deviceId: { exact: chosen } } : {}) } });
    ctx = new AudioContext({ sampleRate: RATE });
    if (ctx.sampleRate !== RATE) throw new Error('이 브라우저는 16kHz 로 녹음하지 못합니다');
    await ctx.audioWorklet.addModule('capture-worklet.js');
    const node = new AudioWorkletNode(ctx, 'capture');
    const track = stream.getAudioTracks()[0];
    node.port.onmessage = (event) => heard(new Int16Array(event.data));
    ctx.createMediaStreamSource(stream).connect(node);
    await ctx.resume();
    mic = { ctx, stream, track, node };
    track.onended = () => { if (mic?.track === track) lost(); };
    const rate = track.getSettings().sampleRate;
    const warning = /airpods/i.test(track.label) ? '' : ' · 이름에 AirPods 가 없습니다. 다른 마이크인지 확인하세요';
    $('mic-state').textContent = `${track.label}, 트랙 ${rate ? `${rate}Hz` : '샘플레이트 모름'}${warning}`;
    await listDevices();
  } catch (error) {
    stream?.getTracks().forEach((track) => track.stop());
    if (ctx && !mic) await ctx.close();
    say(`마이크를 켜지 못했습니다: ${error.message}`, true);
  }
  buttons();
}

async function lost() {
  taking = null;
  await closeMic();
  $('mic-state').textContent = '마이크 연결이 끊겼습니다.';
  say('마이크가 끊겨 녹음 중이던 것은 저장하지 않았습니다.', true);
  buttons();
}

function heard(frame) {
  let peak = 0;
  for (const sample of frame) peak = Math.max(peak, Math.abs(sample));
  $('level').value = peak / 32768;
  if (!taking) return;
  taking.frames.push(frame);
  taking.samples += frame.length;
  const limit = (long(taking.slot) ? PIECE_SECONDS : WORD_SECONDS) * RATE;
  if (taking.samples < limit) return;
  if (long(taking.slot)) {
    flush(taking);
    taking = { ...taking, frames: [], samples: 0 };
  } else {
    stop();
  }
}

function wav(frames, samples) {
  const view = new DataView(new ArrayBuffer(44 + samples * 2));
  const ascii = (at, text) => [...text].forEach((char, i) => view.setUint8(at + i, char.charCodeAt(0)));
  ascii(0, 'RIFF'); view.setUint32(4, 36 + samples * 2, true); ascii(8, 'WAVEfmt ');
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, RATE, true); view.setUint32(28, RATE * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  ascii(36, 'data'); view.setUint32(40, samples * 2, true);
  let at = 44;
  for (const frame of frames) for (const sample of frame) { view.setInt16(at, sample, true); at += 2; }
  return view.buffer;
}

function flush(take) {
  const id = crypto.randomUUID().replaceAll('-', '');
  const settings = take.track.getSettings();
  const query = new URLSearchParams({ kind: take.slot.kind, split: take.slot.split, scene: take.scene, device: take.track.label });
  if (take.slot.word) { query.set('word', take.slot.word); query.set('text', take.slot.next_text); }
  for (const [name, value] of [['track_rate', settings.sampleRate], ['echo_cancellation', settings.echoCancellation],
    ['noise_suppression', settings.noiseSuppression], ['auto_gain', settings.autoGainControl]]) {
    if (typeof value === 'number' || typeof value === 'boolean') query.set(name, value);
  }
  const body = wav(take.frames, take.samples);
  // one at a time and in order; the same id, so a retry cannot store the take twice
  uploads = uploads.then(async () => {
    const send = () => api(`/${id}?${query}`, { method: 'PUT', headers: { 'Content-Type': 'audio/wav' }, body });
    try {
      const stored = await (await send().catch((error) => { if (error instanceof TypeError) return send(); throw error; })).json();
      last = id;
      const edge = stored.touches_edge ? ' 말이 앞뒤에서 잘렸을 수 있으니 들어보세요.' : '';
      say(`저장했습니다. ${stored.seconds.toFixed(1)}초, 최대 음량 ${Math.round(stored.peak * 100)}%.${edge}`);
    } catch (error) {
      say(`저장하지 않았습니다: ${error.message}`, true);
      if (taking && long(taking.slot)) taking = null;  // the next pieces would be refused too
    }
    await load();
  });
  return uploads;
}

function start() {
  const slot = current();
  if (!mic || !slot || taking || busy) return;
  $('player').pause();
  say('');
  taking = { slot, scene: $('scene').value, track: mic.track, frames: [], samples: 0 };
  buttons();
}

async function stop() {
  const take = taking;
  taking = null;
  busy = true;
  buttons();
  if (take.samples >= (long(take.slot) ? LEAST_PIECE_SECONDS * RATE : 1)) await flush(take);
  else await uploads;
  busy = false;
  buttons();
}

function toggle() {
  if (!taking) start();
  else if (long(taking.slot)) stop();
}

async function guarded(action) {
  try { await action(); } catch (error) { say(error.message, true); }
}

$('mic').onclick = async () => { await openMic(); if (!plan) await load(); };
$('device').onchange = () => { if (mic) openMic(); };
$('token').onchange = load;
$('split').onchange = () => { if (plan) draw(); };
$('slot').onchange = () => { if (plan) draw(); };
$('record').onclick = toggle;
$('listen').onclick = () => guarded(async () => {
  const blob = await (await api(`/${last}/audio`)).blob();
  if ($('player').src) URL.revokeObjectURL($('player').src);
  $('player').src = URL.createObjectURL(blob);
  $('player').hidden = false;
  await $('player').play();
});
$('remove').onclick = () => guarded(async () => {
  if (!confirm('방금 저장한 녹음을 지울까요? 이미 내보낸 폴더에 든 사본은 남습니다.')) return;
  await api(`/${last}`, { method: 'DELETE' });
  last = null;
  say('지웠습니다.');
  await load();
});
$('export').onclick = () => guarded(async () => {
  const result = await (await api('/export', { method: 'POST' })).json();
  $('exported').textContent = `녹음 ${result.takes}개를 ${result.directory} 에 내보냈습니다.`;
});
document.addEventListener('keydown', (event) => {
  if (event.code !== 'Space' || event.repeat || event.target.closest('input, select, button, audio')) return;
  event.preventDefault();
  toggle();
});
window.addEventListener('beforeunload', (event) => { if (taking || busy) event.preventDefault(); });
load();
