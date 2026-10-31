'use strict';
const $ = id => document.getElementById(id);
const DEFAULTS = {
  // digital
  sensitivity: 60, mix: 100, radius: 2, align: 50, flowQuality: 'balanced', chroma: true, luma: false, osd: true,
  // analog
  aReplace: true, aRepair: true, aOsd: true, aSens: 50, aDenoise: 40, aChroma: 30, aStripes: 80, aFlicker: 80, aGap: 6, aFlow: 'balanced', aQuality: 'standard',
  codec: 'prores',
};
const RANGES = ['sensitivity', 'mix', 'radius', 'align', 'aSens', 'aDenoise', 'aChroma', 'aStripes', 'aFlicker', 'aGap'];
const SELECTS = ['flowQuality', 'aFlow', 'aQuality', 'codec'];
const CHECKS = ['chroma', 'luma', 'osd', 'aReplace', 'aRepair', 'aOsd'];
const STORE_KEY = 'fpv-cleaner-settings-v45';
const MODE_HINT = {
  analog: 'Analog video: rebuilds flashed/washed-out frames, repairs torn and sparkling areas, reduces grain and interference stripes.',
  digital: 'Digital video (DJI, Walksnail, HDZero): repairs wrong-colour blocks and casts from link breakup.',
};

let file = null;          // currently open file (server response)
let mode = 'analog';
let scan = null;          // latest scan status from the server
let scanTimer = null;
let previewData = null;
let previewCtrl = null;
let previewTimer = null;
let currentJob = null;

// ---------------------------------------------------------------- helpers
async function api(path, opts = {}) {
  const init = {...opts};
  if (opts.json !== undefined) {
    init.method = init.method || 'POST';
    init.headers = {'content-type': 'application/json'};
    init.body = JSON.stringify(opts.json);
    delete init.json;
  }
  const r = await fetch(path, init);
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = j.detail || msg; } catch { try { msg = await r.text(); } catch {} }
    throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
  }
  return r.json();
}
function fmtTime(s) {
  if (!isFinite(s)) return '–';
  const m = Math.floor(s / 60), r = s - m * 60;
  return `${m}:${r.toFixed(3).padStart(6, '0')}`;
}
function fmtDur(s) {
  if (!isFinite(s) || s < 0) return '–';
  s = Math.round(s);
  const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), r = s % 60;
  return h ? `${h}h ${m}m` : m ? `${m}m ${r}s` : `${r}s`;
}
function esc(s) { return String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c])); }

// ---------------------------------------------------------------- settings
function digitalSettings() {
  return {
    sensitivity: +$('sensitivity').value / 100, mix: +$('mix').value / 100, radius: +$('radius').value,
    align_tolerance: +$('align').value / 100, flow_quality: $('flowQuality').value,
    chroma_repair: $('chroma').checked, luma_repair: $('luma').checked, protect_osd: $('osd').checked,
  };
}
function analogSettings() {
  return {
    replace_frames: $('aReplace').checked, repair: $('aRepair').checked, protect_osd: $('aOsd').checked,
    sensitivity: +$('aSens').value / 100, denoise: +$('aDenoise').value / 100,
    chroma_denoise: +$('aChroma').value / 100, deinterference: +$('aStripes').value / 100,
    deflicker: +$('aFlicker').value / 100,
    max_gap: +$('aGap').value, flow_quality: $('aFlow').value, quality: $('aQuality').value,
  };
}
function requestBody(extra = {}) {
  return {mode, settings: digitalSettings(), analog: analogSettings(), ...extra};
}
function refreshLabels() {
  const pct = id => $(id + 'Out') && ($(id + 'Out').value = $(id).value + '%');
  ['sensitivity', 'mix', 'aSens', 'aDenoise', 'aChroma', 'aStripes', 'aFlicker'].forEach(pct);
  $('alignOut').value = $('align').value + '%';
  $('radiusOut').value = $('radius').value + ' frame' + ($('radius').value === '1' ? '' : 's');
  $('aGapOut').value = '±' + $('aGap').value + ' frames';
}
function saveSettings() {
  const s = {mode};
  RANGES.concat(SELECTS).forEach(k => s[k] = $(k).value);
  CHECKS.forEach(k => s[k] = $(k).checked);
  try { localStorage.setItem(STORE_KEY, JSON.stringify(s)); } catch {}
}
function applySettings(s) {
  RANGES.concat(SELECTS).forEach(k => { if (s[k] !== undefined) $(k).value = s[k]; });
  CHECKS.forEach(k => { if (s[k] !== undefined) $(k).checked = !!s[k]; });
  refreshLabels();
}
let stored = {};
try { stored = JSON.parse(localStorage.getItem(STORE_KEY) || '{}'); } catch {}
applySettings({...DEFAULTS, ...stored});

for (const id of RANGES.concat(['flowQuality', 'aFlow', 'aQuality']).concat(CHECKS)) {
  $(id).addEventListener('input', refreshLabels);
  $(id).addEventListener('change', () => { saveSettings(); schedulePreview(150); });
}
$('aSens').addEventListener('change', reclassify);
$('codec').addEventListener('change', saveSettings);
$('reset').onclick = () => { applySettings(DEFAULTS); saveSettings(); reclassify(); schedulePreview(0); };

function setMode(m, quiet) {
  mode = m;
  document.querySelectorAll('#modeSwitch button').forEach(b => b.classList.toggle('active', b.dataset.mode === m));
  $('analogControls').classList.toggle('hidden', m !== 'analog');
  $('digitalControls').classList.toggle('hidden', m !== 'digital');
  $('modeHint').textContent = MODE_HINT[m];
  document.querySelectorAll('.analog-only').forEach(o => { o.hidden = m !== 'analog'; });
  if (m !== 'analog' && $('debugView').value === 'estimate') $('debugView').value = 'repaired';
  if (!quiet) { saveSettings(); schedulePreview(0); }
}
document.querySelectorAll('#modeSwitch button').forEach(b => b.onclick = () => setMode(b.dataset.mode));
setMode(stored.mode || 'analog', true);

// ---------------------------------------------------------------- health
api('/api/health').then(h => {
  if (!h.ok) { $('status').classList.add('bad'); $('status').innerHTML = '<span class="dot"></span>' + esc(h.error); }
  else $('status').title = h.ffmpeg;
  const hq = h.hq || {};
  const opt = $('aQuality').querySelector('option[value="high"]');
  if (hq.available) {
    $('hqHint').textContent = `High uses RIFE to rebuild frames and FastDVDnet against grain. Runs on: ${hq.device}.`;
  } else {
    opt.disabled = true;
    if ($('aQuality').value === 'high') $('aQuality').value = 'standard';
    $('hqHint').textContent = 'High quality not installed yet. Double-click install-hq.command in the app folder, then restart the app.';
  }
}).catch(() => {});

// ---------------------------------------------------------------- opening files
const drop = $('drop'), fileInput = $('file');
drop.onclick = () => { if (!drop.classList.contains('busy')) fileInput.click(); };
drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]); };
fileInput.onchange = () => { if (fileInput.files[0]) uploadFile(fileInput.files[0]); fileInput.value = ''; };

function setDropState(title, sub, busy) {
  $('dropTitle').textContent = title;
  $('dropSub').textContent = sub;
  drop.classList.toggle('busy', !!busy);
}
function uploadFile(f) {
  setDropState('Copying… 0%', f.name, true);
  const fd = new FormData(); fd.append('file', f);
  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/upload');
  xhr.upload.onprogress = e => { if (e.lengthComputable) setDropState(`Copying… ${Math.round(100 * e.loaded / e.total)}%`, f.name, true); };
  xhr.onload = () => {
    if (xhr.status >= 200 && xhr.status < 300) { openWorkspace(JSON.parse(xhr.responseText)); return; }
    let msg = xhr.statusText; try { msg = JSON.parse(xhr.responseText).detail; } catch {}
    setDropState('Drop DVR footage here', 'Could not open: ' + msg, false);
  };
  xhr.onerror = () => setDropState('Drop DVR footage here', 'Upload failed. Is the app still running?', false);
  xhr.send(fd);
}
$('pathForm').onsubmit = async e => {
  e.preventDefault();
  const p = $('pathInput').value.trim();
  if (!p) return;
  setDropState('Opening…', p, true);
  try { openWorkspace(await api('/api/open', {json: {path: p}})); }
  catch (err) { setDropState('Drop DVR footage here', err.message, false); }
};

function openWorkspace(f) {
  file = f; previewData = null; scan = null;
  setDropState('Drop DVR footage here', "or click to choose a file (it gets copied into the app's work folder)", false);
  $('filename').textContent = f.name;
  $('filename').title = f.path || f.name;
  const badges = [
    `${f.width}×${f.height}`, `${f.fps.toFixed(3).replace(/\.?0+$/, '')} fps`, fmtDur(f.duration),
    `${f.codec} ${f.bits}-bit ${f.chroma === '420' ? '4:2:0' : f.chroma === '422' ? '4:2:2' : '4:4:4'}`,
    `${f.color_space}${f.color_range === 'pc' ? ' full' : ''}`, f.audio_codec ? `audio ${f.audio_codec}` : 'no audio',
  ].map(b => `<span class="badge">${esc(b)}</span>`);
  if (f.vfr) badges.push('<span class="badge warn" title="Variable frame rate: output is normalised to constant frame rate so audio stays in sync">VFR → CFR</span>');
  $('meta').innerHTML = badges.join('');
  // Keep the mode last used; only the very first time, guess from the resolution.
  setMode(stored.mode ? mode : (f.default_mode || mode), true);
  $('scrub').max = Math.max(0, f.duration - 1 / f.fps);
  $('scrub').step = 1 / f.fps;
  $('scrub').value = Math.min(f.duration * 0.25, 2);
  $('nextToSourceRow').classList.toggle('hidden', !f.path);
  $('timeline').classList.add('hidden');
  $('scanStatus').textContent = 'scanning…';
  $('before').removeAttribute('src'); $('after').removeAttribute('src');
  $('opener').classList.add('hidden');
  $('workspace').classList.remove('hidden');
  updateTimecode();
  updatePreview();
  pollScan();
}

$('close').onclick = async () => {
  if (currentJob && ['queued', 'processing'].includes(currentJob.status) && !confirm('A render is running. Close anyway? It keeps running in the background.')) return;
  if (file) { try { await api('/api/files/' + file.id, {method: 'DELETE'}); } catch {} }
  clearTimeout(scanTimer);
  file = null; previewData = null; scan = null;
  $('workspace').classList.add('hidden');
  $('opener').classList.remove('hidden');
};

// ---------------------------------------------------------------- clip scan + timeline
async function pollScan() {
  clearTimeout(scanTimer);
  if (!file) return;
  const id = file.id;
  try {
    const s = await api('/api/scan/' + id);
    if (!file || file.id !== id) return;
    scan = s;
    if (s.status === 'done') { renderScan(); return; }
    if (s.status === 'error') { $('scanStatus').textContent = 'scan failed'; $('scanStatus').title = s.error || ''; return; }
    $('scanStatus').textContent = `scanning ${Math.round(100 * (s.progress || 0))}%`;
  } catch { /* retry */ }
  scanTimer = setTimeout(pollScan, 600);
}
async function reclassify() {
  if (!file || !scan || scan.status !== 'done') return;
  try { scan = await api(`/api/scan/${file.id}/sensitivity?sensitivity=${+$('aSens').value / 100}`, {method: 'POST'}); renderScan(); } catch {}
}
function renderScan() {
  const s = scan;
  $('scanStatus').textContent = s.suspect ? `${s.suspect} damaged frame${s.suspect === 1 ? '' : 's'} (${s.severe} broken)` : 'no damaged frames found';
  $('scanStatus').title = (s.stripes ? 'Interference stripes detected. ' : '') + (s.static_layer ? 'OSD/static layer learned from the clip.' : '');
  $('stripesHint').textContent = s.stripes ? 'Interference stripes detected in this clip.' : 'No periodic interference detected in this clip.';
  const tl = $('timeline');
  const maxScore = Math.max(4, ...s.bars.map(b => Math.min(b.score, 20)));
  tl.innerHTML = s.bars.map(b => {
    const h = Math.max(6, 100 * Math.min(b.score, 20) / maxScore);
    const cls = b.severe ? 'bad' : b.bad ? 'mild' : '';
    return `<div class="${cls}" style="height:${h}%" data-t="${b.time}" title="${fmtTime(b.time)}${b.bad ? (b.severe ? ' · broken frame' : ' · damage') : ''}"></div>`;
  }).join('');
  tl.classList.remove('hidden');
}
$('timeline').onclick = e => { const t = e.target.dataset.t; if (t !== undefined) jumpTo(+t); };
function jumpBad(dir) {
  if (!scan || !scan.first_bad || !scan.first_bad.length) return;
  const t = +$('scrub').value, eps = 0.5 / file.fps;
  const list = scan.first_bad;
  const next = dir > 0 ? list.find(x => x > t + eps) : [...list].reverse().find(x => x < t - eps);
  if (next !== undefined) jumpTo(next);
}
$('nextBad').onclick = () => jumpBad(1);
$('prevBad').onclick = () => jumpBad(-1);
function jumpTo(t) { $('scrub').value = t; updateTimecode(); updatePreview(); }

// ---------------------------------------------------------------- preview
function updateTimecode() {
  if (!file) return;
  const t = +$('scrub').value;
  $('timecode').textContent = `${fmtTime(t)} · f${Math.round(t * file.fps)}`;
}
$('scrub').addEventListener('input', updateTimecode);
$('scrub').addEventListener('change', () => schedulePreview(0));
function step(n) {
  if (!file) return;
  const s = $('scrub');
  s.value = Math.min(+s.max, Math.max(0, +s.value + n / file.fps));
  updateTimecode(); schedulePreview(120);
}
$('prevFrame').onclick = () => step(-1);
$('nextFrame').onclick = () => step(1);
document.addEventListener('keydown', e => {
  if (!file || (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName) && e.target.type !== 'range')) return;
  if (e.key === 'ArrowLeft') { e.preventDefault(); step(e.shiftKey ? -10 : -1); }
  if (e.key === 'ArrowRight') { e.preventDefault(); step(e.shiftKey ? 10 : 1); }
  if (e.key === 'n') jumpBad(1);
  if (e.key === 'p') jumpBad(-1);
});

function schedulePreview(delay) {
  if (!file || !$('autoPreview').checked) return;
  clearTimeout(previewTimer);
  previewTimer = setTimeout(updatePreview, delay);
}
async function updatePreview() {
  if (!file) return;
  if (previewCtrl) previewCtrl.abort();
  const ctrl = previewCtrl = new AbortController();
  $('busy').classList.remove('hidden');
  try {
    const data = await api('/api/preview/' + file.id, {json: requestBody({time: +$('scrub').value}), signal: ctrl.signal});
    if (ctrl !== previewCtrl) return;
    previewData = data;
    renderView();
    let info;
    if (data.action !== undefined) {
      const what = {replaced: 'frame rebuilt from neighbours (signal lost)', corrected: 'washout corrected in place',
        repaired: `${data.repaired_percent.toFixed(1)}% of the frame repaired`,
        denoised: 'grain reduced', kept: 'unchanged (no usable neighbours)'}[data.action];
      const refs = data.ref_offsets.map((o, i) => o === null ? (i ? 'no later frame' : 'no earlier frame') : (o > 0 ? '+' + o : o)).join(' / ');
      info = `frame ${data.frame}${data.quality === 'high' ? ' · HQ' : ''}${data.suspect ? ' · damaged' : ''} · ${what} · references ${refs}${data.stripes ? ' · stripes removed' : ''} · ${Math.round(data.repair_ms)} ms`;
    } else {
      info = `frame ${data.frame} · ${data.refs} reference frame${data.refs === 1 ? '' : 's'} · ${data.repaired_percent.toFixed(2)}% repaired · ${Math.round(data.repair_ms)} ms`;
    }
    $('previewInfo').textContent = info;
    highlightTimeline(data.time);
  } catch (err) {
    if (err.name !== 'AbortError') $('previewInfo').textContent = 'Preview failed: ' + err.message;
  } finally {
    if (ctrl === previewCtrl) $('busy').classList.add('hidden');
  }
}
function highlightTimeline(t) {
  const bars = $('timeline').children;
  let best = null, bd = Infinity;
  for (const b of bars) { b.classList.remove('cur'); const d = Math.abs(+b.dataset.t - t); if (d < bd) { bd = d; best = b; } }
  if (best) best.classList.add('cur');
}
$('preview').onclick = updatePreview;
$('debugView').onchange = renderView;
function renderView() {
  if (!previewData) return;
  let v = $('debugView').value;
  if (!previewData.images[v]) v = 'repaired';
  $('before').src = previewData.images.original;
  $('after').src = previewData.images[v];
  $('rightLabel').textContent = {repaired: 'REPAIRED', overlay: 'MASK', diff: 'DIFFERENCE', estimate: 'REBUILT', confidence: 'CONFIDENCE', osd: 'STATIC LAYER'}[v];
}

// Before/after divider: repaired on the right of the line.
let dragging = false;
function moveDivider(clientX) {
  const rect = $('compare').getBoundingClientRect();
  const pct = 100 * Math.max(0, Math.min(rect.width, clientX - rect.left)) / rect.width;
  $('after').style.clipPath = `inset(0 0 0 ${pct}%)`;
  $('divider').style.left = pct + '%';
}
const cmp = $('compare');
cmp.addEventListener('pointerdown', e => { dragging = true; cmp.setPointerCapture(e.pointerId); moveDivider(e.clientX); });
cmp.addEventListener('pointermove', e => { if (dragging) moveDivider(e.clientX); });
cmp.addEventListener('pointerup', () => { dragging = false; });
cmp.addEventListener('pointercancel', () => { dragging = false; });

// ---------------------------------------------------------------- processing
$('process').onclick = async () => {
  if (!file) return;
  $('download').classList.add('hidden'); $('reveal').classList.add('hidden');
  $('resultBox').classList.add('hidden'); $('resultBox').classList.remove('error');
  $('process').disabled = true;
  $('progressWrap').classList.remove('hidden');
  $('progress').style.width = '0%';
  $('progressText').textContent = 'Starting…';
  try {
    currentJob = await api('/api/process/' + file.id, {json: requestBody({codec: $('codec').value, next_to_source: $('nextToSource').checked})});
    pollJob(currentJob.id);
  } catch (err) { showError(err.message); }
};
$('cancel').onclick = async () => {
  if (!currentJob) return;
  $('progressText').textContent = 'Cancelling…';
  try { await api(`/api/jobs/${currentJob.id}/cancel`, {method: 'POST'}); } catch {}
};
$('reveal').onclick = () => currentJob && api(`/api/reveal/${currentJob.id}`, {method: 'POST'}).catch(err => alert(err.message));

function showError(msg) {
  $('process').disabled = false;
  $('progressWrap').classList.add('hidden');
  const r = $('resultBox'); r.classList.remove('hidden'); r.classList.add('error');
  r.textContent = 'Error: ' + msg;
}
async function pollJob(id) {
  let j;
  try { j = await api('/api/jobs/' + id); }
  catch (err) { setTimeout(() => pollJob(id), 1500); return; }
  currentJob = j;
  const pct = (j.progress || 0) * 100;
  $('progress').style.width = pct.toFixed(1) + '%';
  if (j.status === 'processing') {
    if (j.phase === 'scanning') $('progressText').textContent = `Scanning clip… ${pct.toFixed(0)}%`;
    else {
      const remaining = j.fps > 0 ? (j.frames * (1 - j.progress)) / j.fps : NaN;
      $('progressText').textContent = `${pct.toFixed(1)}% · ${j.fps.toFixed(1)} fps · ${isFinite(remaining) ? fmtDur(remaining) + ' left' : 'estimating…'}`;
    }
  } else if (j.status === 'queued') $('progressText').textContent = 'Queued';
  if (j.status === 'done') {
    $('process').disabled = false; $('progressWrap').classList.add('hidden');
    const r = j.result, box = $('resultBox');
    box.classList.remove('hidden', 'error');
    const detail = j.mode === 'analog'
      ? `${r.replaced_frames} frames rebuilt, ${r.corrected_frames || 0} washouts corrected, ${r.repaired_frames} with repaired lines/bands.`
      : `${r.repaired_frames} frames repaired` + (r.repaired_frames ? `, ${r.mean_repaired_area_percent.toFixed(2)}% of each on average.` : '.');
    box.innerHTML = `<b>${esc(j.filename)}</b><br>${r.frames} frames in ${fmtDur(r.elapsed)} (${r.fps.toFixed(1)} fps). ${detail}` +
      (j.next_to_source ? `<br><span class="muted">Saved next to the original.</span>` : '');
    $('download').href = '/api/download/' + id; $('download').classList.remove('hidden');
    $('reveal').classList.remove('hidden');
    return;
  }
  if (j.status === 'error') { showError(j.error); return; }
  if (j.status === 'cancelled') { $('process').disabled = false; $('progressWrap').classList.add('hidden'); return; }
  setTimeout(() => pollJob(id), 700);
}
