import init, { Document, version, type Brush, type Op } from 'brush-wasm';
import { CameraFlightController, Viewport, syncDocumentToViewport, type NavigationMode, type Vec3 } from '@brush/web-editor';
import './style.css';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const PROMPT_SUGGESTIONS: Record<string, string[]> = {
  empty_room: [
    'Add a warm oak dining table centered in the room',
    'Add vertical wood acoustic slats along the back wall',
    'Add an L-shaped corner desk with a dark monitor',
  ],
  cluttered_room: [
    'Remove the three floating colored clutter cubes and keep the floor and back wall',
    'Remove the clutter cubes and place a centered coffee table',
  ],
  noisy_scan: [
    'Clean up this noisy rotated scan into a crisp aligned room',
    'Clean up the scan and place a dark walnut coffee table in the center of the room',
  ],
  unit_cube: [
    'Replace the cube with a 3-tier concentric cylindrical stone planter',
    'Replace the cube with an ergonomic office chair with 5-star base and armrests',
    'Scale the cube down to 0.45m tall and duplicate it into two warm wood side tables 3m apart',
  ],
};

function bytesToBase64(bytes: Uint8Array): string {
  let bin = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

function base64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

await init();
const engVer = version();
$('engine-version').textContent = `brush-3d ${engVer.engine} · ops ${engVer.ops}`;

const viewer = new Viewport($('viewport'));
viewer.setLeftButtonFree(false);
const flight = new CameraFlightController(viewer);
flight.start();

let navMode: NavigationMode = 'pedestal';
$('btn-nav-mode').addEventListener('click', () => {
  navMode = navMode === 'pedestal' ? 'first-person' : 'pedestal';
  viewer.setNavigationMode(navMode);
  $('btn-nav-mode').textContent = navMode === 'pedestal' ? 'Nav: Orbit' : 'Nav: Fly';
  $('btn-nav-mode').setAttribute('aria-pressed', String(navMode === 'first-person'));
  setStatus(
    navMode === 'first-person'
      ? 'Fly mode: WASD + Space/Shift (desktop) · 1-finger look, 2-finger pan/zoom, double-tap fly (mobile)'
      : 'Orbit mode: drag to orbit, scroll/pinch to zoom, WASD + Space/Shift to fly',
  );
});

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable;
}

window.addEventListener('keydown', (ev) => {
  if (isTypingTarget(ev.target)) return;
  if (!ev.ctrlKey && !ev.metaKey && !ev.altKey) {
    if (flight.keyDown(ev.key)) {
      ev.preventDefault();
      return;
    }
    if (ev.key.toLowerCase() === 'f') {
      ev.preventDefault();
      viewer.frame();
      return;
    }
  }
  if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'z') {
    ev.preventDefault();
    if (ev.shiftKey) $('btn-redo').click();
    else $('btn-undo').click();
  }
});

window.addEventListener('keyup', (ev) => {
  flight.keyUp(ev.key);
});

window.addEventListener('blur', () => {
  flight.clear();
});

let doc = new Document();
const syncedObjects = new Set<string>();
let sceneSig = '';
let sculptMode = false;
let activeBrush: Brush = 'draw';
let busy = false;
const person = { id: 'studio-user', kind: 'person' as const };

// Snapshot undo stack for full-mesh agent replacements
const snapshotStack: Uint8Array[] = [];
const redoSnapshots: Uint8Array[] = [];

viewer.setSurfacePicker((clientX, clientY) => {
  const { origin, dir } = viewer.ray(clientX, clientY);
  const hit = doc.pick(new Float32Array(origin), new Float32Array(dir));
  return hit ? { point: hit.point as Vec3, normal: hit.normal as Vec3, distance: hit.t } : null;
});

function setStatus(text: string) {
  $('status-text').textContent = text;
}

function refresh(frame = false) {
  const synced = syncDocumentToViewport(doc, viewer, {
    previousSignature: sceneSig,
    syncObjects: true,
    syncedObjectKeys: syncedObjects,
  });
  sceneSig = synced.signature;
  if (frame) viewer.frame();

  const s = doc.state();
  const m = doc.measure();
  $('mesh-stats').textContent =
    `${s.vertices.toLocaleString()} verts · ${s.faces.toLocaleString()} tris · ${m.surfaceArea.toFixed(1)} m²`;
  $<HTMLButtonElement>('btn-undo').disabled = !s.canUndo && snapshotStack.length === 0;
  $<HTMLButtonElement>('btn-redo').disabled = !s.canRedo && redoSnapshots.length === 0;
}

function loadPlyBytes(plyBytes: Uint8Array, label: string, pushSnapshot = false) {
  if (pushSnapshot && doc.state().vertices > 0) {
    snapshotStack.push(doc.export('ply'));
    redoSnapshots.length = 0;
  }
  const next = Document.open(plyBytes);
  doc.free();
  doc = next;
  syncedObjects.clear();
  sceneSig = '';
  refresh(true);
  setStatus(label);
}

// ---- Sculpting ----
const BRUSHES: Brush[] = ['draw', 'inflate', 'smooth', 'flatten', 'pinch', 'paint'];
for (const name of BRUSHES) {
  const btn = Object.assign(document.createElement('button'), {
    className: 'btn',
    textContent: name[0].toUpperCase() + name.slice(1),
  });
  btn.setAttribute('aria-pressed', String(name === activeBrush));
  btn.addEventListener('click', () => {
    activeBrush = name;
    for (const c of $('sculpt-brushes').children) c.setAttribute('aria-pressed', String(c === btn));
  });
  $('sculpt-brushes').append(btn);
}

const hexToRgb = (hex: string): Vec3 => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)) as Vec3;

function toggleSculpt(on: boolean) {
  sculptMode = on;
  $('btn-sculpt').setAttribute('aria-pressed', String(on));
  $('sculpt-bar').classList.toggle('hidden', !on);
  viewer.setLeftButtonFree(on);
}

$('btn-sculpt').addEventListener('click', () => toggleSculpt(!sculptMode));

let painting = false;
$('viewport').addEventListener('pointerdown', (ev) => {
  if (!sculptMode || ev.button !== 0) return;
  const { origin, dir } = viewer.ray(ev.clientX, ev.clientY);
  const hit = doc.pick(new Float32Array(origin), new Float32Array(dir));
  if (!hit) return;
  painting = true;
  const op: Op = {
    op: 'sculpt',
    brush: activeBrush,
    dabs: [{ center: hit.point as Vec3 }],
    radius: Number($<HTMLInputElement>('sculpt-radius').value),
    strength: Number($<HTMLInputElement>('sculpt-strength').value),
    color: hexToRgb($<HTMLInputElement>('sculpt-color').value),
    view: dir as Vec3,
  };
  doc.apply(op, person);
  refresh();
});

window.addEventListener('pointermove', (ev) => {
  if (!painting || !sculptMode) return;
  const { origin, dir } = viewer.ray(ev.clientX, ev.clientY);
  const hit = doc.pick(new Float32Array(origin), new Float32Array(dir));
  if (!hit) return;
  const op: Op = {
    op: 'sculpt',
    brush: activeBrush,
    dabs: [{ center: hit.point as Vec3 }],
    radius: Number($<HTMLInputElement>('sculpt-radius').value),
    strength: Number($<HTMLInputElement>('sculpt-strength').value),
    color: hexToRgb($<HTMLInputElement>('sculpt-color').value),
    view: dir as Vec3,
  };
  doc.apply(op, person);
  refresh();
});

window.addEventListener('pointerup', () => {
  painting = false;
});

// ---- Topbar actions ----
$('btn-frame').addEventListener('click', () => viewer.frame());

$('btn-undo').addEventListener('click', () => {
  if (doc.state().canUndo) {
    doc.undo();
    refresh();
    setStatus('Undid sculpt op');
  } else if (snapshotStack.length > 0) {
    const prev = snapshotStack.pop()!;
    redoSnapshots.push(doc.export('ply'));
    loadPlyBytes(prev, 'Reverted to previous mesh', false);
  }
});

$('btn-redo').addEventListener('click', () => {
  if (doc.state().canRedo) {
    doc.redo();
    refresh();
    setStatus('Redid sculpt op');
  } else if (redoSnapshots.length > 0) {
    const next = redoSnapshots.pop()!;
    snapshotStack.push(doc.export('ply'));
    loadPlyBytes(next, 'Restored agent mesh', false);
  }
});

$('btn-export-glb').addEventListener('click', () => {
  const glb = doc.export('glb');
  const blob = new Blob([glb as BlobPart], { type: 'model/gltf-binary' });
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: 'brush-scene.glb' });
  a.click();
  URL.revokeObjectURL(a.href);
});

$<HTMLInputElement>('file-input').addEventListener('change', async (ev) => {
  const file = (ev.target as HTMLInputElement).files?.[0];
  if (!file) return;
  try {
    const raw = new Uint8Array(await file.arrayBuffer());
    if (file.name.toLowerCase().endsWith('.glb')) {
      setStatus(`Converting ${file.name}…`);
      const resp = await fetch('/api/convert/glb-to-ply', { method: 'POST', body: raw });
      if (!resp.ok) throw new Error(await resp.text());
      const ply = new Uint8Array(await resp.arrayBuffer());
      loadPlyBytes(ply, `Imported ${file.name}`, true);
    } else {
      loadPlyBytes(raw, `Imported ${file.name}`, true);
    }
  } catch (e) {
    setStatus(`Import failed: ${e instanceof Error ? e.message : e}`);
  }
});

$('btn-fastpass').addEventListener('click', async () => {
  if (busy) return;
  busy = true;
  setStatus('Running deterministic Fast Pass…');
  try {
    const glb = doc.export('glb');
    const resp = await fetch('/api/fastpass', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ glb_base64: bytesToBase64(glb) }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Fast Pass failed');
    loadPlyBytes(base64ToBytes(data.ply_b64), `Fast Pass done (${data.stats.vertices.toLocaleString()} verts)`, true);
    appendAgentCard('Fast Pass completed cleanly.', true, (data.notes || []).join('\n'));
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    setStatus(`Fast Pass error: ${msg}`);
    appendAgentCard(msg, false);
  } finally {
    busy = false;
  }
});

// ---- Chat & Agent Loop ----
function appendUserMsg(text: string) {
  const el = document.createElement('div');
  el.className = 'msg msg-user';
  el.textContent = text;
  $('chat-log').append(el);
  $('chat-log').scrollTop = 1e9;
}

function appendAgentCard(text: string, ok: boolean, trace = '', elapsed?: number) {
  const el = document.createElement('div');
  el.className = `msg msg-agent ${ok ? 'msg-ok' : 'msg-err'}`;
  const body = document.createElement('div');
  body.textContent = text;
  el.append(body);
  if (trace) {
    const pre = document.createElement('div');
    pre.className = 'msg-trace';
    pre.textContent = trace;
    el.append(pre);
  }
  if (elapsed !== undefined) {
    const meta = document.createElement('div');
    meta.className = 'msg-meta';
    meta.textContent = `${elapsed.toFixed(1)}s`;
    el.append(meta);
  }
  $('chat-log').append(el);
  $('chat-log').scrollTop = 1e9;
  return el;
}

async function runPrompt(prompt: string) {
  const clean = prompt.trim();
  if (!clean || busy) return;
  busy = true;
  $<HTMLButtonElement>('btn-send').disabled = true;
  appendUserMsg(clean);

  const liveCard = appendAgentCard('Running Brush Agent…', true, 'Starting…');
  const provider = $<HTMLSelectElement>('provider-select').value;
  const model = $<HTMLSelectElement>('model-select').value;
  const reasoning_effort = $<HTMLSelectElement>('effort-select').value;

  try {
    const glb = doc.export('glb');
    setStatus(`Running ${model}…`);
    const startResp = await fetch('/api/agent/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        glb_base64: bytesToBase64(glb),
        prompt: clean,
        provider,
        model,
        backend: 'native',
        reasoning_effort,
      }),
    });
    const started = await startResp.json();
    if (!startResp.ok) throw new Error(started.error || 'Failed to start run');

    const runId: string = started.id;
    while (true) {
      await new Promise((r) => setTimeout(r, 900));
      const pollResp = await fetch(`/api/agent/runs/${runId}`);
      const state = await pollResp.json();
      const traceLines = (state.events || []).map((ev: any) => {
        if (ev.type === 'assistant') return `Turn ${ev.turn}: generated code`;
        if (ev.type === 'exec') return `Turn ${ev.turn}: python exit ${ev.returncode}`;
        if (ev.type === 'error') return `Error: ${ev.error}`;
        return String(ev.type || '');
      });
      const traceEl = liveCard.querySelector('.msg-trace');
      if (traceEl) traceEl.textContent = traceLines.join('\n') || `Working… (${state.elapsed_s}s)`;

      if (state.status === 'completed') {
        if (state.ply_b64) {
          loadPlyBytes(
            base64ToBytes(state.ply_b64),
            `Updated by ${model} in ${state.elapsed_s}s`,
            true,
          );
        }
        liveCard.firstElementChild!.textContent = state.reply || 'Updated mesh in viewport.';
        const meta = document.createElement('div');
        meta.className = 'msg-meta';
        meta.textContent = `${model} · ${state.elapsed_s}s · ${state.stats?.vertices?.toLocaleString() ?? '?'} verts`;
        liveCard.append(meta);
        break;
      }
      if (state.status === 'failed') {
        liveCard.classList.remove('msg-ok');
        liveCard.classList.add('msg-err');
        liveCard.firstElementChild!.textContent = state.error || 'Agent run failed';
        setStatus(`Agent failed: ${state.error || 'unknown error'}`);
        break;
      }
    }
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    liveCard.classList.remove('msg-ok');
    liveCard.classList.add('msg-err');
    liveCard.firstElementChild!.textContent = msg;
    setStatus(`Error: ${msg}`);
  } finally {
    busy = false;
    $<HTMLButtonElement>('btn-send').disabled = false;
    $('chat-log').scrollTop = 1e9;
  }
}

$('chat-form').addEventListener('submit', (ev) => {
  ev.preventDefault();
  const input = $<HTMLTextAreaElement>('prompt-input');
  const val = input.value;
  input.value = '';
  void runPrompt(val);
});

$<HTMLTextAreaElement>('prompt-input').addEventListener('keydown', (ev) => {
  if ((ev.ctrlKey || ev.metaKey) && ev.key === 'Enter') {
    ev.preventDefault();
    $('chat-form').dispatchEvent(new Event('submit'));
  }
});

// ---- Bootstrap presets & models ----
function renderChips(presetId: string) {
  const chips = $('prompt-chips');
  chips.innerHTML = '';
  for (const text of PROMPT_SUGGESTIONS[presetId] || PROMPT_SUGGESTIONS.empty_room) {
    const btn = Object.assign(document.createElement('button'), { className: 'chip', textContent: text });
    btn.addEventListener('click', () => {
      $<HTMLTextAreaElement>('prompt-input').value = text;
      void runPrompt(text);
    });
    chips.append(btn);
  }
}

async function loadPreset(id: string) {
  setStatus(`Loading preset ${id}…`);
  const resp = await fetch(`/api/presets/${id}.ply`);
  const ply = new Uint8Array(await resp.arrayBuffer());
  snapshotStack.length = 0;
  redoSnapshots.length = 0;
  loadPlyBytes(ply, `Loaded preset: ${id}`, false);
  renderChips(id);
}

let ollamaModels: string[] = ['bonsai-2:27b', 'bonsai-2:9b'];
let defaultOpenRouter = 'google/gemini-4-neon';

function populateModels() {
  const prov = $<HTMLSelectElement>('provider-select').value;
  const sel = $<HTMLSelectElement>('model-select');
  sel.innerHTML = '';
  const list = prov === 'ollama' ? ollamaModels : [defaultOpenRouter, 'anthropic/claude-sonnet-4'];
  for (const m of list) {
    const opt = document.createElement('option');
    opt.value = m;
    opt.textContent = m;
    sel.append(opt);
  }
}

$('provider-select').addEventListener('change', populateModels);

async function bootstrap() {
  try {
    const [healthResp, presetsResp] = await Promise.all([fetch('/api/health'), fetch('/api/presets')]);
    const health = await healthResp.json();
    if (Array.isArray(health.ollama_models) && health.ollama_models.length > 0) {
      ollamaModels = health.ollama_models;
      // Put bonsai-2:27b first if installed
      ollamaModels.sort((a, b) => (a === 'bonsai-2:27b' ? -1 : b === 'bonsai-2:27b' ? 1 : a.localeCompare(b)));
    }
    if (health.default_openrouter_model) defaultOpenRouter = health.default_openrouter_model;
    populateModels();

    const { presets } = await presetsResp.json();
    const sel = $<HTMLSelectElement>('preset-select');
    for (const p of presets) {
      const opt = document.createElement('option');
      opt.value = p.id;
      opt.textContent = p.name;
      sel.append(opt);
    }
    sel.addEventListener('change', () => void loadPreset(sel.value));
    await loadPreset(presets[0].id);
  } catch (e) {
    setStatus(`Backend unreachable — start \`brush-agent studio\` (${e instanceof Error ? e.message : e})`);
  }
}

void bootstrap();
