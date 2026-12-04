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

function stripCodeBlocks(text: string): string {
  return text.replace(/```[\s\S]*?```/g, '').trim();
}

function createLiveRunCard() {
  const card = document.createElement('div');
  card.className = 'msg msg-agent msg-ok msg-live';

  const header = document.createElement('div');
  header.className = 'live-header';
  const dot = document.createElement('span');
  dot.className = 'live-dot';
  const phaseEl = document.createElement('span');
  phaseEl.className = 'live-phase';
  phaseEl.textContent = 'Starting…';
  const timerEl = document.createElement('span');
  timerEl.className = 'live-timer';
  timerEl.textContent = '0.0s';
  header.append(dot, phaseEl, timerEl);

  const summaryEl = document.createElement('div');
  summaryEl.className = 'live-summary hidden';

  const details = document.createElement('details');
  details.className = 'trace-details';
  details.open = true;

  const detailsSummary = document.createElement('summary');
  detailsSummary.textContent = 'Behind the scenes';
  details.append(detailsSummary);

  const stepsEl = document.createElement('div');
  stepsEl.className = 'trace-steps';
  details.append(stepsEl);

  const reasoningEl = document.createElement('pre');
  reasoningEl.className = 'live-reasoning hidden';
  details.append(reasoningEl);

  const codeEl = document.createElement('pre');
  codeEl.className = 'live-code hidden';
  details.append(codeEl);

  const metaEl = document.createElement('div');
  metaEl.className = 'msg-meta hidden';

  card.append(header, summaryEl, details, metaEl);
  $('chat-log').append(card);
  $('chat-log').scrollTop = 1e9;

  return { card, header, dot, phaseEl, timerEl, summaryEl, details, detailsSummary, stepsEl, reasoningEl, codeEl, metaEl };
}

function renderStepsInto(container: HTMLElement, steps: any[]) {
  container.innerHTML = '';
  for (const s of steps) {
    const row = document.createElement('div');
    row.className = `step-item step-${s.status || 'generated'}`;

    const top = document.createElement('div');
    top.className = 'step-top';
    const label = document.createElement('span');
    const rcPart = s.returncode !== undefined ? ` · exit ${s.returncode}` : '';
    const vertPart = s.vertices !== undefined ? ` · ${Number(s.vertices).toLocaleString()} verts` : '';
    const scorePart = s.visual_score !== undefined && s.visual_score !== null ? ` · visual ${Number(s.visual_score).toFixed(0)}/100` : '';
    const rbPart = s.rolled_back_to !== undefined ? ` · rolled back → T${s.rolled_back_to}` : '';
    label.textContent = `Turn ${s.turn}${rcPart}${vertPart}${scorePart}${rbPart}`;
    top.append(label);

    if (s.code) {
      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'btn-copy';
      copyBtn.textContent = 'Copy Python';
      copyBtn.addEventListener('click', () => {
        void navigator.clipboard?.writeText(s.code);
        copyBtn.textContent = 'Copied';
        setTimeout(() => {
          copyBtn.textContent = 'Copy Python';
        }, 1200);
      });
      top.append(copyBtn);
    }
    row.append(top);

    if (s.preview_b64) {
      const img = document.createElement('img');
      img.className = 'step-preview';
      img.src = `data:image/png;base64,${s.preview_b64}`;
      img.alt = `Turn ${s.turn} 6-view visual verification sheet`;
      row.append(img);
    }
    if (s.critique) {
      const crit = document.createElement('div');
      crit.className = 'step-critique';
      crit.textContent = s.critique;
      row.append(crit);
    }
    if (s.code) {
      const pre = document.createElement('pre');
      pre.className = 'step-code';
      pre.textContent = s.code;
      row.append(pre);
    }
    if (s.stdout) {
      const out = document.createElement('pre');
      out.className = 'step-out';
      out.textContent = s.stdout;
      row.append(out);
    }
    if (s.stderr) {
      const err = document.createElement('pre');
      err.className = 'step-err';
      err.textContent = s.stderr;
      row.append(err);
    }
    container.append(row);
  }
}

async function waitForRunStream(
  runId: string,
  onEvent: (ev: any) => void,
): Promise<void> {
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      es.close();
      resolve();
    };
    const es = new EventSource(`/api/agent/runs/${runId}/stream`);
    es.onmessage = (msg) => {
      try {
        const ev = JSON.parse(msg.data);
        onEvent(ev);
        if (ev.type === 'done') finish();
      } catch {
        // ignore malformed chunk
      }
    };
    es.onerror = () => {
      // Fall back cleanly; caller will fetch final state or poll if still running
      finish();
    };
  });
}

async function runPrompt(prompt: string) {
  const clean = prompt.trim();
  if (!clean || busy) return;
  busy = true;
  $<HTMLButtonElement>('btn-send').disabled = true;
  appendUserMsg(clean);

  const ui = createLiveRunCard();
  const isGen3D = runMode === 'gen3d';
  const provider = isGen3D ? 'local-3d' : $<HTMLSelectElement>('provider-select').value;
  const modelInput = $<HTMLInputElement>('model-input');
  const model = isGen3D
    ? 'hunyuan3d-2mini'
    : modelInput.value.trim() || (provider === 'ollama' ? ollamaModels[0] : defaultOpenRouter);
  if (!isGen3D && modelInput.value.trim()) {
    try {
      localStorage.setItem(`brush_studio_model_${provider}`, model);
    } catch {
      // ignore storage errors
    }
  }
  const reasoning_effort = $<HTMLSelectElement>('effort-select').value;
  const api_key =
    !isGen3D && provider === 'openrouter' ? $<HTMLInputElement>('openrouter-key-input').value.trim() : '';
  const activeTools = isGen3D ? ['gen3d'] : Array.from(enabledTools);
  const heightRaw = $<HTMLInputElement>('gen3d-height').value.trim();
  const height_m = heightRaw ? Number(heightRaw) : undefined;

  const addTimelineBadge = (text: string, cls = '') => {
    const b = document.createElement('div');
    b.className = `timeline-line ${cls}`.trim();
    b.textContent = text;
    ui.stepsEl.append(b);
    $('chat-log').scrollTop = 1e9;
  };

  try {
    const glb = doc.export('glb');
    setStatus(isGen3D ? 'Running local 3D Gen (unloading Ollama)…' : `Running ${model}…`);
    const startResp = await fetch('/api/agent/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        mode: runMode,
        glb_base64: bytesToBase64(glb),
        prompt: clean,
        provider,
        model,
        backend: 'native',
        reasoning_effort,
        enabled_tools: activeTools,
        ...(height_m ? { height_m } : {}),
        ...(api_key ? { api_key } : {}),
      }),
    });
    const started = await startResp.json();
    if (!startResp.ok) throw new Error(started.error || 'Failed to start run');

    const runId: string = started.id;
    let streamText = '';
    let streamReasoning = '';

    await waitForRunStream(runId, (ev) => {
      if (ev.elapsed_s !== undefined) ui.timerEl.textContent = `${Number(ev.elapsed_s).toFixed(1)}s`;
      if (ev.phase) {
        ui.phaseEl.textContent = ev.phase;
        setStatus(`${model} · ${ev.phase}`);
      }

      if (ev.type === 'snapshot' && ev.state) {
        if (ev.state.phase) ui.phaseEl.textContent = ev.state.phase;
        if (ev.state.live_text) {
          streamText = ev.state.live_text;
          ui.codeEl.classList.remove('hidden');
          ui.codeEl.textContent = streamText;
        }
      } else if (ev.type === 'status') {
        addTimelineBadge(String(ev.message || ev.phase || 'Working…'));
      } else if (ev.type === 'inspect') {
        addTimelineBadge(`Inspected input: ${Number(ev.vertices).toLocaleString()} verts · ${Number(ev.faces).toLocaleString()} tris`);
      } else if (ev.type === 'turn_start') {
        streamText = '';
        streamReasoning = '';
        ui.codeEl.textContent = '';
        ui.reasoningEl.textContent = '';
        ui.reasoningEl.classList.add('hidden');
        addTimelineBadge(`Turn ${ev.turn} · Generating Python…`);
      } else if (ev.type === 'delta') {
        if (ev.kind === 'reasoning') {
          streamReasoning += ev.text || '';
          ui.reasoningEl.classList.remove('hidden');
          ui.reasoningEl.textContent = streamReasoning;
          ui.reasoningEl.scrollTop = 1e9;
        } else {
          streamText += ev.text || '';
          ui.codeEl.classList.remove('hidden');
          ui.codeEl.textContent = streamText;
          ui.codeEl.scrollTop = 1e9;
        }
        $('chat-log').scrollTop = 1e9;
      } else if (ev.type === 'exec_start') {
        addTimelineBadge(`Turn ${ev.turn} · Executing Python script…`);
      } else if (ev.type === 'exec') {
        const ok = ev.returncode === 0;
        addTimelineBadge(
          `Turn ${ev.turn} · Python exit ${ev.returncode}${ev.stderr && !ok ? `: ${String(ev.stderr).split('\n')[0]}` : ''}`,
          ok ? 'tl-ok' : 'tl-err',
        );
      } else if (ev.type === 'mesh_ready') {
        addTimelineBadge(
          `Turn ${ev.turn} · Built ${Number(ev.vertices).toLocaleString()} verts · ${Number(ev.faces).toLocaleString()} tris`,
          'tl-ok',
        );
      } else if (ev.type === 'preview' && ev.image_b64) {
        const img = document.createElement('img');
        img.className = 'step-preview';
        img.src = `data:image/png;base64,${ev.image_b64}`;
        img.alt = `Turn ${ev.turn} 6-view preview`;
        ui.stepsEl.append(img);
        $('chat-log').scrollTop = 1e9;
      } else if (ev.type === 'checkpoint') {
        addTimelineBadge(
          `Turn ${ev.turn} · Visual Verifier: ${Number(ev.score).toFixed(0)}/100 (new best)${ev.critique ? ` — ${ev.critique}` : ''}`,
          'tl-ok',
        );
      } else if (ev.type === 'rollback') {
        addTimelineBadge(
          `Turn ${ev.turn} · Rolled back to Turn ${ev.restored_turn}${ev.score !== undefined ? ` (${Number(ev.score).toFixed(0)} < ${Number(ev.best_score).toFixed(0)})` : ''}`,
          'tl-err',
        );
      } else if (ev.type === 'error') {
        addTimelineBadge(`Error: ${ev.error}`, 'tl-err');
      }
    });

    // Fetch final state (and poll briefly if SSE dropped early)
    let state: any;
    while (true) {
      const pollResp = await fetch(`/api/agent/runs/${runId}`);
      state = await pollResp.json();
      if (state.elapsed_s !== undefined) ui.timerEl.textContent = `${Number(state.elapsed_s).toFixed(1)}s`;
      if (state.status !== 'running') break;
      await new Promise((r) => setTimeout(r, 700));
    }

    ui.card.classList.remove('msg-live');
    ui.header.classList.add('hidden');
    ui.codeEl.classList.add('hidden');
    ui.reasoningEl.classList.add('hidden');

    if (Array.isArray(state.steps) && state.steps.length > 0) {
      renderStepsInto(ui.stepsEl, state.steps);
      const nCode = state.steps.filter((s: any) => s.code).length;
      ui.detailsSummary.textContent = `Behind the scenes · ${state.steps.length} turn${state.steps.length === 1 ? '' : 's'}${nCode ? ` · ${nCode} script${nCode === 1 ? '' : 's'}` : ''}`;
      ui.details.open = false;
    } else {
      ui.details.classList.add('hidden');
    }

    if (state.status === 'completed') {
      if (state.ply_b64) {
        loadPlyBytes(
          base64ToBytes(state.ply_b64),
          `Updated by ${model} in ${state.elapsed_s}s`,
          true,
        );
      }
      const cleanReply = stripCodeBlocks(state.reply || '');
      ui.summaryEl.textContent = cleanReply || 'Updated mesh in viewport.';
      ui.summaryEl.classList.remove('hidden');
      const toolsTag = activeTools.length > 0 ? `${activeTools.length} tools` : 'base Python+uv';
      ui.metaEl.textContent = `${model} · ${toolsTag} · ${state.elapsed_s}s · ${state.stats?.vertices?.toLocaleString() ?? '?'} verts`;
      ui.metaEl.classList.remove('hidden');
    } else {
      ui.card.classList.remove('msg-ok');
      ui.card.classList.add('msg-err');
      ui.summaryEl.textContent = state.error || 'Agent run failed';
      ui.summaryEl.classList.remove('hidden');
      ui.details.open = true;
      setStatus(`Agent failed: ${state.error || 'unknown error'}`);
    }
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    ui.card.classList.remove('msg-ok', 'msg-live');
    ui.card.classList.add('msg-err');
    ui.header.classList.add('hidden');
    ui.summaryEl.textContent = msg;
    ui.summaryEl.classList.remove('hidden');
    setStatus(`Error: ${msg}`);
  } finally {
    busy = false;
    $<HTMLButtonElement>('btn-send').disabled = false;
    $('chat-log').scrollTop = 1e9;
  }
}

function submitPrompt() {
  const input = $<HTMLTextAreaElement>('prompt-input');
  const val = input.value.trim();
  if (!val || busy) return;
  input.value = '';
  input.blur();
  void runPrompt(val);
}

$('chat-form').addEventListener('submit', (ev) => {
  ev.preventDefault();
  submitPrompt();
});

// On mobile Safari/Chrome, tapping Send while the textarea is focused can trigger blur/keyboard
// resize and swallow the subsequent click event; preventing default on pointerdown keeps the tap solid.
$('btn-send').addEventListener('pointerdown', (ev) => {
  if (ev.pointerType === 'touch') {
    ev.preventDefault();
    submitPrompt();
  }
});

$('btn-send').addEventListener('click', (ev) => {
  ev.preventDefault();
  submitPrompt();
});

$<HTMLTextAreaElement>('prompt-input').addEventListener('keydown', (ev) => {
  if (ev.isComposing) return;
  if (ev.key === 'Enter' && (!ev.shiftKey || ev.ctrlKey || ev.metaKey)) {
    ev.preventDefault();
    submitPrompt();
  }
});

// ---- Mobile layout tabs & visual viewport height sync ----
const isMobileLayout = () => window.matchMedia('(max-width: 820px)').matches;
if (isMobileLayout()) {
  ($<HTMLDetailsElement>('agent-settings')).open = false;
}

for (const tab of $('mobile-tabs').querySelectorAll<HTMLButtonElement>('.mobile-tab')) {
  tab.addEventListener('click', () => {
    const view = tab.dataset.view || 'split';
    $('workspace').dataset.mobileView = view;
    for (const other of $('mobile-tabs').querySelectorAll<HTMLButtonElement>('.mobile-tab')) {
      other.setAttribute('aria-selected', String(other === tab));
    }
    requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
  });
}

if (window.visualViewport) {
  const syncViewportHeight = () => {
    if (!isMobileLayout()) {
      document.documentElement.style.removeProperty('--app-height');
      return;
    }
    document.documentElement.style.setProperty('--app-height', `${Math.round(window.visualViewport!.height)}px`);
  };
  window.visualViewport.addEventListener('resize', syncViewportHeight);
  syncViewportHeight();
}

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

type ToolDef = { id: string; name: string; description: string; default: boolean };

let availableTools: ToolDef[] = [
  { id: 'mesh_builder', name: 'MeshBuilder', description: 'Curved & architectural primitives with +Z-up to +Y-up GLB export.', default: true },
  { id: 'edit_ops', name: 'Edit Ops', description: 'from_glb, delete_box, transform_box, duplicate_box.', default: true },
  { id: 'scene_inspect', name: 'Scene Inspector', description: 'Pre-computed component & point-cloud JSON report + slice_clusters.', default: true },
  { id: 'fastpass', name: 'Fast Pass', description: 'Deterministic <1s room scan reconstruction.', default: true },
  { id: 'vision', name: 'Vision Feedback', description: '2x2 orthographic preview PNGs for multimodal models.', default: false },
];

const TOOLS_STORAGE = 'brush_studio_enabled_tools';
const enabledTools = new Set<string>();

function loadSavedTools() {
  enabledTools.clear();
  try {
    const raw = localStorage.getItem(TOOLS_STORAGE);
    if (raw !== null) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        const valid = new Set(availableTools.map((t) => t.id));
        for (const id of parsed) if (valid.has(id)) enabledTools.add(id);
        return;
      }
    }
  } catch {
    // ignore storage errors
  }
  for (const t of availableTools) if (t.default) enabledTools.add(t.id);
}

function saveTools() {
  try {
    localStorage.setItem(TOOLS_STORAGE, JSON.stringify(Array.from(enabledTools)));
  } catch {
    // ignore storage errors
  }
}

let runMode: 'agent' | 'gen3d' = 'agent';

function setRunMode(mode: 'agent' | 'gen3d') {
  runMode = mode;
  for (const btn of $('mode-switch').querySelectorAll<HTMLButtonElement>('.mode-btn')) {
    btn.setAttribute('aria-selected', String(btn.dataset.mode === mode));
  }
  $('agent-llm-panel').classList.toggle('hidden', mode === 'gen3d');
  $('gen3d-panel').classList.toggle('hidden', mode !== 'gen3d');
  $('btn-send').textContent = mode === 'gen3d' ? 'Generate 3D' : 'Run Agent';
  $<HTMLTextAreaElement>('prompt-input').placeholder =
    mode === 'gen3d'
      ? 'Describe a 3D object (e.g. realistic oak tree with spreading branches and leafy canopy)…'
      : 'Describe any edit, cleanup, or 3D object to build…';
  updateAgentSummaryBadge();
}

for (const btn of $('mode-switch').querySelectorAll<HTMLButtonElement>('.mode-btn')) {
  btn.addEventListener('click', () => setRunMode((btn.dataset.mode as 'agent' | 'gen3d') || 'agent'));
}

function updateAgentSummaryBadge() {
  const badge = $('agent-summary-badge');
  if (runMode === 'gen3d') {
    badge.textContent = '3D Gen · Hunyuan3D-2mini';
    return;
  }
  const modelVal = $<HTMLInputElement>('model-input').value.trim();
  const shortModel = modelVal ? modelVal.split('/').pop() || modelVal : $<HTMLSelectElement>('provider-select').value;
  const toolsPart = enabledTools.size > 0 ? `${enabledTools.size} tools` : 'base';
  badge.textContent = `${shortModel} · ${toolsPart}`;
}

function renderToolPills() {
  const container = $('tool-pills');
  container.innerHTML = '';

  const basePill = document.createElement('span');
  basePill.className = 'tool-pill tool-pill-base';
  basePill.textContent = 'Python + uv';
  basePill.title = 'Always available: base Python environment with numpy, trimesh, PIL, and arbitrary PyPI packages via uv (PEP 723 # /// script)';
  container.append(basePill);

  for (const t of availableTools) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'tool-pill';
    btn.textContent = t.name;
    btn.title = t.description;
    btn.setAttribute('aria-pressed', String(enabledTools.has(t.id)));
    btn.addEventListener('click', () => {
      if (enabledTools.has(t.id)) enabledTools.delete(t.id);
      else enabledTools.add(t.id);
      btn.setAttribute('aria-pressed', String(enabledTools.has(t.id)));
      saveTools();
      updateAgentSummaryBadge();
    });
    container.append(btn);
  }
  updateAgentSummaryBadge();
}

$('btn-tools-base').addEventListener('click', () => {
  enabledTools.clear();
  saveTools();
  renderToolPills();
});

$('btn-tools-all').addEventListener('click', () => {
  for (const t of availableTools) enabledTools.add(t.id);
  saveTools();
  renderToolPills();
});

loadSavedTools();
renderToolPills();

let ollamaModels: string[] = ['bonsai-2:27b', 'bonsai-2:9b'];
let defaultOpenRouter = 'anthropic/claude-sonnet-4';
let serverHasOpenRouterKey = false;

const OPENROUTER_SUGGESTIONS = [
  'anthropic/claude-sonnet-4',
  'google/gemini-2.5-pro',
  'google/gemini-2.5-flash',
  'openai/gpt-4.1',
  'qwen/qwen3-coder',
  'deepseek/deepseek-chat-v3-0324',
];

const OPENROUTER_KEY_STORAGE = 'brush_studio_openrouter_key';

const keyInput = $<HTMLInputElement>('openrouter-key-input');
try {
  const savedKey = localStorage.getItem(OPENROUTER_KEY_STORAGE);
  if (savedKey) keyInput.value = savedKey;
} catch {
  // ignore storage errors
}

keyInput.addEventListener('input', () => {
  try {
    const val = keyInput.value.trim();
    if (val) localStorage.setItem(OPENROUTER_KEY_STORAGE, val);
    else localStorage.removeItem(OPENROUTER_KEY_STORAGE);
  } catch {
    // ignore storage errors
  }
});

$('btn-toggle-key').addEventListener('click', () => {
  const showing = keyInput.type === 'text';
  keyInput.type = showing ? 'password' : 'text';
  $('btn-toggle-key').textContent = showing ? 'Show' : 'Hide';
});

function populateModels(resetEffort = false) {
  const prov = $<HTMLSelectElement>('provider-select').value;
  const datalist = $('model-suggestions');
  const modelInput = $<HTMLInputElement>('model-input');
  datalist.innerHTML = '';

  const openRouterList = Array.from(new Set([defaultOpenRouter, ...OPENROUTER_SUGGESTIONS]));
  const list = prov === 'ollama' ? ollamaModels : openRouterList;
  for (const m of list) {
    const opt = document.createElement('option');
    opt.value = m;
    datalist.append(opt);
  }

  let savedModel = '';
  try {
    savedModel = localStorage.getItem(`brush_studio_model_${prov}`) || '';
  } catch {
    savedModel = '';
  }
  modelInput.value = savedModel || list[0] || '';
  modelInput.placeholder =
    prov === 'ollama' ? 'Ollama model (e.g. bonsai-2:27b)' : 'OpenRouter model (e.g. anthropic/claude-sonnet-4)';

  const isOpenRouter = prov === 'openrouter';
  $('openrouter-key-row').classList.toggle('hidden', !isOpenRouter);
  keyInput.placeholder = serverHasOpenRouterKey
    ? 'Using server env key (paste to override)'
    : 'sk-or-v1-… OpenRouter API key';

  if (resetEffort) {
    $<HTMLSelectElement>('effort-select').value = isOpenRouter ? 'default' : 'none';
  }
  updateAgentSummaryBadge();
}

$<HTMLInputElement>('model-input').addEventListener('change', () => {
  const prov = $<HTMLSelectElement>('provider-select').value;
  const val = $<HTMLInputElement>('model-input').value.trim();
  updateAgentSummaryBadge();
  if (!val) return;
  try {
    localStorage.setItem(`brush_studio_model_${prov}`, val);
  } catch {
    // ignore storage errors
  }
});

$('provider-select').addEventListener('change', () => populateModels(true));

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
    serverHasOpenRouterKey = Boolean(health.has_openrouter_key);
    if (Array.isArray(health.available_tools) && health.available_tools.length > 0) {
      availableTools = health.available_tools;
      loadSavedTools();
      renderToolPills();
    }
    if (health.gen3d) {
      $('gen3d-status').textContent = health.gen3d.ready
        ? `${health.gen3d.detail} · auto-unloads Ollama VRAM`
        : `${health.gen3d.detail} Run: ${health.gen3d.setup_hint}`;
    }
    populateModels(false);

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
