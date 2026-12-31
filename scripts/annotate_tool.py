#!/usr/bin/env python3
"""Lightweight local browser-based YOLO bounding-box annotator.

Zero external dependencies beyond the Python standard library + Pillow.
Reads images from dataset/images/{train,val} and reads/writes standard YOLO
.txt labels directly to dataset/labels/{train,val}.

Usage:
    python3 scripts/annotate_tool.py --dataset dataset --port 8765
"""

import argparse
import json
import mimetypes
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Wasteer YOLO Annotator — gas_cylinder</title>
<style>
  :root {
    --bg: #0f1419;
    --panel: #171e26;
    --border: #2a3441;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #22c55e;
    --accent-dim: rgba(34, 197, 94, 0.22);
    --warn: #f59e0b;
    --danger: #ef4444;
    --blue: #3b82f6;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; overflow: hidden;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  .title { font-weight: 700; font-size: 15px; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 11px; padding: 2px 8px; border-radius: 999px; font-weight: 600; text-transform: uppercase; }
  .badge-train { background: rgba(59, 130, 246, 0.2); color: #93c5fd; border: 1px solid rgba(59, 130, 246, 0.4); }
  .badge-val { background: rgba(168, 85, 247, 0.2); color: #d8b4fe; border: 1px solid rgba(168, 85, 247, 0.4); }
  .progress { font-size: 13px; color: var(--muted); }
  .controls { display: flex; gap: 8px; align-items: center; }
  button {
    background: #212a36; color: var(--text); border: 1px solid var(--border);
    padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 13px; font-weight: 500;
  }
  button:hover { background: #2c3847; }
  button.primary { background: #16a34a; border-color: #22c55e; color: #fff; }
  button.primary:hover { background: #15803d; }
  button.warn { background: #92400e; border-color: #f59e0b; color: #fef3c7; }
  button.danger { background: #7f1d1d; border-color: #ef4444; color: #fee2e2; }
  main { display: flex; flex: 1; min-height: 0; }
  .sidebar-left {
    width: 250px; background: var(--panel); border-right: 1px solid var(--border);
    display: flex; flex-direction: column; overflow: hidden;
  }
  .sidebar-header { padding: 10px 12px; font-size: 12px; font-weight: 700; color: var(--muted); text-transform: uppercase; border-bottom: 1px solid var(--border); }
  .file-list { flex: 1; overflow-y: auto; padding: 6px; }
  .file-item {
    display: flex; align-items: center; justify-content: space-between;
    padding: 7px 9px; border-radius: 6px; cursor: pointer; font-size: 12px; margin-bottom: 2px;
  }
  .file-item:hover { background: #212a36; }
  .file-item.active { background: #1f3347; border: 1px solid #3b82f6; }
  .file-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 145px; }
  .pill { font-size: 10px; padding: 1px 6px; border-radius: 999px; font-weight: 600; }
  .pill-pos { background: rgba(34,197,94,0.2); color: #86efac; }
  .pill-neg { background: rgba(148,163,184,0.2); color: #cbd5e1; }
  .pill-todo { background: rgba(245,158,11,0.2); color: #fcd34d; }
  .workspace {
    flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center;
    position: relative; overflow: hidden; background: #090d11; padding: 16px;
  }
  #canvasWrap { position: relative; display: flex; align-items: center; justify-content: center; max-width: 100%; max-height: 100%; }
  canvas { cursor: crosshair; box-shadow: 0 8px 32px rgba(0,0,0,0.6); border: 1px solid var(--border); background: #000; }
  .status-bar {
    position: absolute; bottom: 10px; left: 50%; transform: translateX(-50%);
    background: rgba(23, 30, 38, 0.92); border: 1px solid var(--border);
    padding: 6px 14px; border-radius: 999px; font-size: 12px; color: var(--muted);
    display: flex; gap: 16px; pointer-events: none;
  }
  .sidebar-right {
    width: 280px; background: var(--panel); border-left: 1px solid var(--border);
    display: flex; flex-direction: column; overflow-y: auto; padding: 12px; gap: 14px;
  }
  .card { background: #11171e; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
  .card h3 { margin: 0 0 8px 0; font-size: 12px; text-transform: uppercase; color: var(--muted); letter-spacing: 0.04em; }
  .box-list { display: flex; flex-direction: column; gap: 6px; max-height: 220px; overflow-y: auto; }
  .box-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 6px 8px; background: #18202a; border-radius: 6px; font-size: 12px; cursor: pointer;
    border: 1px solid transparent;
  }
  .box-row.selected { border-color: var(--accent); background: #172b21; }
  .box-row .del { color: #f87171; font-weight: 700; cursor: pointer; padding: 0 4px; }
  .rules { font-size: 12px; line-height: 1.5; color: #cbd5e1; margin: 0; padding-left: 16px; }
  .rules li { margin-bottom: 5px; }
  .kbd { background: #212a36; border: 1px solid var(--border); border-radius: 4px; padding: 1px 5px; font-size: 11px; font-family: monospace; }
  #toast {
    position: fixed; top: 56px; right: 20px; background: #16a34a; color: #fff;
    padding: 8px 14px; border-radius: 6px; font-size: 13px; font-weight: 600;
    opacity: 0; transition: opacity 0.2s; pointer-events: none; z-index: 99;
  }
  #toast.show { opacity: 1; }
</style>
</head>
<body>
<header>
  <div class="title">
    <span>Wasteer YOLO Annotator</span>
    <span id="splitBadge" class="badge badge-train">train</span>
    <span id="currentFile" style="color:#93c5fd; font-weight:500;">—</span>
  </div>
  <div class="progress" id="progressText">Loading...</div>
  <div class="controls">
    <button onclick="prevImage()" title="Previous (A / Left)">← Prev</button>
    <button onclick="nextImage()" title="Next (D / Right)">Next →</button>
    <button class="warn" onclick="markNegative()" title="Mark Verified Negative (N)">Mark Negative (0 boxes)</button>
    <button onclick="undoBox()" title="Undo (Z)">Undo</button>
    <button class="danger" onclick="deleteSelected()" title="Delete Selected (Del)">Delete Box</button>
    <button class="primary" onclick="saveCurrent(true)" title="Save (S)">Save</button>
  </div>
</header>

<main>
  <aside class="sidebar-left">
    <div class="sidebar-header">Dataset Images</div>
    <div class="file-list" id="fileList"></div>
  </aside>

  <section class="workspace" id="workspace">
    <div id="canvasWrap">
      <canvas id="canvas"></canvas>
    </div>
    <div class="status-bar">
      <span id="imgMeta">—</span>
      <span id="cursorMeta">Drag to draw a box</span>
      <span id="warnMeta" style="color:#fbbf24;"></span>
    </div>
  </section>

  <aside class="sidebar-right">
    <div class="card">
      <h3>Boxes in Image (<span id="boxCount">0</span>)</h3>
      <div class="box-list" id="boxList"></div>
    </div>
    <div class="card">
      <h3>Guideline Quick Reference</h3>
      <ul class="rules">
        <li><b>Class 0:</b> <code>gas_cylinder</code> (LPG, propane, welding/O2/acetylene, camping canisters, rusted tanks).</li>
        <li><b>Include</b> valves, neck collars, and foot-rings.</li>
        <li><b>Exclude</b> fire extinguishers, open drums, pipes, plastic cans, small aerosol sprays.</li>
        <li><b>Occlusion:</b> Label if ≥25% visible &amp; clearly a gas cylinder. Box visible part only.</li>
        <li><b>Stacks:</b> Label each separable cylinder individually.</li>
        <li><b>Tiny:</b> Skip objects smaller than 16×16 px.</li>
        <li><b>Negatives:</b> Click <i>Mark Negative</i> to save an empty <code>.txt</code> file.</li>
      </ul>
    </div>
    <div class="card">
      <h3>Shortcuts &amp; Editing</h3>
      <div style="font-size:12px; line-height:1.8; color:#cbd5e1;">
        <b>Click box</b> (or list) to select<br/>
        <b>Drag handles</b> to resize edges/corners<br/>
        <b>Drag inside</b> selected box to move<br/>
        <span class="kbd">Shift</span> + drag: draw over selected box<br/>
        <span class="kbd">Esc</span> Deselect box<br/>
        <span class="kbd">A</span> / <span class="kbd">D</span> Prev / Next image<br/>
        <span class="kbd">N</span> Mark Verified Negative<br/>
        <span class="kbd">Z</span> Undo last edit<br/>
        <span class="kbd">Del</span> Delete selected box<br/>
        <span class="kbd">S</span> Save current label file
      </div>
    </div>
  </aside>
</main>

<div id="toast">Saved!</div>

<script>
let items = [];
let idx = 0;
let boxes = []; // [{cls: 0, xc, yc, w, h}]
let undoStack = [];
let selectedIdx = -1;
let img = new Image();
let scale = 1;

// Interaction state: "idle" | "drawing" | "moving" | "resizing"
let mode = "idle";
let activeHandle = null; // "nw"|"n"|"ne"|"e"|"se"|"s"|"sw"|"w"
let startX = 0, startY = 0, curX = 0, curY = 0;
let origRect = null; // {x1, y1, x2, y2} in canvas px
let dragSnapshot = null;

const HANDLE_SIZE = 9;
const HANDLE_HIT = 11;
const HANDLE_CURSORS = {
  nw: "nwse-resize", se: "nwse-resize",
  ne: "nesw-resize", sw: "nesw-resize",
  n: "ns-resize", s: "ns-resize",
  e: "ew-resize", w: "ew-resize",
};

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

function cloneBoxes(arr) {
  return arr.map(b => ({ cls: b.cls, xc: b.xc, yc: b.yc, w: b.w, h: b.h }));
}

function pushUndo(snapshot) {
  undoStack.push(snapshot);
  if (undoStack.length > 50) undoStack.shift();
}

function boxToRect(b) {
  const x1 = (b.xc - b.w / 2) * canvas.width;
  const y1 = (b.yc - b.h / 2) * canvas.height;
  const x2 = (b.xc + b.w / 2) * canvas.width;
  const y2 = (b.yc + b.h / 2) * canvas.height;
  return { x1, y1, x2, y2 };
}

function rectToBox(r, cls = 0) {
  const x1 = Math.max(0, Math.min(canvas.width, Math.min(r.x1, r.x2)));
  const x2 = Math.max(0, Math.min(canvas.width, Math.max(r.x1, r.x2)));
  const y1 = Math.max(0, Math.min(canvas.height, Math.min(r.y1, r.y2)));
  const y2 = Math.max(0, Math.min(canvas.height, Math.max(r.y1, r.y2)));
  return {
    cls,
    xc: ((x1 + x2) / 2) / canvas.width,
    yc: ((y1 + y2) / 2) / canvas.height,
    w: (x2 - x1) / canvas.width,
    h: (y2 - y1) / canvas.height,
  };
}

function getHandles(b) {
  const { x1, y1, x2, y2 } = boxToRect(b);
  const mx = (x1 + x2) / 2;
  const my = (y1 + y2) / 2;
  return {
    nw: { x: x1, y: y1 }, n: { x: mx, y: y1 }, ne: { x: x2, y: y1 },
    e:  { x: x2, y: my }, se: { x: x2, y: y2 }, s: { x: mx, y: y2 },
    sw: { x: x1, y: y2 }, w:  { x: x1, y: my },
  };
}

function hitTestHandle(px, py, b) {
  const handles = getHandles(b);
  for (const [name, pt] of Object.entries(handles)) {
    if (Math.abs(px - pt.x) <= HANDLE_HIT && Math.abs(py - pt.y) <= HANDLE_HIT) {
      return name;
    }
  }
  return null;
}

function hitTestBox(px, py) {
  // Prefer smallest-area box containing (px, py) so overlapping boxes are easy to pick
  let best = -1;
  let bestArea = Infinity;
  for (let i = 0; i < boxes.length; i++) {
    const r = boxToRect(boxes[i]);
    if (px >= r.x1 && px <= r.x2 && py >= r.y1 && py <= r.y2) {
      const area = (r.x2 - r.x1) * (r.y2 - r.y1);
      if (area < bestArea) {
        bestArea = area;
        best = i;
      }
    }
  }
  return best;
}

function showToast(msg, bg="#16a34a") {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.style.background = bg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 1200);
}

async function fetchList() {
  const res = await fetch("/api/list");
  items = await res.json();
  renderFileList();
  if (items.length > 0) {
    const params = new URLSearchParams(window.location.search);
    const targetImg = params.get("img");
    const targetSel = params.get("sel");
    let startIdx = 0;
    if (targetImg) {
      const found = items.findIndex(it => it.filename === targetImg);
      if (found >= 0) startIdx = found;
    }
    idx = startIdx;
    await loadImage(startIdx, targetSel !== null ? parseInt(targetSel, 10) : -1);
  }
}

function renderFileList() {
  const list = document.getElementById("fileList");
  list.innerHTML = "";
  let doneCount = 0;
  items.forEach((it, i) => {
    if (it.status !== "unlabeled") doneCount++;
    const div = document.createElement("div");
    div.className = "file-item" + (i === idx ? " active" : "");
    div.onclick = () => switchTo(i);
    let pillClass = "pill-todo", pillTxt = "todo";
    if (it.status === "positive") { pillClass = "pill-pos"; pillTxt = `${it.box_count} box`; }
    else if (it.status === "negative") { pillClass = "pill-neg"; pillTxt = "neg"; }
    div.innerHTML = `<span class="file-name" title="${it.split}/${it.filename}">${it.split === "val" ? "[V] " : ""}${it.filename}</span><span class="pill ${pillClass}">${pillTxt}</span>`;
    list.appendChild(div);
  });
  document.getElementById("progressText").textContent = `${doneCount} / ${items.length} annotated`;
}

async function switchTo(newIdx) {
  if (newIdx < 0 || newIdx >= items.length) return;
  idx = newIdx;
  await loadImage(idx);
}

async function loadImage(i, initialSel = -1) {
  const it = items[i];
  selectedIdx = initialSel;
  undoStack = [];
  mode = "idle";
  document.getElementById("currentFile").textContent = it.filename;
  const badge = document.getElementById("splitBadge");
  badge.textContent = it.split;
  badge.className = "badge " + (it.split === "val" ? "badge-val" : "badge-train");
  renderFileList();

  const lres = await fetch(`/api/labels?split=${encodeURIComponent(it.split)}&stem=${encodeURIComponent(it.stem)}`);
  const ldata = await lres.json();
  boxes = ldata.boxes || [];
  if (selectedIdx >= boxes.length) selectedIdx = -1;

  img = new Image();
  img.onload = () => {
    fitCanvas();
    draw();
    renderBoxList();
    document.getElementById("imgMeta").textContent = `${img.naturalWidth}×${img.naturalHeight}px | ${it.split}/${it.filename}`;
  };
  img.src = `/api/image?split=${encodeURIComponent(it.split)}&filename=${encodeURIComponent(it.filename)}`;
}

function fitCanvas() {
  const ws = document.getElementById("workspace");
  const maxW = ws.clientWidth - 40;
  const maxH = ws.clientHeight - 70;
  scale = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight, 1.5);
  canvas.width = Math.round(img.naturalWidth * scale);
  canvas.height = Math.round(img.naturalHeight * scale);
}

window.addEventListener("resize", () => { if (img.naturalWidth) { fitCanvas(); draw(); } });

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

  boxes.forEach((b, i) => {
    const r = boxToRect(b);
    const w = r.x2 - r.x1;
    const h = r.y2 - r.y1;
    const isSel = i === selectedIdx;
    ctx.strokeStyle = isSel ? "#facc15" : "#22c55e";
    ctx.lineWidth = isSel ? 2.5 : 2;
    ctx.fillStyle = isSel ? "rgba(250, 204, 21, 0.16)" : "rgba(34, 197, 94, 0.13)";
    ctx.fillRect(r.x1, r.y1, w, h);
    ctx.strokeRect(r.x1, r.y1, w, h);

    // Label tag
    const label = `#${i+1} gas_cylinder`;
    ctx.font = "bold 11px sans-serif";
    const tw = ctx.measureText(label).width + 8;
    const ty = r.y1 > 18 ? r.y1 - 16 : r.y1;
    ctx.fillStyle = isSel ? "#facc15" : "#22c55e";
    ctx.fillRect(r.x1, ty, tw, 16);
    ctx.fillStyle = "#000";
    ctx.fillText(label, r.x1 + 4, ty + 12);

    // Draw 8 resize handles on selected box
    if (isSel) {
      const handles = getHandles(b);
      const hs = HANDLE_SIZE;
      for (const pt of Object.values(handles)) {
        ctx.fillStyle = "#facc15";
        ctx.strokeStyle = "#0f1419";
        ctx.lineWidth = 1.5;
        ctx.fillRect(pt.x - hs / 2, pt.y - hs / 2, hs, hs);
        ctx.strokeRect(pt.x - hs / 2, pt.y - hs / 2, hs, hs);
      }
    }
  });

  if (mode === "drawing") {
    const x = Math.min(startX, curX);
    const y = Math.min(startY, curY);
    const w = Math.abs(curX - startX);
    const h = Math.abs(curY - startY);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);
    ctx.fillStyle = "rgba(56, 189, 248, 0.16)";
    ctx.fillRect(x, y, w, h);
  }
}

function getCanvasPos(e) {
  const r = canvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(canvas.width, e.clientX - r.left)),
    y: Math.max(0, Math.min(canvas.height, e.clientY - r.top)),
  };
}

function updateCursor(pos, shiftKey) {
  if (mode === "moving") { canvas.style.cursor = "grabbing"; return; }
  if (mode === "resizing" && activeHandle) { canvas.style.cursor = HANDLE_CURSORS[activeHandle]; return; }
  if (shiftKey) { canvas.style.cursor = "crosshair"; return; }
  if (selectedIdx >= 0 && selectedIdx < boxes.length) {
    const h = hitTestHandle(pos.x, pos.y, boxes[selectedIdx]);
    if (h) { canvas.style.cursor = HANDLE_CURSORS[h]; return; }
    const r = boxToRect(boxes[selectedIdx]);
    if (pos.x >= r.x1 && pos.x <= r.x2 && pos.y >= r.y1 && pos.y <= r.y2) {
      canvas.style.cursor = "move";
      return;
    }
  }
  canvas.style.cursor = "crosshair";
}

function updateBoxStatus(b, prefix = "Box") {
  const bw = Math.round(b.w * img.naturalWidth);
  const bh = Math.round(b.h * img.naturalHeight);
  document.getElementById("cursorMeta").textContent = `${prefix}: ${bw}×${bh} px`;
  document.getElementById("warnMeta").textContent = (bw < 16 || bh < 16) ? "Warning: < 16px" : "";
}

canvas.addEventListener("mousedown", (e) => {
  const pos = getCanvasPos(e);
  startX = pos.x; startY = pos.y; curX = pos.x; curY = pos.y;

  // If Shift is NOT held and a box is selected, check handles first, then inside-box move
  if (!e.shiftKey && selectedIdx >= 0 && selectedIdx < boxes.length) {
    const h = hitTestHandle(pos.x, pos.y, boxes[selectedIdx]);
    if (h) {
      mode = "resizing";
      activeHandle = h;
      origRect = boxToRect(boxes[selectedIdx]);
      dragSnapshot = cloneBoxes(boxes);
      updateCursor(pos, false);
      return;
    }
    const r = boxToRect(boxes[selectedIdx]);
    if (pos.x >= r.x1 && pos.x <= r.x2 && pos.y >= r.y1 && pos.y <= r.y2) {
      mode = "moving";
      origRect = r;
      dragSnapshot = cloneBoxes(boxes);
      updateCursor(pos, false);
      return;
    }
  }

  mode = "drawing";
  activeHandle = null;
  origRect = null;
  dragSnapshot = null;
});

canvas.addEventListener("mousemove", (e) => {
  const pos = getCanvasPos(e);
  curX = pos.x; curY = pos.y;

  if (mode === "resizing" && selectedIdx >= 0 && origRect) {
    const nr = { ...origRect };
    if (activeHandle.includes("w")) nr.x1 = pos.x;
    if (activeHandle.includes("e")) nr.x2 = pos.x;
    if (activeHandle.includes("n")) nr.y1 = pos.y;
    if (activeHandle.includes("s")) nr.y2 = pos.y;
    // Enforce minimum 4px box size
    if (Math.abs(nr.x2 - nr.x1) >= 4 && Math.abs(nr.y2 - nr.y1) >= 4) {
      boxes[selectedIdx] = rectToBox(nr, boxes[selectedIdx].cls);
      updateBoxStatus(boxes[selectedIdx], "Resizing");
      draw();
      renderBoxList();
    }
    return;
  }

  if (mode === "moving" && selectedIdx >= 0 && origRect) {
    const dx = pos.x - startX;
    const dy = pos.y - startY;
    const w = origRect.x2 - origRect.x1;
    const h = origRect.y2 - origRect.y1;
    let x1 = Math.max(0, Math.min(canvas.width - w, origRect.x1 + dx));
    let y1 = Math.max(0, Math.min(canvas.height - h, origRect.y1 + dy));
    boxes[selectedIdx] = rectToBox({ x1, y1, x2: x1 + w, y2: y1 + h }, boxes[selectedIdx].cls);
    updateBoxStatus(boxes[selectedIdx], "Moving");
    draw();
    return;
  }

  if (mode === "drawing") {
    const bw = Math.round(Math.abs(curX - startX) / scale);
    const bh = Math.round(Math.abs(curY - startY) / scale);
    document.getElementById("cursorMeta").textContent = `New Box: ${bw}×${bh} px`;
    document.getElementById("warnMeta").textContent = (bw < 16 || bh < 16) ? "Warning: < 16px" : "";
    draw();
    return;
  }

  updateCursor(pos, e.shiftKey);
  const pxX = Math.round(pos.x / scale);
  const pxY = Math.round(pos.y / scale);
  document.getElementById("cursorMeta").textContent = `Cursor: (${pxX}, ${pxY})`;
  document.getElementById("warnMeta").textContent = "";
});

window.addEventListener("mouseup", (e) => {
  if (mode === "idle") return;
  const prevMode = mode;
  mode = "idle";
  activeHandle = null;

  if (prevMode === "resizing" || prevMode === "moving") {
    const moved = Math.hypot(curX - startX, curY - startY) >= 2;
    if (moved && dragSnapshot) {
      pushUndo(dragSnapshot);
      renderBoxList();
      draw();
      saveCurrent(false);
    } else if (!moved && prevMode === "moving") {
      // Short click inside selected box: check if user clicked a smaller nested box underneath
      const hit = hitTestBox(startX, startY);
      if (hit !== selectedIdx) {
        selectedIdx = hit;
        draw(); renderBoxList();
      }
    }
    dragSnapshot = null;
    origRect = null;
    updateCursor(getCanvasPos(e), e.shiftKey);
    return;
  }

  if (prevMode === "drawing") {
    const x1 = Math.min(startX, curX), y1 = Math.min(startY, curY);
    const x2 = Math.max(startX, curX), y2 = Math.max(startY, curY);
    const w = x2 - x1, h = y2 - y1;
    if (w < 4 || h < 4) {
      // Click-to-select (or click empty area to deselect)
      selectedIdx = hitTestBox(startX, startY);
      draw(); renderBoxList();
      updateCursor(getCanvasPos(e), e.shiftKey);
      return;
    }
    pushUndo(cloneBoxes(boxes));
    boxes.push(rectToBox({ x1, y1, x2, y2 }, 0));
    selectedIdx = boxes.length - 1;
    draw(); renderBoxList();
    saveCurrent(false);
    updateCursor(getCanvasPos(e), e.shiftKey);
  }
});

function renderBoxList() {
  const el = document.getElementById("boxList");
  document.getElementById("boxCount").textContent = boxes.length;
  el.innerHTML = "";
  if (boxes.length === 0) {
    el.innerHTML = `<div style="font-size:12px; color:#8b949e;">No boxes yet. Drag on image or click <b>Mark Negative</b>.</div>`;
    return;
  }
  boxes.forEach((b, i) => {
    const pw = Math.round(b.w * img.naturalWidth);
    const ph = Math.round(b.h * img.naturalHeight);
    const row = document.createElement("div");
    row.className = "box-row" + (i === selectedIdx ? " selected" : "");
    row.onclick = () => { selectedIdx = i; draw(); renderBoxList(); };
    const tiny = (pw < 16 || ph < 16) ? ' <span style="color:#fbbf24;">(tiny!)</span>' : "";
    row.innerHTML = `<span>#${i+1} gas_cylinder (${pw}×${ph}px)${tiny}</span><span class="del" onclick="event.stopPropagation(); deleteBox(${i})">✕</span>`;
    el.appendChild(row);
  });
}

function deleteBox(i) {
  pushUndo(cloneBoxes(boxes));
  boxes.splice(i, 1);
  selectedIdx = -1;
  draw(); renderBoxList();
  saveCurrent(false);
}
function deleteSelected() {
  if (selectedIdx >= 0) deleteBox(selectedIdx);
}
function undoBox() {
  if (undoStack.length > 0) {
    boxes = undoStack.pop();
    if (selectedIdx >= boxes.length) selectedIdx = boxes.length - 1;
    draw(); renderBoxList();
    saveCurrent(false);
    showToast("Undid last change", "#2563eb");
  }
}

async function markNegative() {
  pushUndo(cloneBoxes(boxes));
  boxes = [];
  selectedIdx = -1;
  draw(); renderBoxList();
  await saveCurrent(true, "Saved as Verified Negative (empty .txt)");
}

async function saveCurrent(notify=true, customMsg=null) {
  const it = items[idx];
  const res = await fetch("/api/labels", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ split: it.split, stem: it.stem, boxes })
  });
  if (res.ok) {
    it.box_count = boxes.length;
    it.status = boxes.length > 0 ? "positive" : "negative";
    renderFileList();
    if (notify) showToast(customMsg || `Saved ${boxes.length} box(es)`);
  } else {
    showToast("Save failed!", "#dc2626");
  }
}

function prevImage() { if (idx > 0) switchTo(idx - 1); }
function nextImage() { if (idx < items.length - 1) switchTo(idx + 1); }

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { selectedIdx = -1; draw(); renderBoxList(); }
  else if (e.key === "ArrowLeft" || e.key === "a" || e.key === "A") prevImage();
  else if (e.key === "ArrowRight" || e.key === "d" || e.key === "D") nextImage();
  else if (e.key === "Delete" || e.key === "Backspace") deleteSelected();
  else if (e.key === "z" || e.key === "Z") undoBox();
  else if (e.key === "n" || e.key === "N") markNegative();
  else if (e.key === "s" || e.key === "S") { e.preventDefault(); saveCurrent(true); }
});

fetchList();
</script>
</body>
</html>
"""


def make_handler(dataset_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # keep terminal clean

        def _send_json(self, payload, status=200):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/list":
                result = []
                for split in ("train", "val"):
                    img_dir = dataset_dir / "images" / split
                    lbl_dir = dataset_dir / "labels" / split
                    if not img_dir.exists():
                        continue
                    for p in sorted(img_dir.iterdir()):
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                            lbl_path = lbl_dir / f"{p.stem}.txt"
                            if not lbl_path.exists():
                                status = "unlabeled"
                                count = 0
                            else:
                                lines = [ln.strip() for ln in lbl_path.read_text().splitlines() if ln.strip()]
                                count = len(lines)
                                status = "positive" if count > 0 else "negative"
                            result.append({
                                "split": split,
                                "filename": p.name,
                                "stem": p.stem,
                                "status": status,
                                "box_count": count,
                            })
                self._send_json(result)
                return

            if parsed.path == "/api/image":
                qs = urllib.parse.parse_qs(parsed.query)
                split = qs.get("split", [""])[0]
                filename = qs.get("filename", [""])[0]
                if split not in ("train", "val") or "/" in filename or ".." in filename:
                    self.send_error(400)
                    return
                img_path = dataset_dir / "images" / split / filename
                if not img_path.exists():
                    self.send_error(404)
                    return
                ctype = mimetypes.guess_type(img_path.name)[0] or "application/octet-stream"
                data = img_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if parsed.path == "/api/labels":
                qs = urllib.parse.parse_qs(parsed.query)
                split = qs.get("split", [""])[0]
                stem = qs.get("stem", [""])[0]
                if split not in ("train", "val") or "/" in stem or ".." in stem:
                    self.send_error(400)
                    return
                lbl_path = dataset_dir / "labels" / split / f"{stem}.txt"
                boxes = []
                if lbl_path.exists():
                    for ln in lbl_path.read_text().splitlines():
                        parts = ln.strip().split()
                        if len(parts) == 5:
                            boxes.append({
                                "cls": int(parts[0]),
                                "xc": float(parts[1]),
                                "yc": float(parts[2]),
                                "w": float(parts[3]),
                                "h": float(parts[4]),
                            })
                self._send_json({"exists": lbl_path.exists(), "boxes": boxes})
                return

            self.send_error(404)

        def do_POST(self):
            if self.path != "/api/labels":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            split = payload.get("split", "")
            stem = payload.get("stem", "")
            boxes = payload.get("boxes", [])
            if split not in ("train", "val") or "/" in stem or ".." in stem:
                self.send_error(400)
                return
            lbl_dir = dataset_dir / "labels" / split
            lbl_dir.mkdir(parents=True, exist_ok=True)
            lbl_path = lbl_dir / f"{stem}.txt"
            lines = []
            for b in boxes:
                cls_id = int(b["cls"])
                xc = max(0.0, min(1.0, float(b["xc"])))
                yc = max(0.0, min(1.0, float(b["yc"])))
                w = max(1e-6, min(1.0, float(b["w"])))
                h = max(1e-6, min(1.0, float(b["h"])))
                # Clamp box strictly inside [0, 1]
                x1 = max(0.0, xc - w / 2.0)
                y1 = max(0.0, yc - h / 2.0)
                x2 = min(1.0, xc + w / 2.0)
                y2 = min(1.0, yc + h / 2.0)
                xc, yc = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                w, h = x2 - x1, y2 - y1
                if w > 0 and h > 0:
                    lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
            content = ("\n".join(lines) + "\n") if lines else ""
            lbl_path.write_text(content, encoding="utf-8")
            self._send_json({"ok": True, "count": len(lines)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Local browser-based YOLO annotator")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"), help="Dataset directory")
    parser.add_argument("--port", type=int, default=8765, help="Port to serve on")
    args = parser.parse_args()

    server = HTTPServer(("127.0.0.1", args.port), make_handler(args.dataset.resolve()))
    print(f"Wasteer YOLO Annotator running at http://127.0.0.1:{args.port}")
    print(f"Dataset root: {args.dataset.resolve()}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
