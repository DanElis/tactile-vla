"""Standalone 3D viewer for a uipc surface recording (pystack_run.py, N0VTLA_REC=<k>).

    python scripts/uipc_viewer.py runs/trace/s0_uipc.npz [out.html] [--stride 2]

Writes one self-contained HTML file (data embedded, three.js from unpkg CDN -> the browser needs
internet; the server does not). Open it locally: rotate/zoom with the mouse, timeline slider (space =
play, arrows = step), per-object visibility/opacity/wireframe, a section plane along x/y/z to look
inside the holder, and a plot of gripper z / tube z over time.
pystack_run.py calls build() itself after every recorded move.
"""
import base64
import json
import sys

import numpy as np

PALETTE = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#76b7b2", "#edc948", "#ff9da7",
           "#9c755f", "#bab0ac"]


def build(npz_path, html_path, stride=1):
    d = np.load(npz_path, allow_pickle=False)
    q = d["q"][::stride]
    F, N, _ = q.shape
    meta = json.loads(str(d["meta"]))[::stride]
    names = [str(x) for x in d["names"]]
    labels = d["labels"].astype(np.uint8)
    data = {
        "F": int(F), "N": int(N),
        "lo": [float(x) for x in d["lo"]], "scale": [float(x) for x in d["scale"]],
        "q": base64.b64encode(np.ascontiguousarray(q, dtype="<i2").tobytes()).decode(),
        "tris": base64.b64encode(np.ascontiguousarray(d["tris"], dtype="<u4").tobytes()).decode(),
        "labels": base64.b64encode(labels.tobytes()).decode(),
        "names": names, "colors": [PALETTE[i % len(PALETTE)] for i in range(len(names))],
        "meta": meta, "seed": str(d["seed"]) if "seed" in d else "?", "src": str(npz_path),
    }
    html = TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    return html_path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><title>uipc recording</title>
<style>
 html,body{margin:0;height:100%;overflow:hidden;background:#1d1f23;color:#ddd;font:13px/1.35 system-ui,sans-serif}
 #panel{position:absolute;left:8px;top:8px;width:290px;background:rgba(20,22,26,.88);padding:10px;border-radius:6px;max-height:calc(100% - 36px);overflow:auto}
 #panel h3{margin:8px 0 4px;font-size:12px;text-transform:uppercase;color:#999;letter-spacing:.04em}
 .obj{display:flex;align-items:center;gap:6px;margin:2px 0}
 .sw{width:12px;height:12px;border-radius:2px;flex:none}
 .obj .nm{flex:1;cursor:pointer;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
 .obj input[type=range]{width:60px}
 #bottom{position:absolute;left:310px;right:8px;bottom:8px;background:rgba(20,22,26,.88);padding:8px;border-radius:6px}
 #time{width:100%}
 #plot{width:100%;height:90px;display:block;margin-top:4px}
 button,select{background:#30343b;color:#ddd;border:1px solid #444;border-radius:3px;padding:2px 8px}
 #info{font:12px ui-monospace,monospace;white-space:pre;color:#cfc}
</style>
<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.161.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.161.0/examples/jsm/"}}</script>
</head><body>
<div id="panel">
 <div id="title"></div>
 <h3>Объекты (клик по имени — центрировать)</h3><div id="objs"></div>
 <label><input type="checkbox" id="wire"> каркас</label>
 <h3>Разрез</h3>
 <select id="axis"><option value="">нет</option><option value="x">x</option><option value="y" selected>y</option><option value="z">z</option></select>
 <label><input type="checkbox" id="flip"> другая сторона</label><br>
 <input type="range" id="off" min="-60" max="60" step="0.1" value="0" style="width:200px"> <span id="offv"></span>
 <h3>Кадр</h3><div id="info"></div>
</div>
<div id="bottom">
 <button id="play">▶</button>
 <select id="speed"><option>0.25</option><option>0.5</option><option selected>1</option><option>2</option><option>4</option></select>
 <span id="fr"></span>
 <input type="range" id="time" min="0" value="0">
 <canvas id="plot"></canvas>
</div>
<script id="data" type="application/json">__DATA__</script>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const D = JSON.parse(document.getElementById('data').textContent);
const dec = (s, T) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new T(u.buffer); };
const Q = dec(D.q, Int16Array), TR = dec(D.tris, Uint32Array), LB = dec(D.labels, Uint8Array);
const {F, N, lo, scale} = D;
document.getElementById('title').textContent = `seed ${D.seed}: ${F} кадров, ${N} вершин`;

const renderer = new THREE.WebGLRenderer({antialias: true});
renderer.setPixelRatio(devicePixelRatio); renderer.localClippingEnabled = true;
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x1d1f23);
const camera = new THREE.PerspectiveCamera(40, 1, 0.0005, 20); camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0x404040, 1.6));
const dl = new THREE.DirectionalLight(0xffffff, 1.6); camera.add(dl); dl.position.set(0.3, 0.5, 1); scene.add(camera);
const axes = new THREE.AxesHelper(0.05); scene.add(axes);
const plane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 0);

// split the global surface into one mesh per object
const objs = D.names.map((name, i) => ({name, color: D.colors[i], g2l: new Map(), idx: [], tri: []}));
for (let v = 0; v < N; v++) { const o = objs[LB[v]]; o.g2l.set(v, o.idx.length); o.idx.push(v); }
for (let t = 0; t < TR.length; t += 3) { const o = objs[LB[TR[t]]]; o.tri.push(o.g2l.get(TR[t]), o.g2l.get(TR[t + 1]), o.g2l.get(TR[t + 2])); }
for (const o of objs) {
  const geo = new THREE.BufferGeometry();
  o.pos = new Float32Array(o.idx.length * 3);
  geo.setAttribute('position', new THREE.BufferAttribute(o.pos, 3));
  if (o.tri.length && !o.tri.includes(undefined)) geo.setIndex(o.tri);
  o.mat = new THREE.MeshStandardMaterial({color: o.color, side: THREE.DoubleSide, flatShading: true,
    clippingPlanes: [plane], transparent: true, opacity: 1, metalness: 0, roughness: 0.8});
  o.mesh = o.tri.length ? new THREE.Mesh(geo, o.mat) : new THREE.Points(geo, new THREE.PointsMaterial({color: o.color, size: 0.001}));
  o.geo = geo; scene.add(o.mesh);
}
function setFrame(f) {
  const base = f * N * 3;
  for (const o of objs) {
    const p = o.pos, idx = o.idx;
    for (let j = 0; j < idx.length; j++) {
      const s = base + idx[j] * 3;
      p[3 * j] = lo[0] + (Q[s] + 32500) * scale[0];
      p[3 * j + 1] = lo[1] + (Q[s + 1] + 32500) * scale[1];
      p[3 * j + 2] = lo[2] + (Q[s + 2] + 32500) * scale[2];
    }
    o.geo.attributes.position.needsUpdate = true;
    if (o.tri.length) o.geo.computeVertexNormals();
    o.geo.computeBoundingSphere();
  }
  const m = D.meta[f] || {}, r = a => a ? a.map(x => (+x).toFixed(4)).join(', ') : '-';
  document.getElementById('info').textContent =
    `step ${m.step}  move#${m.move}\ngripper ${r(m.gripper && m.gripper.slice(0, 3))}\nobj     ${r(m.obj && m.obj.slice(0, 3))}\n` +
    `fingers ${r(m.fingers)}\nmin_depth ${m.min_depth ? m.min_depth.join(', ') : '-'}`;
  document.getElementById('fr').textContent = `кадр ${f + 1}/${F}, step ${m.step}`;
  drawPlot(f);
}
function center(o) {
  o.geo.computeBoundingSphere(); const bs = o.geo.boundingSphere;
  controls.target.copy(bs.center); planeOrigin.copy(bs.center); updatePlane();
  camera.position.copy(bs.center).add(new THREE.Vector3(0, -bs.radius * 4, bs.radius * 1.5)); controls.update();
}
// UI: objects
const box = document.getElementById('objs');
for (const o of objs) {
  const row = document.createElement('div'); row.className = 'obj';
  row.innerHTML = `<input type="checkbox" checked><span class="sw" style="background:${o.color}"></span><span class="nm" title="${o.name}">${o.name} <small>(${o.idx.length})</small></span><input type="range" min="0.05" max="1" step="0.05" value="1">`;
  const [cb, , nm, op] = row.children;
  cb.onchange = () => o.mesh.visible = cb.checked;
  op.oninput = () => { o.mat.opacity = +op.value; o.mat.depthWrite = +op.value > 0.95; };
  nm.onclick = () => center(o);
  box.appendChild(row);
}
document.getElementById('wire').onchange = e => objs.forEach(o => o.mat.wireframe = e.target.checked);
// section plane
const planeOrigin = new THREE.Vector3();
function updatePlane() {
  const ax = document.getElementById('axis').value, off = +document.getElementById('off').value / 1000;
  const flip = document.getElementById('flip').checked ? -1 : 1;
  document.getElementById('offv').textContent = ax ? `${ax} = ${((planeOrigin[ax] || 0) + off).toFixed(4)} м` : '';
  for (const o of objs) o.mat.clippingPlanes = ax ? [plane] : [];
  if (!ax) return;
  // three.js clips where the signed distance < 0: by default the half on the -axis side (the camera
  // starts at -y) is removed, so you look into the holder
  const a = new THREE.Vector3(ax === 'x' ? 1 : 0, ax === 'y' ? 1 : 0, ax === 'z' ? 1 : 0);
  plane.setFromNormalAndCoplanarPoint(a.clone().multiplyScalar(flip), planeOrigin.clone().add(a.multiplyScalar(off)));
}
['axis', 'off', 'flip'].forEach(id => document.getElementById(id).oninput = updatePlane);
// plot gripper z / obj z
const pc = document.getElementById('plot'), px = pc.getContext('2d');
function drawPlot(f) {
  const W = pc.width = pc.clientWidth * devicePixelRatio, H = pc.height = pc.clientHeight * devicePixelRatio;
  const series = [['gripper z', m => m.gripper && m.gripper[2], '#f28e2b'], ['obj z', m => m.obj && m.obj[2], '#59a14f'],
                  ['finger', m => m.fingers && m.fingers[0], '#4e79a7']];
  px.clearRect(0, 0, W, H); px.font = `${11 * devicePixelRatio}px sans-serif`;
  series.forEach(([name, get, col], si) => {
    const v = D.meta.map(get).filter(x => x !== undefined); if (!v.length) return;
    let a = Math.min(...v), b = Math.max(...v); if (b - a < 1e-6) { a -= 1e-3; b += 1e-3; }
    px.strokeStyle = col; px.beginPath();
    D.meta.forEach((m, i) => { const y = get(m); if (y === undefined) return; const X = i / Math.max(F - 1, 1) * W, Y = H - 4 - (y - a) / (b - a) * (H - 8); i ? px.lineTo(X, Y) : px.moveTo(X, Y); });
    px.stroke(); px.fillStyle = col; px.fillText(`${name} [${a.toFixed(4)}..${b.toFixed(4)}]`, 6 + si * 210 * devicePixelRatio, 12 * devicePixelRatio);
  });
  px.strokeStyle = '#fff'; const X = f / Math.max(F - 1, 1) * W; px.beginPath(); px.moveTo(X, 0); px.lineTo(X, H); px.stroke();
}
pc.onclick = e => { const f = Math.round(e.offsetX / pc.clientWidth * (F - 1)); slider.value = f; setFrame(f); };
// timeline
const slider = document.getElementById('time'); slider.max = F - 1;
slider.oninput = () => setFrame(+slider.value);
let playing = false, acc = 0, last = performance.now();
const playBtn = document.getElementById('play');
const toggle = () => { playing = !playing; playBtn.textContent = playing ? '❚❚' : '▶'; };
playBtn.onclick = toggle;
addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' && e.target.type !== 'range') return;
  if (e.code === 'Space') { toggle(); e.preventDefault(); }
  if (e.code === 'ArrowRight' || e.code === 'ArrowLeft') { slider.value = Math.min(F - 1, Math.max(0, +slider.value + (e.code === 'ArrowRight' ? 1 : -1))); setFrame(+slider.value); e.preventDefault(); }
});
function resize() { renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); }
addEventListener('resize', resize); resize();
setFrame(0);
center(objs.find(o => /prism$/.test(o.name)) || objs[0]);
(function loop(t) {
  requestAnimationFrame(loop);
  if (playing) { acc += (t - last) / 1000 * 15 * +document.getElementById('speed').value;
    if (acc >= 1) { const f = (+slider.value + Math.floor(acc)) % F; acc %= 1; slider.value = f; setFrame(f); } }
  last = t; controls.update(); renderer.render(scene, camera);
})(performance.now());
</script></body></html>
"""

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    stride = 1
    if "--stride" in sys.argv:
        stride = int(sys.argv[sys.argv.index("--stride") + 1])
        args = [a for a in args if a != str(stride)]
    src = args[0]
    dst = args[1] if len(args) > 1 else src.rsplit(".", 1)[0] + ".html"
    print(build(src, dst, stride))
