const $ = (selector) => document.querySelector(selector);
const canvas = $("canvas"),
  hint = $("#hint"),
  card = $("article");
const gl = canvas.getContext("webgl2", { alpha: false, antialias: true });
const fmt = (x) => x.toLocaleString("en-US");
function fail(err) {
  hint.hidden = false;
  hint.textContent = String(err);
  console.error(err);
}
async function fetchData(name, type = "arrayBuffer") {
  const response = await fetch("/data/" + name);
  if (!response.ok) throw Error(name + " " + response.status);
  return response[type]();
}
if (!gl) {
  fail("WebGL 2 required");
  throw Error(hint.textContent);
}
const [meta, raw] = await Promise.all([
  fetchData("map.json", "json"),
  fetchData("leaves.bin"),
]).catch((e) => {
  fail(e);
  throw e;
});
const leaves = new Map();
for (let i = 0; i < raw.byteLength; i += 16) {
  const [id, x, y, side] = new Float32Array(raw, i, 4);
  leaves.set(id, { id, x, y, side });
}

$("#label").textContent =
  fmt(meta.reps) + " clusters · " + fmt(meta.localPoints) + " sampled molecules";
$("input").max = Math.max(...leaves.keys());
hint.innerHTML =
  "<b>Explore the map</b><br>Scroll to zoom, drag to pan.<br>Click an orange point to open one of<br>" +
  fmt(meta.leaves) +
  " local maps in place.";
const program = gl.createProgram();
function shader(kind, source) {
  const s = gl.createShader(kind);
  gl.shaderSource(s, "#version 300 es\n" + source);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
  gl.attachShader(program, s);
}
shader(
  gl.VERTEX_SHADER,
  `
layout(location=0) in vec2 position;
layout(location=1) in float detail;
uniform vec2 center, scale;
uniform float radius;
out float orange;
void main() {
  orange = detail;
  gl_Position=vec4((position-center)*scale,0.,1.);
  gl_PointSize=radius*(detail>0.5 ? 1.8 : 1.);
}`,
);
shader(
  gl.FRAGMENT_SHADER,
  `
precision highp float;
uniform vec4 color;
uniform float radius;
in float orange;
out vec4 outColor;
void main() {
  if(radius>0. && distance(gl_PointCoord, vec2(.5))>.5) discard;
  outColor=orange>.5 ? vec4(.90,.40,.10,.96) : color;
}`,
);
gl.linkProgram(program);
if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
gl.useProgram(program);
const loc = (name) => gl.getUniformLocation(program, name);
const center = loc("center"),
  scale = loc("scale"),
  color = loc("color"),
  radius = loc("radius");
gl.enable(gl.BLEND);
gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
gl.clearColor(0.973, 0.98, 0.977, 1);

const cache = new Map(),
  pending = new Set();
let x = 0.5,
  y = 0.5,
  zoom = 1,
  width,
  height,
  base,
  dpr,
  frame = 0,
  wanted = [],
  visible = [],
  previous = [];
let bytes = 0,
  transferred = 0,
  requests = 0,
  error = null,
  selection = 0,
  animation = 0;
const budget = 16 * 1024 * 1024;
function upload(key, data) {
  const [n, m] = new Uint32Array(data, 0, 2);
  if (8 + 12 * n + 16 * m !== data.byteLength) throw Error("Invalid tile " + key);
  const points = new Float32Array(data, 8, n * 3),
    ids = new Uint32Array(data, 8, n * 3);
  // Keep original keys on CPU. The GPU only needs a flag in the third slot.
  const keys = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const id = (keys[i] = ids[i * 3 + 2]);
    points[i * 3 + 2] = id % 4096 === 4095 && leaves.has(id >>> 12) ? 1 : 0;
  }
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(data, 8), gl.STATIC_DRAW);
  const size = data.byteLength + keys.byteLength;
  cache.set(key, { key, buffer, points, keys, n, m, size, local: key.startsWith("l") });
  bytes += size;
  transferred += data.byteLength;
}
function invalidate() {
  if (!frame) frame = requestAnimationFrame(draw);
}
function load(key) {
  pending.add(key);
  requests++;
  fetchData(key + ".bin")
    .then((data) => upload(key, data))
    .catch((e) => {
      error = e;
      fail(e);
    })
    .finally(() => {
      pending.delete(key);
      invalidate();
    });
}
function query() {
  const pixels = zoom * base,
    halfW = width / 2 / pixels,
    halfH = height / 2 / pixels;
  const z = meta.levels.filter((level) => 2 ** level <= zoom).at(-1) ?? 0;
  const size = 2 ** z,
    global = [],
    details = [];
  const low = (t) => Math.max(0, Math.floor((t - meta.margin) * size));
  const high = (t) => Math.min(size - 1, Math.floor((t + meta.margin) * size));
  for (let j = low(y - halfH); j <= high(y + halfH); j++)
    for (let i = low(x - halfW); i <= high(x + halfW); i++) {
      const key = j * size + i,
        bounds = meta.occupied[z][key];
      if (!bounds) continue;
      const [left, top, right, bottom] = bounds;
      if (
        left <= (x + halfW) * 65535 + 1 &&
        top <= (y + halfH) * 65535 + 1 &&
        right >= (x - halfW) * 65535 - 1 &&
        bottom >= (y - halfH) * 65535 - 1
      )
        global.push("t" + z + "-" + key);
    }
  for (const l of leaves.values()) {
    if (
      l.side * pixels >= 84 &&
      Math.abs(x - l.x) <= halfW + l.side / 2 &&
      Math.abs(y - l.y) <= halfH + l.side / 2
    )
      details.push("l" + l.id);
  }
  wanted = details.concat(global);
  for (const key of wanted) {
    if (cache.has(key)) {
      const entry = cache.get(key);
      cache.delete(key);
      cache.set(key, entry);
    } else if (!error && pending.size < 6 && !pending.has(key)) load(key);
  }
  if (global.every((k) => cache.has(k))) previous = global;
  const show = previous.concat(details);
  visible = show.map((k) => cache.get(k)).filter(Boolean);
  if (bytes > budget) {
    const keep = new Set([...show, ...wanted]);
    for (const [key, tile] of cache) {
      if (bytes <= budget) break;
      if (keep.has(key)) continue;
      cache.delete(key);
      gl.deleteBuffer(tile.buffer);
      bytes -= tile.size;
    }
  }
  return details;
}
// The full tree must never show through a local map. Use the same CSS-pixel
// rectangles for the opaque WebGL pass, the labels and pointer hit testing.
let insets = [];
function drawInsets() {
  const pixels = base * zoom;
  const layer = $("#insets");
  insets = [];
  gl.enable(gl.SCISSOR_TEST);
  gl.clearColor(0.942, 0.982, 0.965, 1);
  for (const tile of visible) {
    if (!tile.local) continue;
    const leaf = leaves.get(+tile.key.slice(1));
    const side = leaf.side * pixels + 6;
    const left = (leaf.x - x) * pixels + (width - side) / 2;
    const top = (leaf.y - y) * pixels + (height - side) / 2;
    const right = left + side,
      bottom = top + side;
    const x0 = Math.floor(left * dpr),
      y0 = Math.floor(top * dpr);
    gl.scissor(
      x0,
      canvas.height - Math.ceil(bottom * dpr),
      Math.ceil(right * dpr) - x0,
      Math.ceil(bottom * dpr) - y0,
    );
    gl.clear(gl.COLOR_BUFFER_BIT);
    let box = layer.children[insets.length];
    if (!box) {
      box = document.createElement("div");
      box.append(document.createElement("button"));
      layer.append(box);
    }
    box.style.cssText = `left:${left}px;top:${top}px;width:${side}px;height:${side}px`;
    const label = box.firstChild;
    const total = meta.sizes?.[leaf.id];
    const count = fmt(tile.n) + (total ? " of " + fmt(total) : " sampled");
    if (box.dataset.key !== tile.key) {
      box.dataset.key = tile.key;
      label.textContent = "Cluster " + leaf.id + "\n" + count;
      label.onclick = () => focus(leaf.id);
    }
    // Clamp labels on deep zoom.
    const available = Math.min(right, width) - Math.max(left, 0);
    label.hidden = available < 108 || bottom < 48;
    label.style.left = Math.max(0, -left) + "px";
    let shown = tile.n;
    if (left < 0 || top < 0 || right > width || bottom > height) {
      shown = 0;
      for (let i = 0; i < tile.n; i++) {
        if (
          Math.abs(tile.points[3 * i] - x) * pixels <= width / 2 &&
          Math.abs(tile.points[3 * i + 1] - y) * pixels <= height / 2
        )
          shown++;
      }
    }
    insets.push({ left, top, right, bottom, tile, label, shown, id: leaf.id });
  }
  for (const r of insets) {
    // If another local tree sits immediately above, pin the tab inside its own border.
    const blocked =
      r.top < 43 ||
      insets.some(
        (other) =>
          other !== r &&
          other.bottom > r.top - 43 &&
          other.top < r.top &&
          other.right > r.left &&
          other.left < r.right,
      );
    r.label.style.top = (blocked ? Math.max(0, -r.top) : -43) + "px";
  }
  while (layer.children.length > insets.length) layer.lastChild.remove();
  gl.disable(gl.SCISSOR_TEST);
  gl.clearColor(0.973, 0.98, 0.977, 1);
}
function insetAt(px, py) {
  return insets.find((r) => px >= r.left && px <= r.right && py >= r.top && py <= r.bottom);
}
let initial;
function draw() {
  frame = 0;
  query();
  if (!initial && cache.has("t0-0"))
    requestAnimationFrame(() => {
      initial = performance.now();
    });
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.uniform2f(center, x, y);
  gl.uniform2f(scale, (2 * base * zoom) / width, (-2 * base * zoom) / height);
  gl.enableVertexAttribArray(0);
  // Render both passes for representatives first, then local maps.
  for (const local of [false, true]) {
    if (local) drawInsets();
    gl.disableVertexAttribArray(1);
    gl.vertexAttrib1f(1, 0);
    gl.uniform1f(radius, 0);
    gl.uniform4f(
      color,
      ...(local ? [0.07, 0.33, 0.35, 0.56] : [0.2, 0.31, 0.43, zoom > 8 ? 0.19 : 0.52]),
    );
    for (const t of visible)
      if (t.local === local) {
        gl.bindBuffer(gl.ARRAY_BUFFER, t.buffer);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, t.n * 12);
        gl.drawArrays(gl.LINES, 0, t.m * 2);
      }
    gl.enableVertexAttribArray(1);
    gl.uniform1f(radius, dpr * (local ? 4 : Math.min(6, 1.9 + Math.log2(zoom) * 0.65)));
    gl.uniform4f(
      color,
      ...(local ? [0.0, 0.49, 0.44, 0.89] : [0.16, 0.3, 0.46, zoom > 8 ? 0.47 : 0.78]),
    );
    for (const t of visible)
      if (t.local === local) {
        gl.bindBuffer(gl.ARRAY_BUFFER, t.buffer);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 12, 0);
        gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 12, 8);
        gl.drawArrays(gl.POINTS, 0, t.n);
      }
  }
  const maps = insets.filter((r) => r.shown > 0);
  const count = maps.reduce((sum, r) => sum + r.shown, 0);
  const label = count
    ? fmt(count) +
      " sampled in view · " +
      (maps.length === 1 ? "Cluster " + maps[0].id : maps.length + " clusters")
    : fmt(meta.leaves) + " expandable clusters";
  $("#stats").textContent = label + (pending.size ? " · loading" : "");
}
function resize() {
  width = canvas.clientWidth;
  height = canvas.clientHeight;
  base = Math.min(width, height) * 0.94;
  dpr = Math.min(devicePixelRatio, 2);
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  gl.viewport(0, 0, canvas.width, canvas.height);
  invalidate();
}
function move(cx, cy, k) {
  x = cx;
  y = cy;
  zoom = Math.max(1, Math.min(k, 16384));
  invalidate();
}
function stop() {
  cancelAnimationFrame(animation);
  animation = 0;
  hint.hidden = true;
  card.hidden = true;
  selection++;
}
function focus(id) {
  stop();
  const l = leaves.get(id);
  if (!l) {
    hint.hidden = false;
    hint.textContent = "Local map unavailable";
    return;
  }
  $("input").value = id;
  const start = performance.now(),
    z0 = zoom,
    z1 = 1 / l.side,
    dx = x - l.x,
    dy = y - l.y;
  function tick(t) {
    const u = Math.max(0, Math.min((t - start) / 820, 1)),
      a = u * u * (3 - 2 * u);
    const z = z0 * (z1 / z0) ** a;
    move(l.x + (dx * (1 - a) * z0) / z, l.y + (dy * (1 - a) * z0) / z, z);
    animation = u < 1 ? requestAnimationFrame(tick) : 0;
  }
  animation = requestAnimationFrame(tick);
}
function magnify(factor, px = width / 2, py = height / 2) {
  stop();
  const k = Math.min(16384, Math.max(1, zoom * factor)),
    delta = (1 / zoom - 1 / k) / base;
  move(x + (px - width / 2) * delta, y + (py - height / 2) * delta, k);
}
async function pick(px, py) {
  let match,
    best = 11;
  const inside = insetAt(px, py);
  for (const tile of visible) {
    if (inside ? tile !== inside.tile : tile.local) continue;
    const { n, points, keys } = tile;
    for (let i = 0; i < n; i++) {
      const dist = Math.hypot(
        (points[i * 3] - x) * base * zoom + width / 2 - px,
        (points[i * 3 + 1] - y) * base * zoom + height / 2 - py,
      );
      if (dist > 11) continue;
      if (
        !inside &&
        insetAt(
          (points[i * 3] - x) * base * zoom + width / 2,
          (points[i * 3 + 1] - y) * base * zoom + height / 2,
        )
      )
        continue;
      // In the overview a few pixels can cover dozens of representatives.
      const hasDetail = points[i * 3 + 2] && zoom * base * leaves.get(keys[i] >>> 12).side < 84;
      const score = dist - (hasDetail && dist < 5 ? 5 : 0);
      if (score < best) {
        best = score;
        match = keys[i];
      }
    }
  }
  if (match === undefined) return;
  const cid = match >>> 12,
    row = match % 4096,
    rep = row === 4095;
  if (rep && leaves.has(cid) && zoom * base * leaves.get(cid).side < 280) return focus(cid);
  const ticket = ++selection;
  const shard = rep ? "r" + (cid >> 8) : "l" + cid;
  const rows = await fetchData(shard + ".json.gz", "json");
  if (ticket !== selection) return;
  const [id, smiles] = rows[rep ? cid % 256 : row];
  const code = document.createElement("code");
  code.textContent = smiles;
  card.replaceChildren(
    (rep ? "Representative" : "Member") + " · Cluster " + cid,
    document.createElement("br"),
    "ID " + id,
    code,
  );
  card.hidden = false;
}
const pointers = new Map();
let tap;
function gesture() {
  const [a, b = a] = pointers.values();
  return {
    x: (a.offsetX + b.offsetX) / 2,
    y: (a.offsetY + b.offsetY) / 2,
    span: Math.max(1, Math.hypot(a.offsetX - b.offsetX, a.offsetY - b.offsetY)),
  };
}
canvas.onpointerdown = (e) => {
  stop();
  tap = pointers.size ? null : e;
  pointers.set(e.pointerId, e);
  canvas.setPointerCapture(e.pointerId);
};
canvas.onpointermove = (e) => {
  if (!pointers.has(e.pointerId)) return;
  const before = gesture();
  pointers.set(e.pointerId, e);
  const after = gesture();
  if (tap && Math.hypot(tap.offsetX - e.offsetX, tap.offsetY - e.offsetY) >= 3) tap = null;
  const k = Math.min(16384, Math.max(1, (zoom * after.span) / before.span));
  move(
    x + (before.x - width / 2) / (base * zoom) - (after.x - width / 2) / (base * k),
    y + (before.y - height / 2) / (base * zoom) - (after.y - height / 2) / (base * k),
    k,
  );
};
canvas.onpointerup = (e) => {
  if (tap?.pointerId === e.pointerId) pick(e.offsetX, e.offsetY).catch(fail);
  tap = null;
  pointers.delete(e.pointerId);
};
canvas.onlostpointercapture = (e) => pointers.delete(e.pointerId);
canvas.onwheel = (e) => {
  e.preventDefault();
  magnify(2 ** ((-e.deltaY * (e.deltaMode ? 16 : 1)) / 420), e.offsetX, e.offsetY);
};
$("#home").onclick = () => {
  stop();
  move(0.5, 0.5, 1);
};
$("#in").onclick = () => magnify(2);
$("#out").onclick = () => magnify(0.5);
$("form").onsubmit = (e) => {
  e.preventDefault();
  focus(Number($("input").value));
};
window.onresize = resize;
resize();
const pair = /^#compare\/(\d+)\/(\d+)$/.exec(location.hash);
if (pair) {
  const a = leaves.get(+pair[1]),
    b = leaves.get(+pair[2]);
  if (a && b) {
    stop();
    const pad = (a.side + b.side) / 2;
    const pixels = Math.min(
      width / (Math.abs(a.x - b.x) + pad),
      height / (Math.abs(a.y - b.y) + pad),
    );
    move((a.x + b.x) / 2, (a.y + b.y) / 2, ((width < height ? 0.91 : 0.85) * pixels) / base);
  }
}
window.pilot = {
  move,
  stop,
  leaves,
  focus,
  get initial() {
    return initial;
  },
  get complete() {
    return wanted.every((k) => cache.has(k));
  },
  get ready() {
    return !animation && !frame && !pending.size && this.complete;
  },
  get stats() {
    return {
      zoom,
      bytes,
      transferred,
      requests,
      tiles: visible.length,
      vertices: visible.reduce((s, t) => s + t.n, 0),
      error: String(error),
      gpu: gl.getParameter(
        gl.getExtension("WEBGL_debug_renderer_info")?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER,
      ),
    };
  },
};
