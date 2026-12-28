// This module runs inside the original TMAP2 runtime. Keep its plot, native
// interactions, Explore, search, selection, export and molecular cards alive.
const ui = (id) => document.getElementById(id);
const fmt = (v) => v.toLocaleString('en-US');
const camera = scatterplot.get('camera');
const spacing = new Float32Array(await fetch('./spacing.bin').then((r) => r.arrayBuffer()));
const world = { x, y, n, metadata, columns, edges: atlasEdges };
const title = metadata.library || 'Enamine REAL';
document.title = 'Chelombus · ' + title;
await Promise.all(
  ['Cluster', 'Cluster Size', 'ID'].filter((k) => world.metadata.columns[k]).map(fetchColumn),
);
const ids = world.columns.Cluster.values;
const sizes = world.columns['Cluster Size'].values;
const byId = new Map(ids.map((id, i) => [Number(id), i]));
// Sparse tutorial maps need larger click targets and room for the toolbar.
const fit = () => Math.max(1, innerHeight / innerWidth) * (n <= 128 ? 1.45 : 1.18);
const pointSize = ui('tb-point-size');
let manualSize = false;
pointSize.addEventListener('input', (event) => {
  if (event.isTrusted) manualSize = true;
});
const scale = () => innerHeight / (2 * camera.distance[0]);
const center = (i) => [world.x[i], world.y[i]];
const target = () => Array.from(camera.target).slice(0, 2);
const jump = ui('jump').querySelector('input');
let current = null,
  switching = false,
  ticket = 0,
  previous,
  noticeTimer;
const ready = () => {
  if (!manualSize) {
    pointSize.max = n <= 128 ? 18 : 8;
    pointSize.value = n <= 128 ? 14 : metadata.pointSize || 4;
    pointSize.dispatchEvent(new Event('input'));
  }
  document.body.classList.remove('over-tile');
  document.body.dataset.level = current == null ? 'world' : ids[current];
  document.body.dataset.rows = String(n);
  countLabel();
  ui('world').textContent = (current == null ? '' : '‹ ') + title;
  ui('help').textContent =
    current == null
      ? 'Zoom in or double-click a cluster'
      : 'Zoom out to return to the representative map';
  jump.value = '';
  updateToolbarCount();
};
function countLabel() {
  const shown = filteredIndices ? fmt(filteredIndices.length) + ' / ' : '';
  ui('level').textContent =
    current == null
      ? filteredIndices
        ? shown + fmt(n) + ' representatives'
        : fmt(world.metadata.totalRows) + ' indexed rows'
      : '›  Cluster ' + ids[current] + '  ·  ' + shown + fmt(n) + ' molecules';
}
new MutationObserver(countLabel).observe(tbCount, { childList: true });
function notice(msg, duration = 0) {
  clearTimeout(noticeTimer);
  ui('notice').textContent = msg;
  ui('notice').hidden = !msg;
  if (duration) noticeTimer = setTimeout(() => notice(''), duration);
}
function unpackMap(bytes, expected) {
  const len = new DataView(bytes).getUint32(0, true);
  const decoder = new TextDecoder();
  const info = JSON.parse(decoder.decode(new Uint8Array(bytes, 4, len)));
  const count = info.n;
  if (info.cid !== Number(ids[expected]) || count !== Number(sizes[expected]))
    throw Error('Inconsistent map size');
  let offset = len + 4;
  const xy = new Float32Array(bytes, offset, count * 2);
  offset += count * 8;
  const x = new Float32Array(count),
    y = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    x[i] = xy[2 * i];
    y[i] = xy[2 * i + 1];
  }
  const pairs = new Uint32Array(bytes, offset, info.edges * 2);
  const edges = new Uint32Array(pairs.length);
  offset += pairs.byteLength;
  for (let i = 0; i < info.edges; i++) {
    edges[i] = pairs[i * 2];
    edges[info.edges + i] = pairs[i * 2 + 1];
  }
  const cols = {},
    defs = {};
  const native = info.format === 'f32';
  info.names.forEach((name, j) => {
    const category = name === 'Number of Rings';
    let values;
    if (native) {
      values = new Float32Array(bytes, offset, count);
      offset += count * 4;
    } else {
      const bins = new Uint8Array(bytes, offset, count);
      offset += count;
      const a = info.low[j],
        b = info.high[j];
      values = new Float32Array(count);
      for (let i = 0; i < count; i++) {
        const v = a + ((b - a) * (bins[i] + 0.5)) / 256;
        values[i] = j < 5 ? Math.round(v) : v;
      }
    }
    const colormap = category ? 'tab10' : 'rainbow';
    defs[name] = { role: 'layout', dtype: 'float32', colormap };
    cols[name] = {
      values,
      role: 'layout',
      dtype: category ? 'categorical' : 'continuous',
      colormap,
    };
  });
  const text = decoder.decode(new Uint8Array(bytes, offset));
  const [labels, rowIds] = native ? JSON.parse(text) : [text.split('\n')];
  if (native) {
    if (rowIds.length !== count) throw Error('Incomplete molecule IDs');
    defs.ID = { dtype: 'string', role: 'label' };
    cols.ID = { ...defs.ID, values: rowIds };
  }
  if (labels.length !== count) throw Error('Incomplete label data');
  defs.SMILES = { dtype: 'string', role: 'smiles' };
  cols.SMILES = { ...defs.SMILES, values: labels };
  const names = native
    ? info.names
    : [
        info.names[5],
        info.names[0],
        info.names[4],
        info.names[6],
        info.names[2],
        info.names[3],
        info.names[1],
        info.names[7],
      ];
  const metadata = {
    columns: defs,
    nPoints: count,
    nEdges: info.edges,
    smilesColumn: 'SMILES',
    labelOptions: native ? ['SMILES', 'ID'] : ['SMILES'],
    layoutOptions: names,
    search: native ? ['SMILES', 'ID'] : ['SMILES'],
    filters: names,
    card: { fields: native ? ['ID', ...names] : names },
  };
  return { x, y, edges, n: count, metadata, columns: cols };
}

// One fetch per unique source ID. Concurrent automatic previews are limited
// separately from intentional navigation. Keep only a few full decoded maps.
const decoded = new Map(),
  pending = new Map(),
  unavailable = new Map();
function fromArchive(i) {
  const worker = new Worker('./legacy.js');
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => (data.error ? reject(Error(data.error)) : resolve(data));
    worker.onerror = () => reject(Error('Cannot read the original map'));
    worker.postMessage({ cid: Number(ids[i]), n: Number(sizes[i]), ...world.metadata.archive });
  }).finally(() => worker.terminate());
}
// Let the browser inflate while the rest of the tile is in flight. Some
// hosts already decode gzip, so check the first bytes even on .bin URLs.
async function readTile(response, i) {
  if (!response.body || !window.DecompressionStream || sizes[i] < 250000)
    return response.arrayBuffer();
  const total = Number(response.headers.get('Content-Length'));
  const reader = response.body.getReader();
  const first = await reader.read();
  if (first.done) throw Error('Empty cluster file');
  const progress = ui('notice').querySelector('progress');
  let received = 0;
  const stream = new ReadableStream({
    async pull(controller) {
      const chunk = received ? await reader.read() : first;
      if (chunk.done) return controller.close();
      received += chunk.value.length;
      if (progress?.dataset.id === String(ids[i]) && total) progress.value = received / total;
      controller.enqueue(chunk.value);
    },
    cancel: (reason) => reader.cancel(reason),
  });
  const gzip = first.value[0] === 31 && first.value[1] === 139;
  return new Response(
    gzip ? stream.pipeThrough(new DecompressionStream('gzip')) : stream,
  ).arrayBuffer();
}
function load(i) {
  const id = ids[i];
  if (decoded.has(id)) {
    const data = decoded.get(id);
    decoded.delete(id);
    decoded.set(id, data);
    return Promise.resolve(data);
  }
  if (pending.has(id)) return pending.get(id);
  const promise = fetch('./cluster/' + id + (world.metadata.tileSuffix || ''))
    .then(async (response) => {
      const fallback = response.status === 404 && world.metadata.archive;
      if (!response.ok && !fallback)
        throw Error(
          response.status === 404
            ? 'Cluster ' + id + ' · Map unavailable at the published URL'
            : 'Cluster ' + id + ' · Could not load a verified map',
        );
      let bytes = fallback ? await fromArchive(i) : await readTile(response, i);
      if (new DataView(bytes).getUint16(0) === 0x1f8b) {
        bytes = fflate.gunzipSync(new Uint8Array(bytes)).slice().buffer;
      }
      const map = unpackMap(bytes, i);
      decoded.set(id, map);
      unavailable.delete(id);
      let rows = 0,
        hits = 0;
      for (const [key, value] of [...decoded].reverse()) {
        rows += value.n;
        hits++;
        if (key !== id && (rows > 650000 || hits > 6)) decoded.delete(key);
      }
      return map;
    })
    .catch((error) => {
      unavailable.set(id, error.message);
      throw error;
    })
    .finally(() => pending.delete(id));
  pending.set(id, promise);
  return promise;
}

function snapshot() {
  return {
    target: target(),
    distance: camera.distance[0],
    color: colorSelect.value,
    filterState,
    sections: [...fsSections.children],
    cards: pinnedCards.slice(),
    card: currentCardIndex,
    search: [searchColumn.value, searchInput.value, partialMatchCheckbox.checked],
  };
}
async function swap(map, index, location, distance, state) {
  switching = true;
  try {
    hideTooltip();
    hideExportPanel();
    clearSearch();
    pinnedCards.length = 0;
    renderCardStack();
    hoveredPointIndex = -1;
    await scatterplot.unfilter();
    x = map.x;
    y = map.y;
    n = N = map.n;
    zeroArray = new Float32Array(n);
    columns = map.columns;
    metadata = map.metadata;
    columnMeta = metadata.columns;
    columnNames = Object.keys(columns);
    layoutOptions = metadata.layoutOptions;
    labelOptions = metadata.labelOptions;
    filterColumnNames = metadata.filters;
    nEdges = metadata.nEdges;
    atlasEdges = map.edges;
    edgesLoaded = false;
    filterState = state?.filterState || {};
    filteredIndices = null;
    fsSections.replaceChildren(...(state?.sections || []));
    const color = state?.color || colorSelect.value;
    colorSelect.replaceChildren(
      ...layoutOptions.map((name) => new Option(name + ' (' + columns[name].dtype + ')', name)),
    );
    colorSelect.value = layoutOptions.includes(color) ? color : layoutOptions[0];
    await loadEdges();
    await applyColor(colorSelect.value);
    await scatterplot.zoomToLocation(location, distance);
    if (edgesVisible) renderEdges();
    current = index;
    if (!state) await buildFilterSidebar();
    else await applyAllFilters();
    await buildSearchColumnOptions();
    await buildExportColumns();
    if (state) {
      [searchColumn.value, searchInput.value, partialMatchCheckbox.checked] = state.search;
      if (searchInput.value) await performSearch();
      pinnedCards.push(...state.cards);
      currentCardIndex = state.card;
      renderCardStack();
    }
    ui('tiles').replaceChildren();
    miniatures.clear();
    visibleTiles = [];
    ready();
  } finally {
    switching = false;
  }
}

function routeTo(index) {
  const hash = index == null ? '' : '#cluster/' + ids[index];
  if (location.hash !== hash) history.pushState(null, '', location.pathname + hash);
}
function glide(location, distance) {
  return scatterplot.zoomToLocation(location, distance, {
    transition: true,
    transitionDuration: 310,
  });
}
async function enter(i, automatic = false) {
  if (switching || i === current) return;
  if (i == null) {
    notice('Cluster ID is not in this representative map', 3500);
    return;
  }
  const seq = ++ticket;
  notice('Loading cluster ' + ids[i] + ' · ' + fmt(sizes[i]) + ' molecules…');
  if (sizes[i] >= 250000 && !decoded.has(ids[i])) {
    const bar = document.createElement('progress');
    bar.dataset.id = ids[i];
    bar.style.cssText = 'display:block;width:100%;height:6px;margin-top:8px;accent-color:#79dccc';
    ui('notice').append(bar);
    if (!automatic && hasPreview(i)) {
      preview(i).then((pixels) => {
        if (!pixels || !bar.isConnected) return;
        const image = bitmap(pixels);
        image.style.cssText =
          'display:block;width:min(48vw,232px);height:auto;margin:12px auto 0;background:#effbf7;border-radius:6px';
        bar.before(image);
      });
    }
  }
  try {
    const data = await load(i);
    if (seq !== ticket || switching) return;
    if (automatic && !near(i)) {
      notice('');
      return;
    }
    const f = spacing[i] / 2;
    if (current == null) {
      previous = snapshot();
      // The return button must not immediately re-enter the same tile.
      if (automatic) previous.distance = Math.max(previous.distance, spacing[i] * fit() * 2);
    }
    // Change the origin to the selected representative and renormalize x/y.
    // At the handoff one world-space square occupies exactly the same pixels
    // in the detail map. Local float precision is independent of global zoom.
    const location = automatic ? target().map((v, k) => (v - center(i)[k]) / f) : [0, 0];
    const distance = automatic ? camera.distance[0] / f : fit() * 1.25;
    if (sizes[i] >= 250000) {
      ui('notice').firstChild.textContent = 'Drawing ' + fmt(sizes[i]) + ' molecules…';
      ui('notice').querySelector('progress')?.removeAttribute('value');
    }
    await swap(data, i, location, distance);
    if (!automatic) await glide([0, 0], fit());
    routeTo(i);
    notice('');
  } catch (err) {
    if (seq === ticket) notice(err.message, 6000);
  }
}
async function leave(automatic = false) {
  if (switching) return;
  ++ticket;
  notice('');
  if (current == null) {
    await glide([0, 0], fit());
    routeTo(null);
    return;
  }
  const i = current,
    f = spacing[i] / 2;
  const location = automatic ? target().map((v, k) => v * f + center(i)[k]) : previous.target;
  const distance = automatic ? camera.distance[0] * f : previous.distance;
  await swap(world, null, location, distance, previous);
  previous = null;
  routeTo(null);
  showTiles();
}

// Small in-place trees mask the representative layer. Draw *every* member
// into a density image once. Beyond the handoff TMAP2 picks individual rows.
const miniatures = new Map();
const previews = new Map();
const hasPreview = (i) => sizes[i] >= world.metadata.previewMinRows;
function preview(i) {
  const id = ids[i];
  if (!previews.has(id)) {
    const request = fetch('./preview/' + id + '.bin')
      .then(async (response) => {
        if (!response.ok) return null;
        const bytes = new Uint8Array(await response.arrayBuffer());
        const pixels = bytes.length === 512 * 512 ? bytes : fflate.gunzipSync(bytes);
        return pixels.length === 512 * 512 ? pixels : null;
      })
      .catch(() => null);
    previews.set(id, request);
    if (previews.size > 12) previews.delete(previews.keys().next().value);
  }
  return previews.get(id);
}
function paint(map) {
  const size = 512;
  const density = new Uint8ClampedArray(size * size);
  for (let i = 0; i < map.n; i++) {
    const col = Math.round((map.x[i] + 1) * 0.49 * size + 4),
      row = Math.round((1 - map.y[i]) * 0.49 * size + 4);
    density[row * size + col]++;
  }
  return bitmap(density);
}
function bitmap(density) {
  const size = 512;
  const bitmap = document.createElement('canvas');
  bitmap.width = bitmap.height = size;
  const ctx = bitmap.getContext('2d'),
    image = ctx.createImageData(size, size);
  for (let i = 0; i < density.length; i++) {
    if (!density[i]) continue;
    const a = 4 * i;
    image.data[a] = 0;
    image.data[a + 1] = 135;
    image.data[a + 2] = 123;
    image.data[a + 3] = Math.min(255, 155 + 25 * density[i]);
  }
  ctx.putImageData(image, 0, 0);
  return bitmap;
}
const aim = [innerWidth / 2, innerHeight / 2];
function near(i) {
  if (current != null) return false;
  const [cx, cy] = scatterplot.getScreenPosition(i);
  const side = spacing[i] * scale();
  return (
    side >= Math.min(innerWidth, innerHeight) * 0.72 &&
    Math.abs(cx - aim[0]) <= side / 2 &&
    Math.abs(cy - aim[1]) <= side / 2
  );
}
let idle,
  visibleTiles = [],
  automaticTarget = null;
function showTiles() {
  if (switching) return;
  if (current != null) {
    if (camera.distance[0] > fit() * 1.95) leave(true);
    return;
  }
  const pixels = scale(),
    [cx, cy] = target(),
    list = [];
  if (pixels > innerHeight * 2) {
    const mask = filteredIndices || null;
    for (let j = 0; j < (mask ? mask.length : n); j++) {
      const i = mask ? mask[j] : j,
        side = spacing[i] * pixels;
      if (side < 92) continue;
      const left = innerWidth / 2 + (world.x[i] - cx) * pixels - side / 2;
      const top = innerHeight / 2 - (world.y[i] - cy) * pixels - side / 2;
      if (left + side < 0 || top + side < 0 || left > innerWidth || top > innerHeight) continue;
      list.push({
        i,
        side,
        left,
        top,
        d: Math.hypot(left + side / 2 - aim[0], top + side / 2 - aim[1]),
      });
    }
  }
  visibleTiles = list.sort((a, b) => a.d - b.d).slice(0, 8);
  const keep = new Set();
  for (const { i, side, left, top } of visibleTiles) {
    const id = ids[i];
    keep.add(i);
    let el = miniatures.get(i);
    if (!el) {
      el = document.createElement('button');
      el.className = 'tile';
      el.innerHTML = '<span></span>';
      el.onclick = () => enter(i);
      miniatures.set(i, el);
    }
    el.style.cssText =
      'transform:translate(' +
      left +
      'px,' +
      top +
      'px);width:' +
      side +
      'px;height:' +
      side +
      'px';
    el.firstChild.textContent = '#' + id + ' · ' + fmt(sizes[i]);
    el.firstChild.style.top = Math.min(side - 26, Math.max(0, -top)) + 'px';
    el.firstChild.style.left = Math.min(side - 92, Math.max(0, -left)) + 'px';
    if (!el.isConnected) ui('tiles').append(el);
    if (decoded.has(id) && !el.querySelector('canvas')) el.append(paint(decoded.get(id)));
    if (!el.querySelector('canvas'))
      el.dataset.message = unavailable.has(id) ? 'Unavailable' : 'Zoom in';
  }
  for (const [i, el] of miniatures)
    if (!keep.has(i)) {
      el.remove();
      miniatures.delete(i);
    }
  clearTimeout(idle);
  if (list.length) idle = setTimeout(fillTiles, 145);
}
async function fillTiles() {
  if (current != null || switching) return;
  for (const { i } of visibleTiles.slice(0, 3)) {
    const id = ids[i];
    if (unavailable.has(id)) continue;
    if (near(i) && automaticTarget == null) {
      automaticTarget = i;
      try {
        await enter(i, true);
      } finally {
        automaticTarget = null;
      }
      return;
    }
    if (
      decoded.has(id) ||
      pending.has(id) ||
      pending.size >= 2 ||
      miniatures.get(i)?.querySelector('canvas')
    )
      continue;
    const el = miniatures.get(i);
    el.dataset.message = 'Loading…';
    if (hasPreview(i)) {
      preview(i).then((pixels) => {
        if (!el.isConnected || el.querySelector('canvas')) return;
        if (pixels) el.append(bitmap(pixels));
        else el.dataset.message = 'Zoom in';
      });
      continue;
    }
    // Legacy atlases without density tiles retain the original prefetch limit.
    if (sizes[i] > 500000 && i !== visibleTiles[0].i) {
      el.dataset.message = 'Zoom in';
      continue;
    }
    load(i)
      .catch(() => {})
      .finally(() => {
        if (current == null) showTiles();
      });
  }
}
// Tiles are visual overlays only. Keep wheel and multi-touch on the native
// WebGL canvas, and intercept clicks before its representative card handler.
function hitTile(px, py) {
  const rect = canvas.getBoundingClientRect();
  px -= rect.left;
  py -= rect.top;
  return visibleTiles.find(
    (r) => px >= r.left && px <= r.left + r.side && py >= r.top && py <= r.top + r.side,
  );
}
let down;
canvas.addEventListener(
  'mousedown',
  (e) => {
    down = [e.clientX, e.clientY];
  },
  true,
);
canvas.addEventListener(
  'mouseup',
  (e) => {
    const tile = hitTile(e.clientX, e.clientY);
    if (!tile || current != null) return;
    e.stopImmediatePropagation();
    mouseDownPos = null;
    if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4) enter(tile.i);
  },
  true,
);
canvas.addEventListener('mousemove', (e) => {
  document.body.classList.toggle('over-tile', current == null && !!hitTile(e.clientX, e.clientY));
});
scatterplot.subscribe('view', showTiles);
scatterplot.subscribe('filter', showTiles);
scatterplot.subscribe('unfilter', showTiles);
canvas.addEventListener(
  'wheel',
  (e) => {
    aim[0] = e.offsetX;
    aim[1] = e.offsetY;
  },
  { capture: true, passive: true },
);
function at(px, py, radius) {
  const rect = canvas.getBoundingClientRect();
  px -= rect.left;
  py -= rect.top;
  const [cx, cy] = target(),
    p = scale();
  let best = radius * radius,
    match = null;
  for (let j = 0; j < (filteredIndices ? filteredIndices.length : n); j++) {
    const i = filteredIndices ? filteredIndices[j] : j;
    const d =
      ((x[i] - cx) * p + innerWidth / 2 - px) ** 2 + ((cy - y[i]) * p + innerHeight / 2 - py) ** 2;
    if (d < best) {
      best = d;
      match = i;
    }
  }
  return match;
}
canvas.addEventListener('dblclick', (e) => {
  if (current != null || switching || hitTile(e.clientX, e.clientY)) return;
  const i = at(e.clientX, e.clientY, 10);
  if (i != null) enter(i);
});
cardStack.addEventListener('click', (e) => {
  if (e.target.closest('.card-link')) {
    e.preventDefault();
    enter(pinnedCards[currentCardIndex]);
  }
});
ui('world').onclick = () => leave();
ui('jump').onsubmit = (e) => {
  e.preventDefault();
  jump.blur();
  if (jump.value.trim()) enter(byId.get(Number(jump.value)));
};
function navigate() {
  const area = /^#around\/(\d+)$/.exec(location.hash);
  if (area && byId.has(+area[1]) && current == null) {
    const i = byId.get(+area[1]);
    // Keep the target comfortably above the 92 px tile cutoff on phones.
    const distance = spacing[i] * Math.min(fit() * 1.8, innerHeight / (2 * 140));
    return scatterplot.zoomToLocation(center(i), distance);
  }
  const route = /^#cluster\/(\d+)$/.exec(location.hash);
  if (route) return enter(byId.get(+route[1]));
  return leave();
}
window.addEventListener('popstate', navigate);
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !ui('notice').hidden) {
    ticket++;
    notice('');
  }
});
const fingers = new Map();
let tap;
function gesture() {
  const [a, b = a] = fingers.values();
  const rect = canvas.getBoundingClientRect();
  return [
    (a.clientX + b.clientX) / 2 - rect.left,
    (a.clientY + b.clientY) / 2 - rect.top,
    Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)),
  ];
}
canvas.addEventListener('pointerdown', (e) => {
  if (e.pointerType !== 'touch') return;
  e.preventDefault();
  tap = fingers.size ? null : e;
  fingers.set(e.pointerId, e);
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener('pointermove', (e) => {
  if (!fingers.has(e.pointerId) || switching) return;
  const [ax, ay, a] = gesture(),
    before = scale(),
    [cx, cy] = target();
  fingers.set(e.pointerId, e);
  const [bx, by, b] = gesture(),
    after = (before * b) / a;
  if (tap && Math.hypot(tap.offsetX - bx, tap.offsetY - by) > 5) tap = null;
  aim[0] = bx;
  aim[1] = by;
  camera.lookAt(
    [
      cx + (ax - innerWidth / 2) / before - (bx - innerWidth / 2) / after,
      cy - (ay - innerHeight / 2) / before + (by - innerHeight / 2) / after,
    ],
    innerHeight / (2 * after),
  );
  scatterplot.redraw();
});
canvas.addEventListener('pointerup', (e) => {
  if (!fingers.delete(e.pointerId)) return;
  if (tap && !switching) {
    const tile = hitTile(e.clientX, e.clientY);
    if (tile && current == null) {
      tap = null;
      enter(tile.i);
      return;
    }
    const i = at(e.clientX, e.clientY, 15);
    if (i != null) pinRow(i);
  }
  tap = null;
});
canvas.addEventListener('lostpointercapture', (e) => fingers.delete(e.pointerId));
await scatterplot.zoomToLocation([0, 0], fit());
ready();
if (location.hash) navigate();
