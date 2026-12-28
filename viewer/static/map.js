// TMAP2 ships regl as UMD and the scatterplot as ESM with bare imports.
async function loadScatterplot() {
  const vendor = new URL('/vendor/', location.href);
  async function source(name) {
    const response = await fetch(new URL(name, vendor));
    if (!response.ok) throw new Error(`Cannot load ${name} (${response.status})`);
    return response.text();
  }
  const [regl, scatter] = await Promise.all([
    source('regl.min.js'), source('regl-scatterplot.esm.js'),
  ]);
  const moduleUrl = code => URL.createObjectURL(new Blob([code], {type: 'text/javascript'}));
  const reglUrl = moduleUrl(`const module = {exports: {}}, exports = module.exports;
    ${regl}
    export default module.exports;`);
  const scatterUrl = moduleUrl(scatter
    .replace(/from ['"]regl['"]/, `from '${reglUrl}'`)
    .replace(/from ['"]pub-sub-es['"]/, `from '${new URL('pub-sub-es.js', vendor)}'`));
  try {
    return await import(scatterUrl);
  } finally {
    URL.revokeObjectURL(scatterUrl);
    URL.revokeObjectURL(reglUrl);
  }
}

// Keep one world unit equal on both axes, even on a portrait display.
// The third component indexes the color texture, independent of filtering.
function normalize({x, y}) {
  if (!x.length) return {points: [], halfWidth: 1, halfHeight: 1};
  let left = Infinity, bottom = Infinity, right = -Infinity, top = -Infinity;
  for (let i = 0; i < x.length; i++) {
    left = Math.min(left, x[i]);
    right = Math.max(right, x[i]);
    bottom = Math.min(bottom, y[i]);
    top = Math.max(top, y[i]);
  }
  const dx = right - left, dy = top - bottom;
  const scale = 2 / (Math.max(dx, dy) || 1);
  const points = Array.from(x, (value, i) => [
    (value - left - dx / 2) * scale, (y[i] - bottom - dy / 2) * scale, i,
  ]);
  return {points, halfWidth: dx * scale / 2, halfHeight: dy * scale / 2};
}

// Draw the tree in the scatterplot's framebuffer before its point pass.
// Both passes use the same camera, pixel ratio and viewport.
function addTree(renderer) {
  const {regl, render} = renderer;
  const vertices = regl.buffer({type: 'float'});
  let count = 0;
  const lines = regl({
    vert: `precision highp float;
      attribute vec2 position;
      uniform mat4 view;
      uniform float aspect;
      void main() {
        gl_Position = view * vec4(position, 0., 1.);
        gl_Position.x /= aspect;
      }`,
    frag: `precision mediump float;
      void main() { gl_FragColor = vec4(0.55, 0.63, 0.63, 1.); }`,
    attributes: {position: {buffer: vertices, size: 2}},
    uniforms: {view: regl.prop('view'), aspect: regl.prop('aspect')},
    depth: {enable: false},
    primitive: 'lines',
    count: () => count,
  });
  return {
    attach(plot) {
      renderer.render = (drawPoints, target) => render(() => {
        if (count) lines({view: plot.get('cameraView'), aspect: target.width / target.height});
        drawPoints();
      }, target);
    },
    update(points, edges, visible) {
      const data = new Float32Array(edges.length * 4);
      let offset = 0;
      for (const [a, b] of edges) {
        if (visible && (!visible[a] || !visible[b])) continue;
        data[offset++] = points[a][0];
        data[offset++] = points[a][1];
        data[offset++] = points[b][0];
        data[offset++] = points[b][1];
      }
      count = offset / 2;
      if (count) vertices(data.subarray(0, offset));
    },
  };
}

export async function createMap(canvas, {onSelect, onHover, onView} = {}) {
  const {default: createScatterplot, createRenderer} = await loadScatterplot();
  const parent = canvas.parentElement;
  const backgroundColor = '#fbfcfa';
  Object.assign(canvas.style, {position: 'absolute', inset: '0', touchAction: 'none', backgroundColor});
  let width = parent.clientWidth || 1, height = parent.clientHeight || 1;
  const renderer = createRenderer({canvas: document.createElement('canvas')});
  renderer.resize(width, height);
  const tree = addTree(renderer);
  const plot = createScatterplot({
    renderer, canvas, width, height, backgroundColor, syncEvents: true,
    colorBy: 'valueA', pointScaleMode: 'constant', pointSizeMouseDetection: 3,
    opacity: 0.94, opacityInactiveScale: 0.68, pointSizeSelected: 6, pointOutlineWidth: 2,
    actionKeyMap: {}, lassoInitiator: false, lassoOnLongPress: false,
    deselectOnEscape: false, deselectOnDblClick: false,
  });
  tree.attach(plot);
  const camera = plot.get('camera');
  // Handle drags and pinches together, leaving wheel zoom to regl-scatterplot.
  camera.config({isPan: false});
  let layout = {points: [], halfWidth: 1, halfHeight: 1};
  let edges = [], visible = null;
  let animation;
  const fit = () => (Math.max(layout.halfWidth * height / width, layout.halfHeight) || 1) / 0.91;
  const magnification = () => fit() / camera.distance[0];
  const stop = () => cancelAnimationFrame(animation);
  function move(target, distance) {
    camera.lookAt(target, distance);
    plot.redraw();
  }
  function reset() {
    stop();
    move([0, 0], fit());
  }
  function zoom(factor) {
    stop();
    camera.scale(factor);
    plot.redraw();
  }
  function focus(index, offsetY = 0) {
    const point = layout.points[index];
    if (!point) return;
    stop();
    const [x, y] = camera.target;
    const start = performance.now(), distance = camera.distance[0];
    const end = Math.min(distance, fit() / (layout.points.length > 5000 ? 5 : 3.5));
    function step(now) {
      const t = Math.min(1, (now - start) / 380);
      const u = t * t * (3 - 2 * t);
      move([x + (point[0] - x) * u, y + (point[1] - y - offsetY * 2 * end / height) * u], distance + (end - distance) * u);
      if (t < 1) animation = requestAnimationFrame(step);
    }
    animation = requestAnimationFrame(step);
  }
  function bounds() {
    camera.setScaleBounds([0.5 / fit(), 256 / fit()]);
  }
  new ResizeObserver(() => {
    const w = parent.clientWidth, h = parent.clientHeight;
    if (!w || !h || (w === width && h === height)) return;
    stop();
    const z = magnification();
    width = w;
    height = h;
    renderer.resize(w, h);
    plot.set({width, height});
    bounds();
    move(camera.target, fit() / z);
  }).observe(parent);
  plot.subscribe('view', () => onView?.(magnification()));

  function select(index) {
    if (index == null) plot.deselect({preventEvent: true});
    else plot.select(index, {preventEvent: true});
  }
  function filter(indices) {
    // The filter panel emits indices once, in row order. A byte mask is
    // shared by edge filtering and hit testing during a drag.
    visible = indices == null ? null : new Uint8Array(layout.points.length);
    if (visible) for (let i = 0; i < indices.length; i++) visible[indices[i]] = 1;
    tree.update(layout.points, edges, visible);
    return visible ? plot.filter(indices) : plot.unfilter();
  }
  async function draw(data, colors) {
    layout = normalize(data);
    edges = data.edges || [];
    visible = null;
    plot.hover();
    select(null);
    tree.update(layout.points, edges, visible);
    bounds();
    reset();
    plot.set({pointColor: colors, pointSize: layout.points.length > 5000 ? 3.6 : 6});
    await plot.draw(layout.points);
  }

  canvas.style.cursor = 'grab';
  let clientX, clientY;
  canvas.addEventListener('mousemove', event => {
    clientX = event.clientX;
    clientY = event.clientY;
  });
  plot.subscribe('pointover', index => {
    canvas.style.cursor = 'pointer';
    onHover?.(index, clientX, clientY);
  });
  plot.subscribe('pointout', () => {
    canvas.style.cursor = 'grab';
    onHover?.(null, clientX, clientY);
  });
  canvas.addEventListener('wheel', stop, {passive: true});

  // Use the same nearest-point rule for clicks and taps, with a wider touch target.
  function nearest(event, radius) {
    const rect = canvas.getBoundingClientRect();
    const scale = height / (2 * camera.distance[0]);
    const [cx, cy] = camera.target;
    const x = cx + (event.clientX - rect.left - width / 2) / scale;
    const y = cy - (event.clientY - rect.top - height / 2) / scale;
    let best = (radius / scale) ** 2;
    let index = null;
    for (const [px, py, i] of layout.points) {
      const d = (px - x) ** 2 + (py - y) ** 2;
      if (d < best && (!visible || visible[i])) {
        best = d;
        index = i;
      }
    }
    return index;
  }
  function pick(event) {
    const index = nearest(event, event.pointerType === 'touch' ? 18 : 7);
    select(index);
    onSelect?.(index);
  }
  // Avoid a second selection from the renderer's native click handler.
  canvas.addEventListener('click', e => e.stopImmediatePropagation(), true);
  let tap;
  const pointers = new Map();
  function gesture() {
    const [a, b = a] = pointers.values();
    return {
      x: (a.clientX + b.clientX) / 2,
      y: (a.clientY + b.clientY) / 2,
      span: Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY),
    };
  }
  canvas.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    stop();
    tap = pointers.size ? null : e;
    canvas.setPointerCapture(e.pointerId);
    if (e.pointerType === 'touch') e.preventDefault();
    pointers.set(e.pointerId, e);
  });
  canvas.addEventListener('pointermove', e => {
    if (tap && Math.hypot(e.clientX - tap.clientX, e.clientY - tap.clientY) > 5) tap = null;
    if (!pointers.has(e.pointerId)) return;
    const before = gesture();
    pointers.set(e.pointerId, e);
    const after = gesture();
    const unit = 2 / height;
    if (before.span && after.span) {
      const rect = canvas.getBoundingClientRect();
      camera.scale(after.span / before.span, [
        (before.x - rect.left - width / 2) * unit, (rect.top + height / 2 - before.y) * unit,
      ]);
    }
    camera.pan([(after.x - before.x) * unit, (before.y - after.y) * unit]);
    plot.redraw();
  });
  canvas.addEventListener('pointerup', e => {
    pointers.delete(e.pointerId);
    if (tap?.pointerId === e.pointerId) pick(e);
    tap = null;
  });
  canvas.addEventListener('lostpointercapture', e => {
    pointers.delete(e.pointerId);
    tap = null;
  });

  return {
    pointSize: pointSize => plot.set({pointSize}),
    nearest, magnification, draw, color: colors => plot.set({pointColor: colors}), filter, focus, select, zoom, reset,
    snapshot: () => Array.from(camera.view),
    restore(state) {
      stop();
      plot.view(new Float32Array(state));
    },
  };
}
