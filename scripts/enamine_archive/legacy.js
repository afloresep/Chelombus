// Only used by the migration preview. Parse published Faerun arrays as data
// off the UI thread while their static binary replacements are being built.
async function read(name) {
  const response = await fetch('../' + name);
  if (!response.ok) throw Error('Source map unavailable');
  return response.text();
}

async function convert({ cid, n, palette, names, series }) {
  const html = await read('tmap_' + cid + '_TMAP.html');
  const meta = JSON.parse(/this\.scatterMeta = (.*);/.exec(html)[1])[0];
  const name = meta.name;
  if (
    !['tmap_' + cid + '_TMAP', 'tmap_cluster_' + cid + '_TMAP'].includes(name) ||
    meta.series_title.join('|').toLowerCase() !== series.join('|').toLowerCase()
  ) {
    throw Error('Unexpected source map');
  }
  const external = /src="(tmap_(?:cluster_)?\d+_TMAP\.js)"/.exec(html);
  const data = external ? await read(external[1]) : html.slice(html.indexOf('const data = {'));
  const lines = data.split('\n');
  if (lines[1] !== name + ': {') throw Error('Wrong cluster');
  const tree = lines.indexOf(name + '_tree: {');
  function numbers(i, key, size) {
    const line = lines[i];
    if (!line.startsWith(key + ': [') || !line.endsWith('],')) throw Error('Bad geometry');
    const a = JSON.parse(line.slice(3, -1));
    if (size != null && a.length !== size) throw Error('Wrong source count');
    return a;
  }
  const x = numbers(2, 'x', n),
    y = numbers(3, 'y', n);
  const labels = lines[5].slice(10, -3).split("','");
  if (labels.length !== n || labels.some((s) => !s || /[<>']/.test(s))) throw Error('Bad label');
  const a = numbers(tree + 1, 'x'),
    b = numbers(tree + 2, 'y', a.length);
  if (a.length % 2) throw Error('Incomplete tree');
  const header = new TextEncoder().encode(
    JSON.stringify({ cid, n, names, edges: a.length / 2, low: meta.min_c, high: meta.max_c }),
  );
  const length = Math.ceil(header.length / 4) * 4;
  const text = new TextEncoder().encode(labels.join('\n'));
  const buffer = new ArrayBuffer(
    4 + length + 8 * n + 4 * a.length + names.length * n + text.length,
  );
  new DataView(buffer).setUint32(0, length, true);
  const prefix = new Uint8Array(buffer, 4, length);
  prefix.fill(32);
  prefix.set(header);
  const xy = new Float32Array(buffer, length + 4, 2 * n);
  const indices = new Uint32Array(buffer, xy.byteOffset + xy.byteLength, a.length);
  const lookup = new Map();
  let left = Infinity,
    right = -Infinity,
    top = Infinity,
    bottom = -Infinity;
  for (let i = 0; i < n; i++) {
    lookup.set(x[i] + ',' + y[i], i);
    left = Math.min(left, x[i]);
    right = Math.max(right, x[i]);
    top = Math.min(top, y[i]);
    bottom = Math.max(bottom, y[i]);
  }
  const scale = Math.max(right - left, bottom - top, 1e-12);
  for (let i = 0; i < n; i++) {
    xy[i * 2] = (2 * x[i] - left - right) / scale;
    xy[i * 2 + 1] = (2 * y[i] - top - bottom) / scale;
  }
  for (let i = 0; i < a.length; i++) {
    const j = lookup.get(a[i] + ',' + b[i]);
    if (j == null) throw Error('Missing vertex');
    indices[i] = j;
  }
  const colors = new Map(palette.map((key, i) => [key, i]));
  let offset = indices.byteOffset + indices.byteLength;
  names.forEach((_, j) => {
    const bins = new Uint8Array(buffer, offset, n);
    offset += n;
    if (meta.min_c[j] === meta.max_c[j]) return;
    const [r, g, b] = ['r', 'g', 'b'].map((key, k) => numbers(8 + 5 * j + k, key, n));
    for (let i = 0; i < n; i++) {
      const bin = colors.get(65536 * r[i] + 256 * g[i] + b[i]);
      if (bin == null) throw Error('Unknown color');
      bins[i] = bin;
    }
  });
  new Uint8Array(buffer, offset).set(text);
  return buffer;
}
self.onmessage = async ({ data }) => {
  try {
    const buf = await convert(data);
    self.postMessage(buf, [buf]);
  } catch (error) {
    self.postMessage({ error: error.message });
  }
};
