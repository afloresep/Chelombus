import {createFilters} from './filters.js';
import {createMap} from './map.js';

const $ = id => document.getElementById(id);
const fmt = n => n.toLocaleString('en-US');
const names = ['Molecular weight', 'LogP', 'TPSA'];
const units = [' Da', '', ' Å²'];
const pageSize = 2000;
const palette = ['#493892', '#3157b3', '#177fc2', '#058f92', '#27a76f', '#98bc40', '#e2ac2c', '#da702b', '#bb3739'];
const colors = Array.from({length: 256}, (_, i) => {
  const t = i / 255 * (palette.length - 1), lo = Math.floor(t);
  const rgb = [1,3,5].map(k => {
    const read = j => parseInt(palette[j].slice(k, k + 2), 16);
    return Math.round(read(lo) + (read(Math.ceil(t)) - read(lo)) * (t - lo));
  });
  return '#' + rgb.map(v => v.toString(16).padStart(2, '0')).join('');
});
let filters, overview, data, map, saved, selected, busy = false, timer, hoverTimer;
let active = null, origin, projectionQuery, request;
const isGlobal = () => data === overview;
const reps = new Map();

async function api(path, options) {
  const res = await fetch('/api/' + path, options);
  if (!res.ok) throw Error((await res.json()).error);
  return path === 'overview' ? res.arrayBuffer() : res.json();
}

function unpack(buffer) {
  const [n, m] = new Uint32Array(buffer, 0, 2);
  const xy = new Uint16Array(buffer, 8, 2*n);
  let offset = 8 + n*4;
  function read(type, size) {
    const result = new type(buffer, offset, size);
    offset += result.byteLength;
    return result;
  }
  const pairs = read(Uint32Array, 2*m);
  const ids = read(Uint32Array, n), sizes = read(Uint32Array, n);
  // Older prepared overviews contain only the first three columns.
  const columns = offset + n*3*4 === buffer.byteLength ? names : [...names, 'Number of rings', 'HBA', 'HBD'];
  const axis = k => Float32Array.from(ids, (_, i) => xy[2*i+k] / 32767.5 - 1);
  return {
    x: axis(0), y: axis(1), ids, sizes, total: sizes.reduce((a,b) => a+b, 0),
    edges: Array.from({length:m}, (_,i) => [pairs[i*2], pairs[i*2+1]]),
    props: Object.fromEntries(columns.map(name => [name, read(Float32Array, n)])),
  };
}

function message(text, duration = 0) {
  clearTimeout(timer);
  $('status').textContent = text;
  $('status').hidden = !text;
  if (duration) timer = setTimeout(() => message(''), duration);
}

function colorize() {
  const key = $('property').value;
  const values = key === 'Cluster size' ? data.sizes : data.props[key];
  // Keep property bounds fixed across global and local maps.
  $('localScale').hidden = isGlobal() || !overview.props[key];
  const sorted = Float32Array.from($('rescale').checked ? values : overview.props[key] || values).sort();
  const low = key === 'Tanimoto' ? sorted[0] : sorted[Math.floor(sorted.length * .02)];
  const high = sorted[Math.floor(sorted.length * .98)];
  const unit = units[names.indexOf(key)] || '';
  const label = v => fmt(+v.toFixed(['LogP','Tanimoto'].includes(key) ? 2 : 0)) + unit;
  $('low').textContent = '≤ ' + label(low);
  $('high').textContent = '≥ ' + label(high);
  $('ramp').style.background = 'linear-gradient(90deg,' + palette.join(',') + ')';
  return Array.from(values, v => colors[Math.min(255, Math.max(0, Math.round(255*(v-low)/(high-low || 1))))]);
}

function filter() {
  active = filters.select(data.ids.length);
  const limited = active !== null;
  $('export').hidden = isGlobal();
  $('export').disabled = active?.length === 0;
  $('matches').textContent = fmt(active?.length ?? data.ids.length) + ' / ' + fmt(data.ids.length);
  $('badge').hidden = !limited;
  $('summary').textContent = (limited ? fmt(active.length) + ' of ' : '') +
    (isGlobal() ? fmt(data.ids.length) + ' clusters · ' + fmt(data.total) + ' molecules'
      : data.full ? fmt(data.total) + ' molecules · Complete cluster'
      : fmt(data.ids.length) + (data.props.Tanimoto ? ' nearest · ' : ' on page · ') + fmt(data.total) + ' molecules');
  return map.filter(active);
}

function snapshot() {
  return {data, selected, projectionQuery, camera: map.snapshot(), key: $('property').value,
    filters: filters.save()};
}

async function display(next, restore = null) {
  close();
  data = next;
  const global = isGlobal();
  $('home').disabled = global;
  $('crumb').textContent = global ? '' : '›  Cluster ' + data.cid;
  $('pages').hidden = global || !!data.props.Tanimoto || data.full;
  $('all').hidden = data.total <= pageSize;
  $('neighborhood').hidden = !data.props.Tanimoto;
  $('back').textContent = origin?.data === overview ? '‹ Projection' : origin?.data.full ? '‹ Full cluster' : '‹ Back to preview';
  if (!global) {
    const pages = Math.ceil(data.total / pageSize);
    $('page').replaceChildren(...Array.from({length:pages}, (_,i) => new Option('Preview ' + (i+1) + ' of ' + pages, i)));
    $('page').value = data.page;
    $('prev').disabled = !data.page;
    $('next').disabled = data.page + 1 === pages;
  }
  $('scope').textContent = global ? 'Applies to cluster representatives.' : data.props.Tanimoto ? 'Applies to the displayed neighbors.' : data.full ? 'Applies to every molecule in this cluster.' : 'Only this preview. Choose Map all for the entire cluster.';
  $('hint').textContent = global ? 'Select a cluster to explore its molecules' : 'Select a molecule to inspect its structure';
  const key = data.props.Tanimoto ? 'Tanimoto' : restore ? restore.key : $('property').value;
  const columns = global ? {...data.props, 'Cluster size': data.sizes} : data.props;
  const options = Object.keys(columns);
  $('property').replaceChildren(...options.map(v => new Option(v === names[0] ? 'Exact mass' : v,v)));
  $('property').value = options.includes(key) ? key : names[0];
  const keep = !global && document.body.dataset.cluster === String(data.cid) && !data.props.Tanimoto;
  filters = createFilters($('inputs'), columns, restore?.filters ?? (keep ? filters.save() : null), filter);
  await map.draw(data, colorize());
  $('size').value = data.ids.length > 5000 ? 3.6 : 6;
  if (restore) map.restore(restore.camera);
  await filter();
  document.body.dataset.cluster = global ? '' : data.cid;
  document.body.dataset.page = global ? '' : data.full ? 'all' : data.page;
  if (!data.props.Tanimoto && document.body.dataset.ready) {
    const hash = global ? '' : '#cluster/' + data.cid + '/' + (data.full ? 'all' : data.page);
    if (location.hash !== hash) history.pushState(null, '', location.pathname + hash);
  }
  document.body.dataset.ready = 'true';
}

async function act(fn) {
  if (busy) return;
  busy = true;
  document.body.setAttribute('aria-busy', 'true');
  $('tip').hidden = true;
  try {
    await fn();
    message('');
  } catch (err) {
    if (err.name === 'AbortError') {
      message('Stopped waiting. The layout will be cached when ready.', 2800);
      return;
    }
    console.error(err);
    message(err.message, 4500);
    if (data && !isGlobal()) $('page').value = data.page;
  } finally {
    busy = false;
    request = null;
    $('cancel').hidden = true;
    document.body.removeAttribute('aria-busy');
  }
}

function openPage(cid, page, index) {
  return act(async () => {
    const full = page === 'all';
    message(full ? 'Mapping the whole cluster. Large maps can take a minute…' :
      'Loading cluster ' + cid + ' · Preview ' + (page+1) + '…');
    request = new AbortController();
    $('cancel').hidden = !full;
    const next = await api(full ? 'cluster/' + cid : 'page/' + cid + '/' + page, {signal: request.signal});
    $('cancel').hidden = true;
    if (isGlobal()) saved = snapshot();
    await display(next);
    if (index != null) {
      await inspect(index, null, true);
    }
  });
}

function close() {
  selected = null;
  map.select(null);
  $('panel').hidden = $('tip').hidden = true;
}

async function compound(i) {
  if (!isGlobal()) return {id: data.ids[i], smiles: data.smiles[i]};
  if (!reps.has(i)) {
    if (reps.size >= 128) reps.delete(reps.keys().next().value);
    reps.set(i, api('rep/' + i).catch(err => { reps.delete(i); throw err; }));
  }
  return reps.get(i);
}

function structure(target, smiles) {
  const small = target === 'preview';
  $(target).replaceChildren();
  const drawer = new window.SmiDrawer({
    width: small ? 182 : 266, height: small ? 115 : 182,
    bondThickness: 1.6, compactDrawing: false, padding: 4,
  });
  drawer.draw(smiles, '#' + target, 'light');
}

async function similar(cid, query) {
  await act(async () => {
    message('Comparing ' + fmt(overview.sizes[overview.ids.indexOf(cid)]) + ' structures…');
    request = new AbortController();
    $('cancel').hidden = false;
    const result = await api('neighbors/' + cid, {method:'POST', body:query, signal:request.signal});
    if (!data.props.Tanimoto) origin = snapshot();
    if (isGlobal()) saved = origin;
    await display(result);
    await inspect(0);
  });
}

function center(i) {
  const offset = innerWidth <= 640 ? Math.max(0, ($('panel').offsetHeight - 90)/2) : 0;
  map.focus(i, offset);
}

async function inspect(i, projection = null, focus = false, restored = false) {
  if (i == null) return close();
  selected = i;
  projectionQuery = projection;
  map.select(i);
  const view = data;
  const mol = await compound(i);
  if (view !== data || i !== selected) return;
  const global = isGlobal();
  $('tip').hidden = $('ranges').hidden = true;
  $('panel').hidden = $('details').hidden = false;
  $('panel').scrollTop = 0;
  $('kind').textContent = global ? (projection ? 'Projected cluster · MQN' : 'Cluster representative') : 'Enamine REAL · Molecule';
  $('name').textContent = global ? 'Cluster ' + data.ids[i] : mol.id;
  $('description').textContent = projection ? 'No exact match here. MQN projection to ' + fmt(data.sizes[i]) + ' rows by properties. Representative shown.' : global ? fmt(data.sizes[i]) + ' molecules · Representative below' : data.props.Tanimoto ? 'Tanimoto ' + data.props.Tanimoto[i].toFixed(3) + ' · Rank ' + fmt(i+1) : 'Cluster ' + data.cid + (data.full ? ' · Complete map' : ' · Preview ' + (data.page + 1));
  structure('molecule', mol.smiles);
  $('values').replaceChildren(...names.map((name,k) => {
    const el = document.createElement('span'), value = document.createElement('b');
    el.textContent = ['Mass (Da)', 'LogP', 'TPSA (Å²)'][k];
    value.textContent = data.props[name][i].toFixed(2);
    el.append(value);
    return el;
  }));
  $('smiles').textContent = mol.smiles;
  $('copy').textContent = 'Copy';
  $('whole').hidden = !global || data.sizes[i] <= pageSize;
  $('whole').textContent = global ? 'Map all ' + fmt(data.sizes[i]) + ' molecules' : '';
  $('whole').onclick = () => openPage(data.ids[i], 'all');
  $('open').textContent = global ? 'Preview ' + fmt(Math.min(pageSize, data.sizes[i])) + ' molecules →' : 'Center molecule';
  $('open').onclick = () => global ? openPage(data.ids[i], 0) : center(i);
  $('similar').hidden = global && !projection;
  $('similar').textContent = projection ? 'Find neighbors of your SMILES' : 'Find similar in entire cluster';
  $('similar').onclick = () => similar(global ? data.ids[i] : data.cid, projection || mol.smiles);
  if (!restored && (focus || innerWidth <= 640)) center(i);
}

function hover(i,x,y) {
  clearTimeout(hoverTimer);
  $('tip').hidden = true;
  if (i == null || busy || !Number.isFinite(x) || innerWidth <= 640 || !$('panel').hidden) return;
  const view = data;
  hoverTimer = setTimeout(async () => {
    const mol = await compound(i);
    if (busy || view !== data || !$('panel').hidden) return;
    const tip = $('tip');
    tip.style.left = Math.max(0, Math.min(x+16, innerWidth-214)) + 'px';
    tip.style.top = Math.max(0, Math.min(y-$('viewport').parentElement.offsetTop+12, innerHeight-245)) + 'px';
    tip.hidden = false;
    tip.querySelector('b').textContent = isGlobal() ? 'Cluster ' + data.ids[i] + ' · ' + fmt(data.sizes[i]) : mol.id;
    structure('preview', mol.smiles);
  }, 160);
}

async function search() {
  const q = $('query').value.trim();
  if (!q) return;
  $('query').blur();
  $('suggest').hidden = true;
  let found;
  await act(async () => {
    message('Locating compound…');
    const numeric = /^#?\d+$/.test(q);
    const result = numeric ? {index: overview.ids.indexOf(Number(q.replace('#','')))}
      : await api('search', {method:'POST', body:q});
    if (result.index < 0) throw Error('Cluster not found.');
    if (!isGlobal()) await display(overview, saved);
    if (active && !active.includes(result.index)) {
      resetFilters();
    }

    if (result.position != null) found = result;
    else await inspect(result.index, numeric ? null : q, true);
  });
  if (found) {
    await openPage(overview.ids[found.index], Math.floor(found.position/pageSize), found.position % pageSize);
    if (!isGlobal()) message('Structure found in this cluster', 2300);
  }
}

function resetFilters() {
  filters.clear();
}

async function start() {
  [map, overview] = await Promise.all([
    createMap($('map'), {
      onSelect: i => { if (!busy) inspect(i).catch(err => message(err.message, 3000)); },
      onHover: hover,
    }), api('overview').then(unpack),
  ]);
  const initial = location.hash;
  await display(overview);
  message('');
  function navigate(hash) {
    const route = /^#cluster\/(\d+)\/(all|\d+)$/.exec(hash);
    if (route) return openPage(+route[1], route[2] === 'all' ? 'all' : +route[2]);
    if (!isGlobal()) return act(() => display(overview, saved));
  }
  window.onpopstate = () => navigate(location.hash);
  if (initial) navigate(initial);
  $('plus').onclick = () => map.zoom(1.7);
  $('minus').onclick = () => map.zoom(1/1.7);
  $('reset').onclick = () => map.reset();
  $('home').onclick = () => act(() => display(overview, saved));
  $('all').onclick = () => openPage(data.cid, 'all');
  $('export').onclick = () => {
    const rows = active ?? Array.from(data.ids.keys());
    const text = rows.map(i => data.smiles[i] + '\t' + data.ids[i] + '\n').join('');
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([text], {type:'text/plain'}));
    link.download = 'cluster-' + data.cid + '-' + rows.length + '.smi';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  $('page').onchange = () => openPage(data.cid, +$('page').value);
  $('back').onclick = () => act(async () => {
    const previous = origin;
    await display(previous.data, previous);
    if (previous.selected != null) await inspect(previous.selected, previous.projectionQuery, false, true);
  });
  $('cancel').onclick = () => request?.abort();
  $('rescale').onchange = () => map.color(colorize());
  $('prev').onclick = () => openPage(data.cid, data.page - 1);
  $('next').onclick = () => openPage(data.cid, data.page + 1);
  $('property').onchange = () => map.color(colorize());
  $('filters').onclick = () => {
    const hide = !$('panel').hidden && !$('ranges').hidden;
    close();
    $('panel').hidden = $('ranges').hidden = hide;
    $('details').hidden = true;
    $('panel').scrollTop = 0;
  };
  $('size').oninput = () => map.pointSize(+$('size').value);
  $('clear').onclick = resetFilters;
  document.querySelector('.close').onclick = close;
  $('copy').onclick = async () => {
    try { await navigator.clipboard.writeText($('smiles').textContent); $('copy').textContent = 'Copied'; }
    catch { message('Select the SMILES to copy it manually.', 3000); }
  };
  $('search').onsubmit = e => { e.preventDefault(); search(); };
  $('query').onfocus = $('query').oninput = () => $('suggest').hidden = !!$('query').value;
  $('search').onfocusout = e => { if (!$('search').contains(e.relatedTarget)) $('suggest').hidden = true; };
  $('sample').onclick = async () => { $('query').value = (await api('rep/0')).smiles; search(); };
  // A deliberate further zoom over a representative opens its first page.
  let wheelTimer;
  $('map').addEventListener('wheel', e => {
    clearTimeout(wheelTimer);
    if (busy || e.deltaY >= 0 || !isGlobal() || map.magnification() < 12) return;
    wheelTimer = setTimeout(() => {
      if (busy || !isGlobal() || map.magnification() < 15 || !$('panel').hidden) return;
      const index = map.nearest(e, 16);
      if (index != null) openPage(data.ids[index], 0);
    }, 180);
  }, {passive:true});
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && request) { request.abort(); return; }
    if (e.key === 'Escape') { close(); $('query').blur(); }
    if (e.key === '/' && e.target.tagName !== 'INPUT') { e.preventDefault(); $('query').focus(); }
  });
}


start().catch(err => { console.error(err); message('Could not load the map. ' + err.message); });
