// Adapted from TMAP2's Explore sidebar (templates/base.html.j2). Keep its
// histogram brushes and categorical rows, with pointer capture for touch,
// linked counts and a fresh column set whenever the SPA swaps the map.
const fmt = (n) => n.toLocaleString('en-US');
const labels = { 'Molecular weight': 'Exact mass (Da)', TPSA: 'TPSA (Å²)' };

function histogram(name, values, body, state, changed) {
  let min = Infinity,
    max = -Infinity;
  for (const value of values) {
    if (value < min) min = value;
    if (value > max) max = value;
  }
  const discrete = ['HBA', 'HBD'].includes(name);
  const bins = discrete ? max - min + 1 : min === max ? 1 : 40;
  const span = max - min;
  const indices = new Uint8Array(values.length);
  const totals = new Uint32Array(bins),
    counts = new Uint32Array(bins);
  for (let i = 0; i < values.length; ++i) {
    const j = discrete
      ? values[i] - min
      : Math.min(bins - 1, Math.floor(((values[i] - min) / (span || 1)) * bins));
    indices[i] = j;
    totals[j]++;
  }
  body.innerHTML =
    '<div class="fs-histogram"></div><div class="row limits">' +
    '<input type="number" step="any"><span>to</span><input type="number" step="any"></div>';
  const hist = body.firstChild;
  const bars = [];
  const peak = Math.max(...totals);
  for (let j = 0; j < bins; j++) {
    const bar = document.createElement('div');
    bar.className = 'fs-hist-bar';
    bar.style.height = (100 * totals[j]) / peak + '%';
    bars.push(bar.appendChild(document.createElement('i')));
    hist.append(bar);
  }
  const brush = document.createElement('div');
  brush.className = 'fs-hist-brush';
  hist.append(brush);
  const [lo, hi] = body.querySelectorAll('input');
  for (const [input, index] of [
    [lo, 0],
    [hi, 1],
  ]) {
    input.setAttribute('aria-label', name + (index ? ' Max' : ' Min'));
    input.placeholder = String(+[min, max][index].toFixed(3));
    input.value = state?.[index] ?? '';
    input.oninput = () => changed();
  }
  const clear = () => {
    lo.value = hi.value = '';
  };
  const clamp = (f) => Math.min(1, Math.max(0, f));
  let drag;
  function move(e) {
    if (e.pointerId !== drag?.id) return;
    const { start, left, width } = drag;
    const x = clamp((e.clientX - left) / width);
    const a = Math.min(start, x),
      b = Math.max(start, x);
    if ((b - a) * width < 3 && !discrete) clear();
    else if (discrete) {
      lo.value = min + Math.min(bins - 1, Math.floor(a * bins));
      hi.value = min + Math.min(bins - 1, Math.floor(b * bins));
    } else {
      lo.value = a === 0 ? '' : +(min + a * span).toFixed(3);
      hi.value = b === 1 ? '' : +(min + b * span).toFixed(3);
    }
    changed(true);
  }
  hist.onpointerdown = (e) => {
    if (e.button !== 0 || drag) return;
    const { left, width } = hist.getBoundingClientRect();
    drag = { id: e.pointerId, left, width, start: clamp((e.clientX - left) / width) };
    hist.setPointerCapture(e.pointerId);
  };
  hist.onpointermove = move;
  hist.onpointerup = (e) => {
    move(e);
    if (drag?.id === e.pointerId) drag = null;
  };
  hist.onlostpointercapture = () => {
    drag = null;
  };
  return {
    clear,
    save: () => [lo.value, hi.value],
    test() {
      const l = lo.value === '' ? -Infinity : +lo.value,
        h = hi.value === '' ? Infinity : +hi.value;
      const limited = isFinite(l) || isFinite(h);
      brush.hidden = !limited;
      const left = clamp((l - min) / (discrete ? bins : span || 1));
      const right = clamp((h - min + (discrete ? 1 : 0)) / (discrete ? bins : span || 1));
      brush.style.left = left * 100 + '%';
      brush.style.width = Math.max(0, right - left) * 100 + '%';
      return limited ? (i) => values[i] >= l && values[i] <= h : null;
    },
    update(active) {
      counts.fill(0);
      if (active) for (let i = 0; i < active.length; i++) counts[indices[active[i]]]++;
      for (let j = 0; j < bins; j++) {
        const n = active ? counts[j] : totals[j];
        bars[j].style.height = totals[j] ? (100 * n) / totals[j] + '%' : '0';
        bars[j].parentElement.title =
          (discrete ? min + j + ' · ' : '') + fmt(n) + ' / ' + fmt(totals[j]);
      }
    },
  };
}

function categories(values, body, state, changed) {
  const chosen = new Set(state);
  const size = values.reduce((m, v) => Math.max(m, v), 0) + 1;
  const totals = new Uint32Array(size),
    counts = new Uint32Array(size);
  for (const v of values) totals[v]++;
  const maximum = Math.max(...totals);
  const rows = [];
  for (let v = 0; v < size; v++) {
    if (!totals[v]) continue;
    const row = document.createElement('button');
    row.className = 'fs-bar-row';
    row.innerHTML = '<span></span><span><i></i></span><span></span>';
    row.firstChild.textContent = v;
    row.children[1].style.width = (100 * totals[v]) / maximum + '%';
    row.onclick = () => {
      if (!chosen.delete(v)) chosen.add(v);
      changed();
    };
    body.append(row);
    rows.push([v, row]);
  }
  return {
    clear: () => chosen.clear(),
    save: () => [...chosen],
    test: () => (chosen.size ? (i) => chosen.has(values[i]) : null),
    update(active) {
      counts.fill(0);
      if (active) for (let i = 0; i < active.length; i++) counts[values[active[i]]]++;
      for (const [v, row] of rows) {
        const n = active ? counts[v] : totals[v];
        row.setAttribute('aria-pressed', chosen.has(v));
        row.children[1].firstChild.style.width = (100 * n) / totals[v] + '%';
        row.lastChild.textContent = fmt(n) + ' / ' + fmt(totals[v]);
      }
    },
  };
}

export function createFilters(container, columns, state, onChange) {
  const fields = {};
  let frame;
  function changed(defer = false) {
    cancelAnimationFrame(frame);
    if (defer) frame = requestAnimationFrame(() => changed());
    else onChange();
  }
  container.replaceChildren();
  const order = [
    'Tanimoto',
    'LogP',
    'Molecular weight',
    'Number of rings',
    'HBA',
    'HBD',
    'TPSA',
    'Cluster size',
  ];
  for (const name of order) {
    if (!columns[name]) continue;
    const section = document.createElement('section');
    section.innerHTML =
      '<div class="row"><button aria-expanded="true"></button><button hidden>Reset</button></div><div></div>';
    const [title, reset] = section.querySelectorAll('button');
    title.textContent = labels[name] || name;
    const body = section.lastChild;
    title.onclick = () => {
      body.hidden = !body.hidden;
      title.setAttribute('aria-expanded', !body.hidden);
    };
    const field =
      name === 'Number of rings'
        ? categories(columns[name], body, state?.[name], changed)
        : histogram(name, columns[name], body, state?.[name], changed);
    reset.onclick = () => {
      field.clear();
      changed();
    };
    fields[name] = { ...field, reset };
    container.append(section);
  }
  const all = Object.values(fields);
  return {
    save: () => Object.fromEntries(Object.entries(fields).map(([key, f]) => [key, f.save()])),
    clear: () => {
      all.forEach((f) => f.clear());
      changed();
    },
    select(n) {
      const tests = [];
      for (const f of all) {
        const test = f.test();
        f.reset.hidden = !test;
        if (test) tests.push(test);
      }
      const result = tests.length ? [] : null;
      if (result) {
        outer: for (let i = 0; i < n; i++) {
          for (let j = 0; j < tests.length; ++j) if (!tests[j](i)) continue outer;
          result.push(i);
        }
      }
      container.classList.toggle('limited', !!result);
      for (const f of all) f.update(result);
      return result;
    },
  };
}
