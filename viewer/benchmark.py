"""From repo root after npm ci --prefix viewer:
    /tmp/syndream-tmap2-preview-env/bin/python viewer/benchmark.py
Requires Linux, Chromium, Playwright, psutil and the prepared Enamine cache.
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import signal
import statistics
import struct
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import psutil
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache/chelombus/enamine"
PYTHON = Path.home() / "miniforge3/envs/tmap2/bin/python"
VIEWPORT = {"width": 1280, "height": 800}
PORT = 8837
BASE = f"http://127.0.0.1:{PORT}"


@contextmanager
def server(cache):
    with tempfile.TemporaryDirectory(prefix="chelombus-bench-") as tmp:
        for name in ("index.json", "overview.bin.gz", "pq.npz"):
            shutil.copy2(cache / name, tmp)
        # Keep all runs on the same checkout contents during concurrent edits.
        snapshot = Path(tmp) / "viewer"
        shutil.copytree(HERE / "static", snapshot / "static")
        for name in ("server.py", "layouts.py", "neighbors.py"):
            shutil.copy2(HERE / name, snapshot / name)
        (snapshot / "node_modules").symlink_to(HERE / "node_modules")
        hashes = {
            str(path.relative_to(snapshot)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sorted(snapshot.rglob("*"))
            if path.is_file()
        }
        proc = subprocess.Popen(
            [PYTHON, "-B", "-m", "viewer.server", tmp, "--port", str(PORT)],
            cwd=tmp,
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            if proc.stdout.readline().strip() != BASE:
                raise RuntimeError("Benchmark server failed to start")
            yield psutil.Process(proc.pid), hashes
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


# Observe the SPA's own completion signals and the WebGL tree camera.
INIT = """
window.bench = {};
const b = window.bench;
for (const glType of [WebGLRenderingContext, WebGL2RenderingContext]) {
  const original = glType.prototype.getUniformLocation;
  glType.prototype.getUniformLocation = function(program, name) {
    const loc = original.call(this, program, name);
    if (name === 'view' && loc) {
      b.scale = () => this.getUniform(program, loc)[0];
      b.gpu = this.getParameter(this.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL);
    }
    return loc;
  };
}
document.addEventListener('click', e => {
  if (e.isTrusted && e.target.closest('#open, #whole')) b.start = performance.now();
}, true);
new MutationObserver(() => {
  const state = document.body.dataset;
  if (!b.ready && state.ready === 'true') b.ready = performance.now();
  if (b.start && state.cluster === b.target && state.page === (b.full ? 'all' : '0')) {
    const start = b.start;
    b.start = null;
    b.cluster = performance.now() - start;
    requestAnimationFrame(() => requestAnimationFrame(() => b.painted = performance.now() - start));
  }
}).observe(document, {subtree:true, attributes:true, attributeFilter:['data-ready','data-cluster']});
"""


def zoom(page):
    start = page.evaluate("""() => {
      const b = bench;
      b.wheels = 0;
      b.frames = [];
      const tick = t => { b.frames.push(t); b.raf = requestAnimationFrame(tick); };
      document.querySelector('#map').addEventListener('wheel', e => {
        if (e.isTrusted && !b.wheels++) requestAnimationFrame(tick);
      }, {passive:true, capture:true, signal:(b.controller = new AbortController()).signal});
      return b.scale();
    }""")
    page.mouse.move(640, 400)
    for _ in range(30):
        page.mouse.wheel(0, -50)
    peak = page.evaluate("bench.scale()") / start
    for _ in range(30):
        page.mouse.wheel(0, 50)
    stamps, wheels, end = page.evaluate("""async () => {
      await new Promise(requestAnimationFrame);
      cancelAnimationFrame(bench.raf);
      bench.controller.abort();
      return [bench.frames, bench.wheels, bench.scale()];
    }""")
    assert 2 < peak < 12 and abs(end / start - 1) < 0.15 and wheels > 0, (
        peak,
        end / start,
        wheels,
    )
    elapsed = stamps[-1] - stamps[0]
    return {
        "zoom_factor": round(peak, 2),
        "wheels": wheels,
        "frames": len(stamps),
        "zoom_ms": round(elapsed, 2),
        "fps": round(1000 * (len(stamps) - 1) / elapsed, 2),
    }


def memory(cdp, process):
    renderers = [
        p["id"]
        for p in cdp.send("SystemInfo.getProcessInfo")["processInfo"]
        if p["type"] == "renderer"
    ]
    children = process.children(recursive=True)
    return {
        "renderer_pss_bytes": max(
            psutil.Process(pid).memory_full_info().pss for pid in renderers
        ),
        "server_pss_bytes": sum(p.memory_full_info().pss for p in [process, *children]),
        "server_processes": 1 + len(children),
    }


def jump(page, cid, cache, full_size=None):
    page.locator("#query").fill(str(cid))
    page.locator("#query").press("Enter")
    page.wait_for_function(
        "cid => document.querySelector('#name').textContent === 'Cluster ' + cid",
        arg=cid,
    )
    page.locator("#open").wait_for()
    # Allow the 380 ms camera focus animation to finish before opening.
    page.wait_for_timeout(450)
    page.evaluate("cid => {bench.target = String(cid); bench.painted = null}", cid)
    page.evaluate("full => bench.full = full", bool(full_size))
    url = f"{BASE}/api/cluster/{cid}" if full_size else f"{BASE}/api/page/{cid}/0"
    with page.expect_response(url, timeout=180000) as pending:
        page.locator("#whole" if full_size else "#open").click()
    page.wait_for_function("bench.painted > 0", timeout=180000)
    response = pending.value
    assert response.ok and response.headers["x-layout-cache"] == cache
    data = response.json()
    n = full_size or 2000
    assert data["cid"] == cid and data["page"] == 0 and len(data["ids"]) == n
    assert len(data["x"]) == len(data["y"]) == n
    assert page.locator("#matches").text_content() == f"{n:,} shown"
    timing = page.evaluate(
        """url => {
      const r = performance.getEntriesByName(url).at(-1);
      return [bench.cluster, bench.painted, r.duration, r.encodedBodySize];
    }""",
        url,
    )
    assert timing[-1] == int(response.headers["content-length"])
    return {
        "cluster": cid,
        "cache": cache,
        "points": len(data["ids"]),
        "edges": len(data["edges"]),
        "cluster_ms": round(timing[0], 2),
        "jump_ms": round(timing[1], 2),
        "http_ms": round(timing[2], 2),
        "bytes": timing[3],
    }


def overview(page):
    page.add_init_script(INIT)
    page.goto(BASE)
    page.wait_for_function("bench.ready > 0")
    return page.evaluate("""() => {
      const entries = [...performance.getEntriesByType('navigation'), ...performance.getEntriesByType('resource')]
        .filter(e => e.name.startsWith(location.origin + '/'));
      return {ready_ms:bench.ready, gpu:bench.gpu,
              bytes:entries.reduce((n,e) => n + e.encodedBodySize, 0),
              overview_http_ms:entries.find(e => e.name.endsWith('/api/overview')).duration};
    }""")


def summarize(values):
    return {
        "p50": round(statistics.median(values), 2),
        "p95": sorted(values)[math.ceil(len(values) * 0.95) - 1],
    }


def run(cache, runs):
    index = json.loads((cache / "index.json").read_text())
    reps = {int(r["cluster_id"]): r["smiles"] for r in index["representatives"]}
    with gzip.open(cache / "overview.bin.gz") as f:
        points, edges = struct.unpack("<II", f.read(8))
    results = {
        "site": index["root"],
        "viewport": VIEWPORT,
        "runs_per_case": runs,
        "versions": {name: version(name) for name in ("playwright", "psutil")},
        "logical_cpus": psutil.cpu_count(),
        "started": datetime.now().astimezone().isoformat(),
        "method": {
            "setup": "Headless /usr/bin/chromium --enable-unsafe-swiftshader, DPR 1, loopback. Snapshot of checkout at launch. One discarded overview warmup. One fresh context per cluster, one tab. Ascending cluster IDs from 0. Sequential overview, miss, #home, hit and POST search.",
            "ready_ms": "Navigation start to MutationObserver for body[data-ready=true].",
            "cluster_ms": "Select cluster number in #query with Enter, allow focus to finish. Trusted #open click (capture) to MutationObserver for the requested body[data-cluster] and page 0.",
            "jump_ms": "Same click through two requestAnimationFrame callbacks after data-cluster. Validated 2,000 displayed points. Excludes representative selection.",
            "full": "One miss and one hit per full cluster, click #whole to data-page=all plus two rAF. Includes zoom and PSS as above.",
            "cache": "Temporary copy of index.json, overview.bin.gz, pq.npz. Verify X-Layout-Cache miss then hit on same page. First miss includes worker startup. OS and disk caches uncontrolled.",
            "bytes": "Resource Timing encodedBodySize, excluding headers. Fresh navigation plus HTTP resources for root, gzip page response only for jumps.",
            "http_ms": "Resource Timing duration for page GET (overview_http_ms for overview payload). Search is a separate browser POST /api/search with that cluster's representative, through JSON parsing.",
            "pss": "psutil PSS after ready or jump, before zoom. Largest Chromium renderer (excludes spare, GPU and browser). Server plus all descendants including workers and resource tracker. Snapshots, not peaks.",
            "fps": "rAF intervals/s from first trusted wheel through next frame after 30 x -50 then 30 x +50 mouse.wheel at (640,400). Tree view uniform checks zoom below 12x and return. Measured on overview and hit.",
            "load": "Host CPU busy percent per complete iteration including benchmark, Linux load averages (1, 5, 15 min) and concurrent build_dataset.py processes at iteration end.",
            "percentiles": "Median and nearest-rank p95 across runs.",
        },
        "load": [],
        "cases": {key: {"samples": []} for key in ("root", "cold", "warm", "search")},
    }
    with server(cache) as (process, hashes), sync_playwright() as pw:
        results["checkout_sha256"] = hashes
        browser = pw.chromium.launch(
            executable_path="/usr/bin/chromium",
            headless=True,
            args=["--enable-unsafe-swiftshader"],
        )
        cdp = browser.new_browser_cdp_session()
        results["chromium"] = browser.version
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=1)
        results["gpu"] = overview(page)["gpu"]
        page.close()
        psutil.cpu_percent()
        for cid in range(runs):
            page = browser.new_page(viewport=VIEWPORT, device_scale_factor=1)
            errors = []
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            page.on("requestfailed", lambda req, errors=errors: errors.append(req.url))
            root = overview(page)
            assert root.pop("gpu") == results["gpu"]
            root.update(points=points, edges=edges, **memory(cdp, process))
            root.update(zoom(page))
            cold = jump(page, cid, "miss")
            cold.update(memory(cdp, process))
            page.locator("#home").click()
            page.wait_for_function("document.body.dataset.cluster === ''")
            warm = jump(page, cid, "hit")
            warm.update(memory(cdp, process))
            warm.update(zoom(page))
            search = page.evaluate(
                """async smiles => {
              const t = performance.now();
              const r = await fetch('/api/search', {method:'POST', body:smiles});
              const data = await r.json();
              if (!r.ok || !Number.isInteger(data.index)) throw Error(JSON.stringify(data));
              return {http_ms:performance.now()-t, exact:data.position != null};
            }""",
                reps[cid],
            )
            search["cluster"] = cid
            assert not errors, errors
            page.close()
            for key, row in {
                "root": root,
                "cold": cold,
                "warm": warm,
                "search": search,
            }.items():
                results["cases"][key]["samples"].append(
                    {
                        k: round(v, 2) if isinstance(v, float) else v
                        for k, v in row.items()
                    }
                )
            results["load"].append(
                {
                    "cpu_percent": psutil.cpu_percent(),
                    "loadavg": [round(x, 2) for x in os.getloadavg()],
                    "build_processes": sum(
                        "build_dataset.py" in (p.info["cmdline"] or [])
                        for p in psutil.process_iter(["cmdline"])
                    ),
                }
            )
            print(
                cid,
                root["ready_ms"],
                cold["jump_ms"],
                warm["jump_ms"],
                root["fps"],
                warm["fps"],
                flush=True,
            )
        # Single cold and warm trials at the median and maximum population.
        results["full"] = []
        for cid in [27664, 5564]:
            page = browser.new_page(viewport=VIEWPORT)
            overview(page)
            for mode in ["miss", "hit"]:
                row = jump(page, cid, mode, index["sizes"][str(cid)])
                row.update(memory(cdp, process))
                row.update(zoom(page))
                results["full"].append(row)
                print("full", row, flush=True)
                page.locator("#home").click()
                page.wait_for_function("document.body.dataset.cluster === ''")
            page.close()
        browser.close()
    results["finished"] = datetime.now().astimezone().isoformat()
    for case in results["cases"].values():
        case["summary"] = {
            key: summarize([row[key] for row in case["samples"]])
            for key, value in case["samples"][0].items()
            if type(value) in (float, int) and key != "cluster"
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--runs", type=int, default=12)
    args = parser.parse_args()
    output = run(args.cache, args.runs)
    (HERE / "results.json").write_text(json.dumps(output, indent=2) + "\n")
