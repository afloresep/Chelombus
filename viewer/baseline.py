"""Run 'npm ci' in viewer, then python baseline.py with Playwright, numpy and psutil."""

import argparse
import base64
import gzip
import hashlib
import json
import math
import re
import statistics
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path

import numpy as np
import psutil
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
SITE = Path("/mnt/10tb_hdd/enamine_1b/site")
VIEWPORT = {"width": 1280, "height": 800}
ROOT = "representatives_TMAP.html"
STRESS = "grid_200k.html"
# jsDelivr serves the already minified npm UMD file with this comment prepended.
BANNER = b"""/**
 * Skipped minification because the original files appears to be already minified.
 * Original file: /npm/fflate@0.8.2/umd/index.js
 *
 * Do NOT use SRI with dynamically generated files! More information: https://www.jsdelivr.com/using-sri-with-dynamic-files
 */
"""
SCRIPTS = {
    "https://cdn.jsdelivr.net/npm/fflate@0.8.2/umd/index.min.js": (
        BANNER + (HERE / "node_modules/fflate/umd/index.js").read_bytes(),
        "66e3d64638daf33ac5fa53bcd27a8a272c6388249a59aec5bd70c7ca3b511a3d",
    ),
    "https://unpkg.com/smiles-drawer@2.1.7/dist/smiles-drawer.min.js": (
        (HERE / "node_modules/smiles-drawer/dist/smiles-drawer.min.js").read_bytes(),
        "955285fac52a7017b3c3658e2cb84bef7f1f76732f3f7cd565d1bb0903232dc2",
    ),
}


def metadata(html):
    return json.loads(re.search(rb"const metadata = (.*);", html)[1])


def grid(site):
    """Only replace data in a separate in-memory stress fixture, keeping TMAP2 JS intact."""
    coords, edges = [], []
    labels = {"SMILES": [], "ID": []}
    n = 0
    for i in range(100):
        html = (site / f"cluster_{i}.html").read_bytes()
        meta = metadata(html)

        def unpack(prefix, html=html):
            raw = html.split(prefix, 1)[1].split(b'"', 1)[0]
            return gzip.decompress(base64.b64decode(raw))

        assert meta["coordDtype"] == "uint16" and meta["nPoints"] == 2000
        xy = np.frombuffer(unpack(b'coordsRaw = Uint8Array.from(atob("'), "<u2")
        offset = np.array([i % 10, i // 10], dtype=np.uint32) * 65536
        coords.append(((xy.reshape(2000, 2) + offset) // 10).astype("<u2"))
        links = np.frombuffer(unpack(b'edgeRaw = Uint8Array.from(atob("'), "<u4")
        assert links.max() < 2000
        edges.append(links.reshape(2, meta["nEdges"]) + n)
        n += 2000
        for name, values in labels.items():
            values.extend(json.loads(unpack(f'"{name}": "'.encode())))
            assert len(values) == n

    def encode(data):
        return base64.b64encode(gzip.compress(data, compresslevel=6, mtime=0))

    template = (site / "cluster_0.html").read_bytes()
    links = np.concatenate(edges, axis=1)
    meta = metadata(template)
    meta.update(title="Enamine 10x10 stress grid", nPoints=n, nEdges=links.shape[1])
    fields = {
        b"const metadata = ": json.dumps(meta, separators=(",", ":")).encode(),
        b'const coordsRaw = Uint8Array.from(atob("': encode(
            np.concatenate(coords).tobytes()
        ),
        b'  const edgeRaw = Uint8Array.from(atob("': encode(links.tobytes()),
    }
    for name, values in labels.items():
        fields[f'  "{name}": "'.encode()] = encode(
            json.dumps(values, separators=(",", ":")).encode()
        )
    for prefix, value in fields.items():
        end = b";" if prefix.endswith(b"= ") else b'"'
        start = template.index(prefix) + len(prefix)
        template = template[:start] + value + template[template.index(end, start) :]
    return template


# Observe the original UI without replacing any TMAP2 functions.
OBSERVE = """() => {
  const observer = new MutationObserver(() => {
    if (!window.drawMs && document.querySelector('#progress-text')?.textContent === 'Complete!')
      window.drawMs = performance.now();
    if (document.querySelector('#loading.hidden')) {
      observer.disconnect();
      requestAnimationFrame(() => window.readyMs = performance.now());
    }
  });
  observer.observe(document, {subtree:true, childList:true, attributes:true, attributeFilter:['class']});
}"""
START = """() => {
  const gl = document.querySelector('canvas:not(#canvas)').getContext('webgl');
  const program = gl.getParameter(gl.CURRENT_PROGRAM);
  const loc = gl.getUniformLocation(program, 'u_scale');
  window.scaleY = () => gl.getUniform(program, loc)[1];
  window.frames = [];
  window.wheels = 0;
  const tick = t => {
    frames.push(t);
    window.raf = requestAnimationFrame(tick);
  };
  document.querySelector('#canvas').addEventListener('wheel', e => {
    if (e.isTrusted && !window.wheels++) requestAnimationFrame(tick);
  }, {passive:true, capture:true});
  return {gpu: gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL),
          draw_ms: drawMs, ready_ms: readyMs, scale: scaleY()};
}"""


def sample(browser, cdp, url):
    page = browser.new_page(viewport=VIEWPORT, device_scale_factor=1)
    scripts, errors = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("requestfailed", lambda req: errors.append(req.url))

    def intercept(route):
        scripts.append(route.request.url)
        route.fulfill(
            body=SCRIPTS[route.request.url][0], content_type="application/javascript"
        )

    page.route("https://**/*", intercept)
    page.add_init_script(f"({OBSERVE})()")
    page.goto(url)
    page.wait_for_function("window.readyMs > 0")
    info = page.evaluate(START)
    assert sorted(scripts) == sorted(SCRIPTS) and not errors, (scripts, errors)
    # A fresh single tab plus Chromium's spare renderer. Exclude the spare.
    pids = [
        p["id"]
        for p in cdp.send("SystemInfo.getProcessInfo")["processInfo"]
        if p["type"] == "renderer"
    ]
    pss = max(psutil.Process(pid).memory_full_info().pss for pid in pids)
    page.mouse.move(640, 400)
    for _ in range(30):
        page.mouse.wheel(0, -60)
    zoom = page.evaluate("scaleY()") / info.pop("scale")
    for _ in range(30):
        page.mouse.wheel(0, 60)
    stamps, wheels, end = page.evaluate("""async () => {
      await new Promise(requestAnimationFrame);
      cancelAnimationFrame(raf);
      return [frames, wheels, scaleY()];
    }""")
    assert zoom > 2 and end < zoom and wheels > 0 and not errors, (
        zoom,
        end,
        wheels,
        errors,
    )
    page.close()
    return dict(
        info,
        renderer_pss_bytes=pss,
        zoom_factor=round(zoom, 2),
        wheels=wheels,
        frames=len(stamps),
        zoom_ms=round(stamps[-1] - stamps[0], 2),
        fps=round(1000 * (len(stamps) - 1) / (stamps[-1] - stamps[0]), 2),
    )


def summarize(values):
    return {
        "p50": round(statistics.median(values), 2),
        "p95": sorted(values)[math.ceil(len(values) * 0.95) - 1],
    }


def run(site, runs):
    for data, digest in SCRIPTS.values():
        assert hashlib.sha256(data).hexdigest() == digest
    clusters = [f"cluster_{i}.html" for i in range(runs)]
    pages = {name: (site / name).read_bytes() for name in [ROOT, *clusters]}
    pages[STRESS] = grid(site)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            data = pages.get(self.path[1:])
            self.send_response(200 if data else 404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data or b"")))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if data:
                self.wfile.write(data)

        def log_message(self, *args):
            pass

    results = {
        "site": str(site),
        "viewport": VIEWPORT,
        "runs_per_case": runs,
        "versions": {name: version(name) for name in ("playwright", "psutil", "numpy")},
        "scripts": {
            url: {"bytes": len(data), "sha256": digest}
            for url, (data, digest) in SCRIPTS.items()
        },
        "method": {
            "setup": "Headless /usr/bin/chromium --enable-unsafe-swiftshader, DPR 1. One discarded root warmup. Fresh context per page, interleaved cases.",
            "bytes": "Loopback HTTP, in-memory uncompressed HTML plus two intercepted npm JS bodies (CDN SHA-256 checked). No headers, cache or WAN latency.",
            "draw_ms": "Navigation start to MutationObserver delivery for TMAP2 Complete! after applyColor and redrawEdges. Notification can lag the start of the 200 ms timer.",
            "ready_ms": "Navigation start to first rAF after #loading.hidden. Includes original 200 ms delay.",
            "renderer_pss_bytes": "Largest renderer PSS via psutil after ready, before zoom, one tab. Excludes GPU, browser and spare.",
            "fps": "rAF intervals per second from first trusted wheel to frame following 30 x -60 then 30 x +60 Playwright mouse.wheel at canvas center. Edge u_scale verifies zoom.",
            "stress": "In-memory fixture only. Cluster 0 template with 100 real clusters (0..99) tiled 10x10, unchanged IDs, SMILES and within-cluster edges. No added links.",
            "percentiles": "Median and nearest-rank p95 over runs, each page weighted equally.",
        },
        "cases": {},
    }
    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
        sync_playwright() as pw,
    ):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}/"
        browser = pw.chromium.launch(
            executable_path="/usr/bin/chromium",
            headless=True,
            args=["--enable-unsafe-swiftshader"],
        )
        cdp = browser.new_browser_cdp_session()
        results["chromium"] = browser.version
        results["gpu"] = sample(browser, cdp, base + ROOT)["gpu"]
        print(results["gpu"], flush=True)
        for cluster in clusters:
            for case, name in [
                ("root", ROOT),
                ("clusters", cluster),
                ("stress", STRESS),
            ]:
                row = sample(browser, cdp, base + name)
                assert row.pop("gpu") == results["gpu"]
                meta = metadata(pages[name])
                row.update(
                    page=name,
                    points=meta["nPoints"],
                    edges=meta["nEdges"],
                    html_bytes=len(pages[name]),
                    bytes=len(pages[name])
                    + sum(len(body) for body, _ in SCRIPTS.values()),
                )
                for key in ("draw_ms", "ready_ms"):
                    row[key] = round(row[key], 2)
                results["cases"].setdefault(case, {"samples": []})["samples"].append(
                    row
                )
                print(name, row["ready_ms"], row["fps"], flush=True)
        browser.close()
        server.shutdown()
    for case in results["cases"].values():
        case["summary"] = {
            key: summarize([row[key] for row in case["samples"]])
            for key in (
                "points",
                "edges",
                "html_bytes",
                "bytes",
                "draw_ms",
                "ready_ms",
                "renderer_pss_bytes",
                "fps",
            )
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=SITE)
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()
    output = run(args.site, args.runs)
    (HERE / "baseline.json").write_text(json.dumps(output, indent=2) + "\n")
