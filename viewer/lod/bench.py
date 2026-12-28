"""Run against a fresh local server. All timings are in the page's clock."""

import argparse
import gzip
import json
import math
import statistics
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
READY = """async () => {
  while (!window.pilot?.ready) await new Promise(requestAnimationFrame);
  await new Promise(requestAnimationFrame);
  return performance.now()
}"""
JUMP = (
    """async id => {
  const l=pilot.leaves.get(id);
  const t=performance.now();
  pilot.move(l.x,l.y,1/l.side);
  return await ("""
    + READY
    + """)() - t;
}"""
)
TRAVEL = (
    """async steps => {
  const {x,y,side}=pilot.leaves.get(0);
  const frame=()=>new Promise(requestAnimationFrame);
  const stamps=[await frame()];
  let incomplete=0;
  for(let i=1;i<=steps;i++) {
    const t=i/steps, z=(1/side)**((1-Math.cos(2*Math.PI*t))/2);
    pilot.move(x+(.5-x)/z+Math.sin(t*8*Math.PI)*.18/z,y+(.5-y)/z,z);
    stamps.push(await frame());
    if(!pilot.complete) incomplete++;
  }
  const end=await ("""
    + READY
    + """)();
  return {incomplete, intervals:stamps.slice(1).map((s,i)=>s-stamps[i]),
          tail:end-stamps.at(-1)};
}"""
)


def sample_memory(server, browser, results, done):
    """Sample Linux RSS. Shared pages count once per process."""
    while not done.is_set():
        tree = {browser}
        stack = [browser]
        while stack:
            pid = stack.pop()
            for f in Path(f"/proc/{pid}/task").glob("*/children"):
                try:
                    children = set(map(int, f.read_text().split())) - tree
                    tree.update(children)
                    stack.extend(children)
                except OSError:
                    pass

        def rss(pid):
            try:
                return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * 4096
            except OSError:
                return 0

        results.append((rss(server), sum(map(rss, tree))))
        done.wait(0.15)


def summary(values):
    return {
        "n": len(values),
        "p50": round(statistics.median(values), 2),
        "p95": round(sorted(values)[math.ceil(len(values) * 0.95) - 1], 2),
    }


def benchmark(engine, server, args):
    browser = engine.chromium.launch(executable_path=args.chromium, headless=True)
    info = browser.new_browser_cdp_session().send("SystemInfo.getProcessInfo")
    pid = next(p["id"] for p in info["processInfo"] if p["type"] == "browser")
    page = browser.new_page(
        viewport={"width": 1400, "height": 900}, device_scale_factor=1
    )
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("requestfailed", lambda req: errors.append(req.url))
    cdp = page.context.new_cdp_session(page)
    cdp.send("Network.enable")
    cdp.send("Network.setCacheDisabled", {"cacheDisabled": True})
    samples = []
    done = threading.Event()
    threading.Thread(
        target=sample_memory, args=(server.pid, pid, samples, done), daemon=True
    ).start()
    time.sleep(0.3)
    results = {
        "chromium": browser.version,
        "blankRSS": samples[-1],
        "runs": {},
        "load": Path("/proc/loadavg").read_text().strip(),
    }
    raw = {}
    url = f"http://127.0.0.1:{args.port}"

    def snap():
        state = page.evaluate("pilot.stats")
        assert state["error"] == "null", state
        return state

    def report(name, values, before=None, **kwargs):
        state = snap()
        raw[name] = values
        result = results["runs"][name] = dict(**summary(values), **kwargs)
        for key in ("requests", "transferred"):
            result[key] = state[key] - (before or {}).get(key, 0)
        result["cacheBytes"] = state["bytes"]
        result["heap"] = cdp.send("Runtime.getHeapUsage")
        print(name, result, flush=True)

    times = []
    for _ in range(15):
        page.goto(url)
        page.wait_for_function("window.pilot?.initial", timeout=10000)
        # Capture the timestamp recorded by the first animation frame after draw,
        # independent of polling or transport between Playwright and Chromium.
        times.append(page.evaluate("pilot.initial"))
    report("navigation", times)
    results["renderer"] = snap()["gpu"]
    results["initialPayload"] = page.evaluate("""() => {
        const all = [...performance.getEntriesByType('navigation'), ...performance.getEntriesByType('resource')];
        return all.map(r=>[r.name,r.encodedBodySize,r.transferSize]);
    }""")

    def travel(name):
        page.evaluate("pilot.move(.5,.5,1)")
        page.wait_for_function("pilot.ready")
        before = snap()
        run = page.evaluate(TRAVEL, 240)
        values = run["intervals"]
        report(
            name,
            values,
            before,
            fps=round(1000 / statistics.mean(values), 2),
            incomplete=run["incomplete"],
            tail=round(run["tail"], 2),
        )

    travel("travel")
    travel("replay")
    page.click("#go")
    page.wait_for_function("pilot.ready")
    assert snap()["zoom"] > 80
    page.screenshot(path="/tmp/chel-lod.png")
    # Click the first member using its packed coordinates. Check the exact
    # ID against the label shard, including digits beyond JS integer precision.
    data = Path(args.data)
    _, cx, cy, side = struct.unpack_from("<4f", (data / "leaves.bin").read_bytes())
    px, py = struct.unpack_from("<2f", (data / "l0.bin").read_bytes(), 8)
    page.mouse.click(
        700 + (px - cx) * 798 * 0.94 / side, 459 + (py - cy) * 798 * 0.94 / side
    )
    page.wait_for_selector("article", timeout=4000)
    results["picked"] = page.locator("article").inner_text().splitlines()[:2]
    with gzip.open(data / "l0.json.gz") as f:
        assert results["picked"][1] == "ID " + json.load(f)[0][0]
    page.click("#home")
    page.wait_for_function("pilot.ready")
    for name in ("new", "repeat"):
        before = snap()
        report(name, [page.evaluate(JUMP, i) for i in range(1, 31)], before)
    cdp.send(
        "Network.emulateNetworkConditions",
        {
            "offline": False,
            "latency": 50,
            "downloadThroughput": 2500000,
            "uploadThroughput": 2500000,
        },
    )
    times = []
    for _ in range(15):
        page.goto(url)
        page.wait_for_function("window.pilot?.initial", timeout=10000)
        times.append(page.evaluate("pilot.initial"))
    report("wanNavigation", times)
    travel("wanTravel")
    travel("wanReplay")
    for name in ("wanNew", "wanRepeat"):
        before = snap()
        report(name, [page.evaluate(JUMP, i) for i in range(100, 130)], before)
    cdp.send(
        "Network.emulateNetworkConditions",
        {
            "offline": False,
            "latency": 0,
            "downloadThroughput": -1,
            "uploadThroughput": -1,
        },
    )
    before = snap()
    report("sweep", [page.evaluate(JUMP, i) for i in range(200, 500)], before)
    assert snap()["bytes"] <= 16 * 1024 * 1024
    done.set()
    results["peakRSS"] = [max(t) for t in zip(*samples)]
    results["errors"] = errors
    print(json.dumps({k: v for k, v in results.items() if k != "runs"}, indent=2))
    results["rawMs"] = raw
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    browser.close()
    assert not errors, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chromium", default="/usr/bin/chromium")
    parser.add_argument("--port", type=int, default=8863)
    parser.add_argument("--data", default="/tmp/chel-lod-data")
    parser.add_argument(
        "--output", type=Path, default=Path("/tmp/chel-lod-results.json")
    )
    args = parser.parse_args()
    proc = subprocess.Popen(
        [
            sys.executable,
            HERE / "serve.py",
            "--port",
            str(args.port),
            "--data",
            args.data,
        ],
        stdout=subprocess.PIPE,
    )
    try:
        assert proc.stdout.readline()
        with sync_playwright() as engine:
            benchmark(engine, proc, args)
    finally:
        proc.terminate()
        proc.wait()
