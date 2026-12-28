"""Exercise the live TMAP2 atlas with real Chromium wheel, touch and mouse input."""

import argparse
from pathlib import Path
from time import perf_counter

from playwright.sync_api import sync_playwright


def check(browser, base, out, mobile):
    width, height = (390, 844) if mobile else (1280, 800)
    page = browser.new_page(
        viewport={"width": width, "height": height}, has_touch=mobile, is_mobile=mobile
    )
    page.set_default_timeout(45000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    cdp = page.context.new_cdp_session(page)

    def snap(name):
        page.mouse.move(32, 28)
        page.wait_for_timeout(480)
        page.screenshot(path=out / (("m-" if mobile else "") + name + ".png"))

    def touch(positions):
        for i, points in enumerate(positions):
            cdp.send(
                "Input.dispatchTouchEvent",
                {
                    "type": "touchStart" if i == 0 else "touchMove",
                    "touchPoints": [
                        {"id": j, "x": x, "y": y} for j, (x, y) in enumerate(points)
                    ],
                },
            )
            page.wait_for_timeout(40)
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})

    def level(key, rows):
        page.wait_for_selector(f'body[data-level="{key}"][data-rows="{rows}"]')
        page.wait_for_selector("#notice", state="hidden")

    def go(cid, n):
        start = perf_counter()
        page.fill("#jump input", str(cid))
        page.press("#jump input", "Enter")
        level(cid, n)
        print(cid, n, round(1000 * (perf_counter() - start)), "ms", flush=True)

    def close(panel):
        page.click("#panel-" + panel + " .panel-close")
        page.wait_for_timeout(350)

    page.goto(base)
    level("world", 92461)
    snap("world")
    page.evaluate("window.originalCanvas=document.querySelector('#canvas')")
    go(41539, 199134)
    snap("detail")
    mid = width / 2
    if mobile:
        touch(
            [[(mid - r, height / 2), (mid + r, height / 2)] for r in (140, 100, 78, 57)]
        )
    else:
        page.mouse.move(mid, height / 2)
        page.mouse.wheel(0, 980)
    level("world", 92461)
    page.wait_for_selector(".tile canvas")
    page.wait_for_timeout(850)
    snap("around")
    if mobile:
        touch(
            [[(mid - r, height / 2), (mid + r, height / 2)] for r in (57, 78, 100, 140)]
        )
    else:
        page.mouse.move(mid, height / 2)
        page.mouse.wheel(0, -980)
    level(41539, 199134)
    page.click("#tb-filter")
    page.wait_for_timeout(340)
    hist = page.locator('.fs-histogram[data-col="LogP (approx.)"]')
    hist.evaluate("el=>el.scrollIntoView({block:'center'})")
    box = hist.bounding_box()
    a, b = [box["x"] + box["width"] * v for v in (0.28, 0.62)]
    y = box["y"] + 35
    if mobile:
        touch([[(x, y)] for x in (a, (a + b) / 2, b)])
    else:
        page.mouse.move(a, y)
        page.mouse.down()
        page.mouse.move(b, y, steps=10)
        page.mouse.up()
    page.wait_for_selector("#tb-clear.visible", timeout=5000)
    print("Filter", page.inner_text("#tb-count"), flush=True)
    snap("filter")
    close("explore")
    page.click("#tb-clear")
    page.click("#tb-edges")
    page.click("#tb-edges")
    page.click("#tb-theme")
    page.click("#tb-theme")
    if not mobile:
        page.mouse.move(670, 415)
        page.mouse.wheel(0, -1400)
        page.wait_for_timeout(400)
    for j in range(15):
        x0, y0 = round(mid) + j * 5, height / 2
        if mobile:
            page.touchscreen.tap(x0, y0)
        else:
            page.mouse.move(x0, y0)
            page.wait_for_timeout(80)
            page.mouse.click(x0, y0)
        if page.locator("#copy-smiles").count():
            break
    mol = page.locator("#copy-smiles").get_attribute("data-value", timeout=2500)
    snap("molecule")
    page.click("#card-close")
    page.click("#tb-search")
    page.fill("#search-input", mol)
    page.click("#search-btn")
    page.wait_for_selector("#search-results:text('match(es) found')", timeout=3500)
    snap("search")
    close("search")
    page.click("#world")
    level("world", 92461)
    if not mobile:
        go(332, 98541)
        go(371, 229732)
        go(8210, 65871)
        go(9547, 2577108)
        page.click("#tb-filter")
        page.locator(".fs-bar-row").first.click()
        page.wait_for_selector("#tb-clear.visible")
        snap("largest")
        close("explore")
        go(41539, 199134)
    assert page.evaluate("originalCanvas===document.querySelector('#canvas')")
    assert not errors, errors
    page.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--url", default="http://127.0.0.1:8862/")
    cli.add_argument(
        "--out", type=Path, default=Path.home() / ".cache/chelombus/screens/atlas"
    )
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path="/usr/bin/chromium", args=["--enable-unsafe-swiftshader"]
        )
        for mobile in [False, True]:
            check(browser, args.url, args.out, mobile)
        browser.close()
