"""Exercise the Enamine demo in headless Chromium and write desktop and phone screenshots."""

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright


def capture(browser, base, out, mobile):
    size = (390, 844) if mobile else (1280, 800)
    page = browser.new_page(
        viewport=dict(zip(("width", "height"), size)),
        has_touch=mobile,
        is_mobile=mobile,
    )
    page.set_default_timeout(180_000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))

    def snap(name):
        page.mouse.move(2, 2)
        page.wait_for_timeout(700)
        page.screenshot(path=out / (("m-" if mobile else "") + name + ".png"))

    def search(text):
        page.fill("#query", text)
        page.press("#query", "Enter")

    page.goto(base)
    page.wait_for_selector("body[data-ready]")
    snap("global")
    search("5564")
    page.wait_for_selector("#open")
    snap("zoom")
    page.click("#open")
    page.wait_for_selector('body[data-cluster="5564"]')
    snap("cluster")
    page.click("#all")
    page.wait_for_selector('body[data-page="all"]')
    page.check("#rescale")
    snap("full")
    page.click("#filters")
    # Exercise the TMAP2-style brush with real input before testing exact bounds.
    hist = page.locator(".fs-histogram").first.bounding_box()
    y = hist["y"] + hist["height"] / 2
    x1, x2 = [hist["x"] + hist["width"] * f for f in (0.27, 0.62)]
    if mobile:
        session = page.context.new_cdp_session(page)
        for kind, x in (("touchStart", x1), ("touchMove", x2), ("touchEnd", None)):
            session.send("Input.dispatchTouchEvent", {
                "type": kind, "touchPoints": [] if x is None else [{"x": x, "y": y}],
            })
        session.detach()
    else:
        page.mouse.move(x1, y)
        page.mouse.down()
        page.mouse.move(x2, y, steps=20)
        page.mouse.up()
    page.wait_for_function('document.querySelector("#badge").hidden === false', timeout=4000)
    assert page.input_value('[aria-label="LogP Min"]')
    assert page.input_value('[aria-label="LogP Max"]')
    assert not page.inner_text("#matches").startswith(("0 /", "90,630 /"))
    snap("brush")
    page.click("#clear")
    page.fill('[aria-label="LogP Max"]', "3")
    assert page.inner_text("#matches") == "56,681 / 90,630"
    page.locator(".fs-bar-row").first.click()
    assert page.inner_text("#matches") == "55,088 / 90,630"
    page.locator(".fs-bar-row").first.click()
    page.locator("#panel").evaluate("el => el.scrollTop=0")
    snap("filters")
    with page.expect_download() as download:
        page.click("#export")
    assert len(download.value.path().read_text().splitlines()) == 56681
    page.click("#clear")
    page.click(".close")
    page.click("#home")
    page.wait_for_selector('body[data-cluster=""]')
    search("CCSCCNC(=O)c1ccc(C2CCOC2)s1")
    page.wait_for_selector('body[data-cluster="0"][data-page="1"]')
    page.wait_for_selector("#status", state="hidden")
    assert page.inner_text("#name") == "12973593822745944740"
    snap("match")
    page.click("#similar")
    page.wait_for_selector("#neighborhood")
    snap("neighbors")
    assert "Tanimoto 1.000" in page.inner_text("#description")
    page.click(".close")
    page.click("#back")
    page.wait_for_selector("#pages")
    page.wait_for_selector("#open")
    assert page.inner_text("#name") == "12973593822745944740"
    page.click("#home")
    page.wait_for_selector('body[data-cluster=""]')
    search("CC(=O)Oc1ccccc1C(=O)O")
    page.wait_for_selector("#similar")
    snap("project")
    assert "Projected" in page.inner_text("#kind")
    assert not errors, errors
    page.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--url", default="http://127.0.0.1:8796/")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        chromium = pw.chromium.launch(
            executable_path="/usr/bin/chromium", args=["--enable-unsafe-swiftshader"]
        )
        for mobile in (False, True):
            capture(chromium, args.url, args.out, mobile)
        chromium.close()
