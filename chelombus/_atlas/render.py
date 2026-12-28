"""Render TMAP2 with the nested controller and fully local browser assets."""

import base64
import json
import tempfile
from importlib.resources import files
from pathlib import Path

from tmap import visualization

STATIC = Path(__file__).parent / "static"


def assets():
    return {
        name: STATIC / name
        for name in ("atlas.css", "fflate.js", "drawer.js", "NOTICE.txt")
    }


def shell() -> bytes:
    navigation = (STATIC / "nav.html").read_text(encoding="utf8")
    script = (STATIC / "atlas.js").read_text(encoding="utf8")
    if hasattr(visualization, "render_nested_html"):
        return visualization.render_nested_html(
            navigation=navigation, script=script
        ).encode()

    # Published TMAP2 releases without the nested hook still ship the WebGL
    # runtime. Render the same vendored Jinja template without editing its HTML.
    from jinja2 import Environment, FileSystemLoader

    vendor = files(visualization).joinpath("vendor")
    runtime = {
        "runtime_" + key: base64.b64encode(vendor.joinpath(name).read_bytes()).decode()
        for key, name in {
            "regl": "regl.min.js",
            "scatterplot": "regl-scatterplot.esm.js",
            "pubsub": "pub-sub-es.js",
        }.items()
    }
    env = Environment(
        loader=FileSystemLoader(STATIC), trim_blocks=True, lstrip_blocks=True
    )
    return (
        env.get_template("nested.html.j2")
        .render(
            title="Chelombus",
            background_color="#fff",
            inline_data=False,
            nested=True,
            navigation=navigation,
            nested_script=base64.b64encode(script.encode()).decode(),
            **runtime,
        )
        .encode()
    )


def write(path: Path, data: bytes):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    temp = Path(f.name)
    temp.chmod(0o644)
    temp.replace(path)


def publish(out, files, *, preview=False):
    meta = json.loads(files["metadata.json"])
    meta["tileSuffix"] = ".bin"
    files["metadata.json"] = json.dumps(meta).encode()
    for key, data in files.items():
        write(out / key, data)
    for key, path in assets().items():
        write(out / key, path.read_bytes())
    page = shell()
    if preview:
        page = page.replace(
            b"</head>", b'<meta name="robots" content="noindex,nofollow"></head>'
        )
    write(out / "index.html", page)
