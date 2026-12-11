"""Generate the standalone English MiniBench scientific presentation."""

import argparse
from base64 import b64encode
from gzip import compress
from pathlib import Path
from tempfile import NamedTemporaryFile

from analysis.storage import check_output
from evaluation.common import canonical, strict_json
from presentation.data import assemble, checked_json
from presentation.slides import BIBLIOGRAPHY, SLIDES
from reporting.builder import asset_hash, embedded

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "presentation"


def write_presentation(output, header, blocks, *, prototype=False, editorial=False):
    scripts = ("prototype.js", "prototype_lab.js") if prototype else ("app.js", "explore.js")
    script = "\n".join((ASSETS / file).read_text(encoding="utf-8") for file in scripts)
    style = (ASSETS / ("prototype.css" if prototype else "style.css")).read_text(encoding="utf-8")
    if editorial:
        legacy = script
        assets = "\n".join((ASSETS / file).read_text(encoding="utf-8")
                           for file in ("prototype.js", "editorial.js", "prototype_lab.js"))
        script = 'globalThis.minibenchEdition = "editorial";\n(() => {\n' + legacy + "\n})();\n" + assets
        style = "\n".join((ASSETS / file).read_text(encoding="utf-8") for file in ("prototype.css", "editorial.css"))
    if "</script" in script.lower() or "</style" in style.lower():
        raise ValueError("Invalid application asset")
    csp = ("default-src 'none'; base-uri 'none'; connect-src 'none'; img-src 'none'; "
           "object-src 'none'; form-action 'none'; "
           f"script-src 'sha256-{asset_hash(script)}'; style-src 'sha256-{asset_hash(style)}'")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=output.parent,
                                prefix=".presentation-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{csp}">
<title>MiniBench · Beyond the Context Window</title>
<style>{style}</style></head>
<body><a class="skip" href="#main">Skip to content</a><div id="app"></div>
<noscript>Enable JavaScript to display the embedded presentation.</noscript>
""")
            ordered_header = strict_json(canonical(header))
            stream.write('<script id="presentation-data" type="application/json">' + embedded(ordered_header) + "</script>\n")
            for identifier, value in sorted(blocks.items()):
                encoded = b64encode(compress(canonical(value), mtime=0)).decode("ascii")
                stream.write(f'<script id="block-{identifier}" type="application/octet-stream">{encoded}</script>\n')
            stream.write(f"<script>{script}</script>\n</body></html>\n")
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/presentation_v1.json")
    edition = parser.add_mutually_exclusive_group()
    edition.add_argument("--prototype", action="store_true", help="Render the six-view visual prototype")
    edition.add_argument("--editorial", action="store_true", help="Render the complete editorial presentation")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    original = ROOT / "results/presentation/minibench_presentation.html"
    prototype = original.with_name("minibench_visual_prototype.html")
    output = args.output or (original.with_name("minibench_presentation_v2.html") if args.editorial else
                             prototype if args.prototype else original)
    try:
        if output.suffix.lower() != ".html":
            raise ValueError("The output must be a single .html file")
        if ((args.prototype or args.editorial) and output.resolve() == original.resolve()
                or args.editorial and output.resolve() == prototype.resolve()):
            raise ValueError("The selected presentation edition requires a separate output file")
        config = checked_json(args.config)
        header, blocks, protected = assemble(config, ROOT)
        check_output(output, {**protected, "config": args.config})
        header.update(slides=SLIDES, bibliography=BIBLIOGRAPHY)
        write_presentation(output.resolve(), header, blocks, prototype=args.prototype, editorial=args.editorial)
        views = "6 prototype views" if args.prototype else f"{len(SLIDES)} slides"
        print(f"MiniBench presentation | {views} | {len(header['rows'])} extraction slots | "
              f"{len(header['gallery'])} replays | {output.stat().st_size:,} bytes")
        print(output.resolve())
    except (OSError, KeyError, TypeError, ValueError, StopIteration) as error:
        parser.exit(1, f"presentation: {error}\n")


if __name__ == "__main__":
    main()
