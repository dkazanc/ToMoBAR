"""Derive the dark SVG and optional PNGs from the maintained light SVG.

Edit docs/source/_static/capabilities_light.svg, then run this script. SVG
conversion uses the standard library; --png additionally requires CairoSVG.
The source SVG's text, layout and editable vector elements are preserved.
"""

import argparse
from pathlib import Path
import re
import xml.etree.ElementTree as ET

OUTPUT = Path(__file__).resolve().parents[1] / "source" / "_static"
# The light SVG is the sole authoring source. Map its semantic palette to dark.
COLOURS = {
    "#f3f6f7": "#14181e",  # background
    "#ffffff": "#1c252d",  # cards
    "#d8e1e5": "#35444f",  # borders
    "#20383f": "#edf3f2",  # text
    "#526c76": "#adbec6",  # secondary text
    "#267447": "#a3d67b",  # green
    "#b84435": "#ff9987",  # red
    "#137d89": "#65cbd5",  # teal
    "#a8701e": "#f2c879",  # gold
    "#eaf2ef": "#25372f",  # badge backgrounds
}


def dark_tag(match):
    """Recolour opening tags without rewriting paths or editor metadata."""
    tag = match.group()
    colours = COLOURS.copy()
    if tag.startswith(("<text", "<tspan")):
        colours["#ffffff"] = "#edf3f2"  # footer text
    if re.search(r'\bid="rect47"', tag):
        colours["#20383f"] = "#25343d"  # footer background
    return re.sub(
        r"#[0-9a-fA-F]{6}\b",
        lambda colour: colours.get(colour.group().lower(), colour.group()),
        tag,
    )


def build(*, png=False):
    source = OUTPUT / "capabilities_light.svg"
    light = source.read_text()
    ET.fromstring(light)  # Reject malformed authoring input before writing.
    dark = re.sub(r"<[^!?/][^>]*>", dark_tag, light)
    dark = dark.replace("capabilities_light.svg", "capabilities_dark.svg")
    dark = dark.replace("capabilities_light.png", "capabilities_dark.png")
    target = OUTPUT / "capabilities_dark.svg"
    target.write_text(dark)
    print(target)
    if png:
        import cairosvg

        for theme in ("light", "dark"):
            svg = OUTPUT / f"capabilities_{theme}.svg"
            image = svg.with_suffix(".png")
            cairosvg.svg2png(url=str(svg), write_to=str(image))
            print(image)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png", action="store_true", help="also render both PNGs")
    build(png=parser.parse_args().png)
