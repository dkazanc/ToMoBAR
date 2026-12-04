# Documentation figures

`docs/source/_static/capabilities_light.svg` is the maintained source for the
capabilities overview. Edit it directly, including in an SVG editor. Its text
and vector geometry remain editable. Do not edit the dark SVG or PNGs separately.

After editing, derive the dark SVG using Python's standard library:

```bash
python docs/figures/capabilities.py
```

To refresh all derived assets, including both downloadable PNGs:

```bash
python -m pip install cairosvg
python docs/figures/capabilities.py --png
```

The script preserves the light source and changes only colours and filenames
for the dark variant. Keep the palette and footer element ID in the script in
sync if adding colours or replacing the footer in the source.

The laminography and alignment illustrations originated in
`bespoke-scanning-geometries.svg`, copied unchanged from
`httomo-slides/images/bespoke-scanning-geometries.svg`. It remains here as the
original reference. The helical panel is excluded. Reconstruction,
regularisation and energy graphics are schematic, not measured results. The
iterative reconstruction graphic uses a two-dimensional objective field with
contours and successive update vectors approaching a marked global minimum.
This illustrates optimisation and does not assert global convergence for every
solver or objective. Keep its contours, arrows and labels as editable SVG
elements in the light source; the existing semantic palette supports both themes.

The data-model panel adds a continuous Gaussian density and a discrete Poisson
probability mass function on separate axes. These are schematic statistical
illustrations, not measured data or a one-to-one mapping of the fidelity badges.
Their editable paths and markers use the existing teal and gold theme colours.

Sphinx consumes committed assets and needs no CairoSVG. The `only-light` and
`only-dark` image classes select the matching theme. The detailed capabilities
list provides an accessible description and links to the relevant guides.
