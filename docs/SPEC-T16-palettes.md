# T16: selectable colour palettes

One `palette` select (row 3, after `gain`) switches the colour map of the flat renderer, the sphere map and the globe. It is a display
setting only: it changes no simulation state (tests/palettes-gpu.js hashes the state with palette changes during a run), and
it is kept across `reset`, geometry, resolution and preset changes (a closure variable in `src/sim.js`, like the display mode).

## Palettes

| id | label | diverging variant (signed modes 0-5, 10) | sequential variant (modes 6-9) |
|---|---|---|---|
| `default` | default (blue) | the original indigo - ocean blue - seafoam map | same map (modes 7-9 use its upper half, mode 6 the whole map, as before) |
| `cvd` | colour-blind safe (blue-orange) | dark blue - white - dark orange | cividis (dark blue to yellow) |
| `viridis` | viridis | viridis over -1..+1 (zero = mid teal) | viridis |
| `rain` | rain (blues) | Blues over -1..+1 (zero = mid blue) | ColorBrewer Blues reversed: navy (dry) to pale (heavy rain) |
| `inferno` | inferno | inferno over -1..+1 (zero = red-purple) | inferno |
| `grey` | greyscale (print) | black - mid grey - white | black to white |

Quantity type decides the variant: signed modes (h anomaly, vorticities, raw h, h2, zonal wind u) use the diverging table with
value -1..+1 mapped over the whole table; non-negative modes (6 moisture q, 7 precipitation rate, 8 accumulated precipitation,
9 wind speed) use the sequential table. Mode 6 keeps its legacy argument t = 2 q/q_sat g - 1 (so t = -1 is dry) and
uses the sequential position (t + 1)/2; modes 7-9 use t itself (already 0..1). Because every palette owns both
variants, the single select works for every mode; the sequential palettes (viridis, rain, inferno, grey) simply use the same
table on signed fields, which reads low to high with zero at the middle colour (not a true diverging map; use `cvd` or `default`
for sign-sensitive reading).

## Derivation and sources

Each table has 17 stops (stop 8 = zero for diverging tables), linearly interpolated in the shader. The stops are resampled once in
`src/palettes.js` from a few anchor colours by interpolation in OKLab (so equal steps are about equally visible) and rounded
to 4 decimals; the same numbers are written into the WGSL and used by the CPU mirror (`paletteColor`).

- `cvd` diverging: blue half of ColorBrewer RdBu (`#053061 #2166ac #4393c3 #92c5de #d1e5f0`), shared centre `#f7f7f7`, orange half of ColorBrewer PuOr (`#fee0b6 #fdb863 #e08214 #b35806 #7f3b08`). Blue-orange lies on the blue-yellow axis that red-green colour-blind viewers (protan, deutan) keep.
- `cvd` sequential: cividis (Nunez, Anderton, Renslow 2018), designed to look the same for normal and red-green colour-blind vision; sampled at 10 points.
- `viridis`, `inferno`: van der Walt and Smith (matplotlib), 9 / 10 sample points (values as in the R viridisLite package, from memory of those tables: they are "viridis-like", not a byte-exact copy; the test checks lightness monotonicity, not the exact colours).
- `rain`: ColorBrewer Blues, 9 classes, reversed (dark = dry, matching the default's bright = wet).
- `grey`: `#0a0a0a` to `#f6f6f6`, OKLab lightness ramp.

## Shader design

- `src/palettes.js` generates the WGSL (`paletteWGSL`): the legacy `colormap`, a `var<private>` LUT of all non-default tables, `palette_color(t, mode)`, and overlay-ink helpers. `src/render.js` appends it to every render shader (`withPalette`); `render.wgsl` and `sphere-display.wgsl` no longer define a colormap and call `palette_color(clamp(val, -1, 1), params.mode)`. One source for flat, map and globe.
- Selection: `Params.palette` (u32, slot 19, previously reserved padding, so the 80-byte Params and the View uniform layouts are unchanged).
- **Default is byte-identical.** A runtime `if (params.palette == 0u)` in the fragment shader changed the compiler's code generation for the globe's limb pixels (up to 3/255 on about 20 pixels), so the default pipeline is compiled from a stub (`paletteStubWGSL`: `palette_color = colormap(t)`, white grid, original terrain inks) and the selectable palettes from the full snippet in a second pipeline compiled on first use. `renderer.draw(..., palette)` picks the pipeline; the flat renderer keeps its `layout: 'auto'` default path and builds a second bind group set for the palette pipeline. tests/palettes-gpu.js compares the default against verbatim copies of the pre-T16 shaders (tests/fixtures/render-*-t16.wgsl) for flat, map and globe, all modes, terrain overlay and sun marker on, smooth on and off: 0 differing bytes.
- Presets: an optional `palette: '<id>'` field, handled in `applyPresetControls` (main.js) through the palette select. A preset without it leaves the user's palette alone. `palette-select` does not turn the preset menu to "(custom)".

## Overlays

The default palette keeps its original overlay colours. In the others the field colour can be anything from black to white, so
the grid lines (12 % ink), the terrain contour lines (85 %) and the footprint rim (90 %) pick light or dark ink against the colour under
them: dark when its relative luminance (approximated as sum w_i c_i^2.2) exceeds 0.19, where white and black ink have about equal contrast. The terrain tint stays amber (30 %). The
sun marker (yellow dot, dark rim) is unchanged: at every palette colour either the dot or the rim stands out
(worst case 3.6:1, see the test). Measured worst cases over every table colour (tests/palettes.test.mjs, WCAG contrast ratios; the default
numbers are shown for reference): terrain line 2.6 (default 2.6), rim 3.6, sun marker 3.6, grid dE 4.5 (default 4.7).

## Tests

- `node tests/palettes.test.mjs`: tables (17 stops, endpoints, WGSL numbers equal JS numbers); default (the legacy WGSL function is byte-identical to the T8d original, equals the legacy formula at 1001 points x 11 modes); lightness (sequential tables strictly increasing, `cvd` diverging rises to the centre and falls); colour-blind simulation (Machado, Oliveira, Fernandes 2009, severity 1.0 matrices for protanopia, deuteranopia, tritanopia applied in linear RGB; OKLab distance x 100, about 2 = one just-noticeable difference): minimum adjacent-stop distance and, for `cvd`, the minimum distance between mirror stops (+-x). Smallest adjacent-step distances: cvd.div 4.4 / 3.7 / 4.5 / 4.7 (normal / protan / deutan / tritan), cvd.seq 4.3 / 4.1 / 4.0 / 2.6, viridis 4.6 / 2.9 / 4.0 / 3.2, rain 2.7 / 2.5 / 2.8 / 2.7, inferno 6.1 / 3.0 / 5.2 / 4.3, grey 5.2 everywhere; thresholds 2.0 (all) and mirror stops >= 8.0 (cvd). Overlay contrast checks as above.
- `tests/palettes-gpu.html` (run with run-page.mjs): default == pre-T16 shaders; for every palette the globe centre equals the map pixel (all modes, also with overlays on); rendered colours lie on the CPU curve within 3/255 (flat modes 1, 6, 7; map modes 1, 9, 10; graticule excluded); palette changes leave the state hash unchanged (flat and sphere); persistence across reset / geometry / resolution; unknown id throws; no buffer leaks over 25 geometry switches x 6 palettes; no validation errors.

## Limits

- Only checked by simulation, not with colour-blind people; tritanopia is the weakest case for `cvd.seq` (cividis, 2.6 dE).
- Sequential palettes on signed fields are not diverging (see above).
- The first switch to a non-default palette compiles a second shader set (a one-off hitch of tens of ms).
