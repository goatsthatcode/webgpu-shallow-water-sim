# T20 — Click-to-perturb (sphere), with T19 (scenario / initial-condition UX)

## What it does

Click the globe or the map and a Gaussian height bump is added to the RUNNING state at the clicked latitude / longitude.
`h'(d) = amp * exp(-(d / r0)^2)`, `d` = great-circle distance to the click, `r0 = 2 sigma` radians (the same law as the
`height bump` initial condition, `BUMP_RADIUS_PER_SIGMA` in `src/geometries/sphere-ic.js`: sigma 0.10 gives r0 = 0.2 rad =
11.5 degrees = 1274 km; the slider range 0.03..0.20 gives 380..2550 km). Amplitude: the `perturb amplitude` slider, 10..500 m
step 10, default 100. Shift-click / alt-click (mouse) or a touch long-press (held still 0.45..3 s) adds a depression.

Only the height is perturbed (no wind): the bump is geostrophically unbalanced. Gravity waves leave as a ring at about
sqrt(g H) (221 m/s at 5000 m); what is left depends on r0 against the Rossby radius (a large bump keeps a balanced vortex,
a small one nearly all radiates). The area mean is removed, so mass is conserved. The tracer is not touched (no moisture burst).

## Files

| File | Role |
|---|---|
| `src/perturb.js` | pure maths: `perturbSpec` (grid Gaussian -> CPU SHT analysis, cached per resolution, (0,0) coefficient set to exactly 0, times g), `pickMap`, `pickGlobe` (camera.js `pixelRay` + `rayHit`, the formula of render-globe.wgsl; rejects outside the disc and within `LIMB_COS` = 0.05 of the limb, about 3 degrees of grazing incidence) |
| `src/perturb-controls.js` | DOM click / tap detection (drag, pinch, long-press, double-click rules) |
| `src/spectral/swe-perturb.wgsl` + `scheme.addPhiSpec` in `src/schemes/spectral-swe.js` | `Phi' += spec` kernel, own lazily compiled module / pipeline / buffer; then `invS, fftI, D.out` re-synthesise the state and rewrite the grid fields (the step precondition "gridG = synthesis of the state" is restored), in its own command buffer on the queue |
| `src/sim.js` | `sim.perturb({lon, lat, amp})`, `clickPerturb` flag (`setClickPerturb`), hidden-control rules |
| `src/main.js`, `index.html` | wiring, checkbox / slider, crosshair cursor (`canvas.perturb-on`), advanced group |
| `src/geometries/sphere-ic.js`, `sphere.js` | test case `manual` (= `rest` IC, depth slider default 5000 m, no terrain), default gain 25 |

No change to the default step lists: runs that never click create no pipeline and no buffer (checked: never-clicked trajectory
== clicked-then-reset trajectory, bit-identical; `npm run test:flat` bit-exact; the default-output pages are unchanged).

## Decisions

- **Click in all sphere cases, behind a checkbox.** `click to perturb` is on automatically for `manual` and off for every other
  case (and hidden on flat), so dragging the globe in the other cases never surprises you; the checkbox can be ticked by hand
  to poke any case (the bump is added on top of the running flow). The amplitude slider and the (otherwise bump-only) sigma
  slider show while the mode is on. The checkbox and amplitude slider do not mark the scenario `(custom)` (they are not
  scenario settings); changing the initial condition does.
- **Drag vs click:** one pointer, total displacement from the press < 5 px at every moment (a press that ever moved 5 px is a drag
  for good) and press-to-release < 300 ms. A second pointer cancels (pinch). Both modules listen on the same canvas events; the
  camera still gets every drag, the wheel and the pinch.
- **Double-click:** on the globe a double-click resets the camera (existing behaviour). The second click of a pair (< 400 ms and
  < 30 px after an accepted click) is suppressed there, so a double-click adds one bump and resets the view. On the map there is no
  reset, so both clicks add a bump (linear: 2x amplitude at the same place).
- **Touch:** tap = bump, long-press (0.45..3 s, still) = depression. Chosen over a +/- toggle to keep the UI small. Shift or alt on a mouse.
- **Mean removal:** the Gaussian analysis' (0,0) coefficient is dropped (and the kernel skips coefficient 0 as well), so Phi'_00 stays
  exactly 0; the rest of the layer is lowered by amp x area fraction (0.99 m for 100 m at sigma 0.10, 3.9 m at sigma 0.20).
- **Resolution:** the spectrum is built at the scheme's own T / grid; at T42 a sigma 0.03 bump (r0 = 382 km, about two grid cells)
  is truncated (max error 15% of the amplitude, ringing); sigma >= 0.07 is reproduced to < 1e-4 of the amplitude, sigma 0.10 to 1e-8.
- **Picking conventions:** map x = longitude 0..360 left to right, y linear in latitude 90 (top) .. -90; the globe picks the near
  ray-sphere intersection with the camera of `src/camera.js`. Canvas coordinates use the content box (the canvas has a 1 px border).
- **Poles:** a pole is a valid pick (lat +-90, finite lon); they are not null. Outside the disc, the limb ring and off-canvas are null.

## T19 (UX)

`preset` menu -> `scenario` (tooltip: a scenario is a whole bundle, applying one resets the run, `(custom)` after a hand edit);
the `test case` select -> `initial condition` inside `<details id="ic-group">` ("advanced: initial conditions", closed by default,
hidden on flat, styled like the control rows; tooltip: changes ONLY the starting state, resets the run, keeps the other
settings). DOM ids unchanged (`preset-select`, `case-select`). A hand edit marks `(custom)` (it did already: the select was a
preset-settable control); a scenario that sets a case updates the (closed) dropdown. README and test strings updated.

## Results (this machine, Apple GPU, Chrome headless)

Node: `tests/perturb.test.mjs` all pass: Phi'_00 exactly 0 at T42/T63/T85 for 5 places x widths; synthesis of the grid
perturbation has zero area mean to 8e-17 x amp; T42 synthesis + removed mean reproduces the Gaussian to 9e-9 x amp (sigma 0.1),
9e-5 (sigma 0.07); the same law as the bump IC (4.6e-13 m); map pick round trip exact; globe pick vs forward projection
over 2004 random cameras / points < 1e-4 degrees (worst 1.2e-6, far zoom), 117 limb rejections; corners, off-canvas, limb ring null;
centre pixel = camera sub-point; poles valid.

`tests/perturb-gpu.html`: injected grid vs CPU Gaussian minus mean, max error 0.001-0.003% of the amplitude at T42 / T63 / T85;
peak within one cell of the click (98.6 m of 100 at T42: nearest-cell sampling plus the removed 1 m); area-mean h change
<= 2.1e-4 m (f32 roundoff); after 1 model day the GPU h matches the float64 CPU solver to 1.2e-3 m (T42) / 1.5e-3 m (T63) against a
27 m anomaly (0.004-0.005%); linearity (A then B = A + B, order, 2x, sign) within 3e-3 m; forcing on (also moving sun) and
moisture on: injection adds exactly the bump (0.001 m), runs finite; 25 inject + resolution-switch cycles: 281 live buffers at every
cycle of each resolution (no leak); no validation errors.

`tests/perturb-e2e.html` (PointerEvents on the real page canvas): map and globe clicks land at the picked place (peaks 97-98 m of 100,
within 4 degrees), drag rotates and adds nothing, wheel zoom unchanged, globe double-click = one bump + reset, map double-click = 2
bumps, shift = depression, touch tap / long-press, pinch adds nothing, slow press / right button / corner / checkbox off add nothing,
resolution switches keep the mode, the advanced group is closed by default and the select inside is not rendered, scenario
`(custom)` on a hand edit.

Screenshots (`/tmp/t20/shots`, not committed): the globe 0 h after a click is a single smooth bright blob under the click; at 6 h a
faint wide bright ring (wave crest, radius about 45 degrees) with a darker interior and a small remnant at the centre; at 24 h
(gain 100) almost nothing at the click and a diffuse remnant, the ring having converged on the antipode. On the map the 6 h ring is a
clean annulus around the click, the 24 h map shows the refocusing at the antipode (288E, 27S for a click at 108E, 27N). A shift-click
makes a dark depression whose ring is bright. At the default gain 25 the 6 h ring is faint (waves of 5-10 m against a 140 m
saturation); raise the gain slider to see it.

## Not verified / open

- Real touch hardware (only synthetic touch PointerEvents tested; the mouse path was also driven by CDP `Input.dispatchMouseEvent`
  for the screenshots).
- Safari, other GPUs.
- Equatorial clicks produce a smaller visible ring than mid-latitude ones at the same time in the screenshots (map, 6 h: about 33
  vs 50 degrees); expected from the equatorial wave guide, not investigated further.
- A scenario for the `manual` case was not added (the PRESETS array belongs to T15).
