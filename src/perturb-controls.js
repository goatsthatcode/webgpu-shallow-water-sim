// Click / tap detection for click-to-perturb (T20). DOM only; the geometry (pick, amplitude) is main.js's business.
//   attachPerturbControls(canvas, { isEnabled, isCameraView, onClick })
// A CLICK = one pointer (mouse button 0, a touch, a pen) that goes down and up within MAX_MOVE_PX of where it went down and within
// MAX_CLICK_MS. Anything else (a drag, a second finger = pinch, a slow press with the mouse) is not a click, so camera-controls.js keeps
// the drag (rotate), the wheel / pinch (zoom) and the shift-drag (tilt) to itself: both modules listen to the same events and the
// click test is on the TOTAL displacement from the press, and a press that EVER moved 5 px away from where it went down is a drag for good (it stays one even if it returns).
// onClick({ u, v, negative }) gets the position as fractions of the canvas content box (u right, v DOWN) and the sign:
//   negative = shift or alt held (mouse), or a touch HELD still for LONG_PRESS_MS .. 3 s (long-press = depression; a quick tap = bump).
// Double-click: with the globe's camera view active, a double-click resets the view (camera-controls.js), which would move the
// surface under the second click, so a second click within DOUBLE_MS and DOUBLE_PX of an accepted one is SUPPRESSED there (a
// double-click adds one bump and resets the view). On the map (no reset) both clicks add a bump.
export const MAX_MOVE_PX = 5, MAX_CLICK_MS = 300, LONG_PRESS_MS = 450, DOUBLE_MS = 400, DOUBLE_PX = 30;

export function attachPerturbControls(canvas, { isEnabled, isCameraView = () => false, onClick }) {
  let down = null, last = { t: -1e9, x: 0, y: 0 };

  canvas.addEventListener('pointerdown', (e) => {
    if (!isEnabled()) { down = null; return; }
    if (down && down.id !== e.pointerId) { down.cancel = true; return; } // second pointer: pinch, never a click
    if (!e.isPrimary || (e.pointerType === 'mouse' && e.button !== 0)) { if (down) down.cancel = true; return; }
    down = { id: e.pointerId, x: e.clientX, y: e.clientY, t: e.timeStamp, cancel: false };
  });
  canvas.addEventListener('pointermove', (e) => {
    if (down && e.pointerId === down.id && Math.hypot(e.clientX - down.x, e.clientY - down.y) >= MAX_MOVE_PX) down.cancel = true;
  });
  canvas.addEventListener('pointercancel', (e) => { if (down && e.pointerId === down.id) down = null; });
  canvas.addEventListener('pointerup', (e) => {
    if (!down || e.pointerId !== down.id) return;
    const d = down; down = null;
    if (d.cancel || !isEnabled() || Math.hypot(e.clientX - d.x, e.clientY - d.y) >= MAX_MOVE_PX) return;
    const dt = e.timeStamp - d.t, touch = e.pointerType === 'touch';
    let negative;
    if (dt < MAX_CLICK_MS) negative = e.shiftKey || e.altKey;
    else if (touch && dt >= LONG_PRESS_MS && dt < 3000) negative = true;
    else return;
    if (isCameraView() && e.timeStamp - last.t < DOUBLE_MS && Math.hypot(e.clientX - last.x, e.clientY - last.y) < DOUBLE_PX) {
      last = { t: -1e9, x: 0, y: 0 }; return; // second click of a double-click (camera reset)
    }
    const w = canvas.clientWidth, h = canvas.clientHeight, r = canvas.getBoundingClientRect();
    const u = (e.clientX - r.left - canvas.clientLeft) / w, v = (e.clientY - r.top - canvas.clientTop) / h;
    if (onClick({ u, v, negative })) last = { t: e.timeStamp, x: e.clientX, y: e.clientY };
  });
}
