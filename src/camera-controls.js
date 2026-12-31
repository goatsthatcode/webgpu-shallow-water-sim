// Pointer / wheel / touch controls for the globe camera (src/camera.js). DOM only.
//   one pointer drag = rotate (with release inertia), wheel = zoom, two-finger pinch = zoom,
//   shift + horizontal drag = tilt (roll), double-click / double-tap = reset the camera (also clears the tilt).
// A click (press and release within a few px and 300 ms) is left to src/perturb-controls.js (click-to-perturb, T20); it does
// not affect the camera (no drag happens: radPerPixel motion is zero without pointermove), except that two of them reset the view.
// `isActive()` gates everything (the controls are installed once on the canvas but only act in a
// camera view); `onChange()` is called whenever the view changed (the page redraws when paused).
export function attachCameraControls(canvas, camera, { isActive, onChange }) {
  const pts = new Map(); // pointerId -> {x, y}
  let pinchDist = 0, lastT = 0, moved = 0, downT = 0, lastTap = { t: -1e9, x: 0, y: 0 };

  const rect = () => canvas.getBoundingClientRect();
  const heightPx = () => rect().height; // CSS px: the drag scale uses displayed size
  const spread = () => { const [a, b] = [...pts.values()]; return Math.hypot(a.x - b.x, a.y - b.y); };

  canvas.addEventListener('pointerdown', (e) => {
    if (!isActive()) return;
    try { canvas.setPointerCapture(e.pointerId); } catch { /* stale / synthetic pointer id (tests): the drag still works without capture */ }
    pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pts.size === 1) { camera.startDrag(); moved = 0; downT = lastT = e.timeStamp; }
    else if (pts.size === 2) { pinchDist = spread(); moved = 1e9; }
    e.preventDefault();
  });

  canvas.addEventListener('pointermove', (e) => {
    const p = pts.get(e.pointerId);
    if (!p || !isActive()) return;
    const dx = e.clientX - p.x, dy = e.clientY - p.y;
    p.x = e.clientX; p.y = e.clientY;
    if (pts.size === 1 && e.shiftKey) {
      moved += Math.abs(dx) + Math.abs(dy);
      camera.rollBy(dx * 0.4);
    } else if (pts.size === 1) {
      moved += Math.abs(dx) + Math.abs(dy);
      const { dlon, dlat } = camera.drag(dx, dy, heightPx());
      camera.noteDrag(dlon, dlat, (e.timeStamp - lastT) / 1000);
      lastT = e.timeStamp;
    } else if (pts.size === 2) {
      const d = spread();
      if (pinchDist > 0 && d > 0) camera.zoom(pinchDist / d);
      pinchDist = d;
    }
    onChange();
  });

  const end = (e) => {
    if (!pts.delete(e.pointerId)) return;
    if (pts.size === 0) {
      camera.endDrag((e.timeStamp - lastT) / 1000);
      // double tap / click (two short, nearly motionless taps close together) resets the view
      if (e.type === 'pointerup' && moved < 8 && e.timeStamp - downT < 350) {
        if (e.timeStamp - lastTap.t < 400 && Math.hypot(e.clientX - lastTap.x, e.clientY - lastTap.y) < 30) {
          camera.reset(); lastTap.t = -1e9; onChange();
        } else lastTap = { t: e.timeStamp, x: e.clientX, y: e.clientY };
      }
    } else if (pts.size === 1) { pinchDist = 0; moved = 1e9; camera.startDrag(); } // lift one finger of a pinch
  };
  canvas.addEventListener('pointerup', end);
  canvas.addEventListener('pointercancel', end);

  canvas.addEventListener('wheel', (e) => {
    if (!isActive()) return;
    e.preventDefault();
    const px = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaMode === 2 ? e.deltaY * 400 : e.deltaY;
    camera.zoom(Math.exp(px * 0.0015));
    onChange();
  }, { passive: false });
}
