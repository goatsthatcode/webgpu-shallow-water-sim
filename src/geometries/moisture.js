// What the moisture on/off switch (T12) hides, shared by the geometries (each exposes these as
// geometry.moistureControls / geometry.moistureModes; sim.hiddenControls adds the controls while moisture
// is off, main.js filters the display modes and falls back to mode 0).
export const MOISTURE_CONTROLS = ['evap-slider', 'qsat-slider', 'prec-slider', 'lambda-slider'];
export const MOISTURE_MODES = [6, 7, 8]; // tracer q, precipitation rate, accumulated precipitation
