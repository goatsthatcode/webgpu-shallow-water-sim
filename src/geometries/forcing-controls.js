// UI ids of the radiative-forcing controls (T13c, sphere only). sim.hiddenControls hides `sub` while forcing
// is off, `sunLon` unless the mode is point-sun and `couple` while moisture is off; flat hides all of them.
export const FORCING_CONTROLS = {
  main: 'forcing-check',
  sub: ['fmode-select', 'season-slider', 'sunlon-slider', 'deltah-slider', 'taurad-slider', 'taudrag-slider', 'couple-check'],
  sunLon: 'sunlon-slider',
  couple: 'couple-check',
};
export const ALL_FORCING_CONTROLS = [FORCING_CONTROLS.main, ...FORCING_CONTROLS.sub];
