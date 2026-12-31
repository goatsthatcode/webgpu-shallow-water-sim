// UI ids of the radiative-forcing controls (T13c, sphere only; T13b adds the diurnal cycle). sim.hiddenControls hides `sub`
// while forcing is off, `sunLon` unless the mode is point-sun, `diurnal` (the checkbox) unless the mode is point-sun,
// `dayLength` (slider + sun-longitude readout) unless the diurnal cycle is on, and `couple` while moisture is off;
// flat hides all of them.
export const FORCING_CONTROLS = {
  main: 'forcing-check',
  sub: ['fmode-select', 'season-slider', 'sunlon-slider', 'deltah-slider', 'taurad-slider', 'taudrag-slider', 'couple-check',
    'diurnal-check', 'daylen-slider'],
  sunLon: 'sunlon-slider',
  couple: 'couple-check',
  diurnal: 'diurnal-check',
  dayLength: 'daylen-slider',
};
export const ALL_FORCING_CONTROLS = [FORCING_CONTROLS.main, ...FORCING_CONTROLS.sub];
