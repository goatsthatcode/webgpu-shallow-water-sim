// Run: node tests/precip-demos.test.mjs [--quick]   T15 measured checks of the precipitation presets (also run by sphere-demos.test.mjs).
import { startPrecip, checkPrecip } from './precip-demos.mjs';
const QUICK = process.argv.includes('--quick'), t0 = performance.now();
let failed = 0;
const check = (name, val, ok) => { if (!ok) failed++; console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(100)} ${typeof val === 'number' ? val.toPrecision(4) : val}`); };
const info = (s) => console.log(`      ${s}`);
checkPrecip(await startPrecip(QUICK), QUICK, check, info);
console.log(`\n${failed ? `FAILED (${failed})` : 'ALL PASS'}  (${((performance.now() - t0) / 1000).toFixed(1)} s${QUICK ? ', --quick' : ''})`);
process.exit(failed ? 1 : 0);
