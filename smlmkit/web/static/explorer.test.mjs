// node explorer.test.mjs : the explorer uses the same TIRF equations as the Python tool.
import assert from 'node:assert/strict';
import { tirf } from './explorer.js';

const r = tirf(70, 488, 1.518, 1.33);
assert.ok(Math.abs(r.tc - 61.18) < 0.02, `critical angle ${r.tc}`);
assert.ok(Math.abs(r.d - 75.3) < 0.2, `penetration depth ${r.d}`);
assert.equal(tirf(50, 488, 1.518, 1.33).d, Infinity);
console.log('explorer ok');
