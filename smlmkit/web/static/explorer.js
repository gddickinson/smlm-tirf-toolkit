// TIRF explorer: an interactive cross-section of the coverslip and a cell. Move the angle and watch the evanescent
// field shrink; objects light up in proportion to the excitation they receive. Same equations as the tirf_field tool.
import { $, app, esc, slider, route } from './core.js';

export function tirf(angleDeg, lambda, n1, n2) {
  const tc = Math.asin(n2 / n1) * 180 / Math.PI;
  const s = n1 ** 2 * Math.sin(angleDeg * Math.PI / 180) ** 2 - n2 ** 2;
  return { tc, d: s > 0 ? lambda / (4 * Math.PI * Math.sqrt(s)) : Infinity };
}

const OBJECTS = [ // [x (0-1), height above glass (nm), label]
  [0.09, 15, 'channel'], [0.24, 60, 'vesicle'], [0.4, 150, 'actin cortex'],
  [0.55, 300, 'endosome'], [0.7, 600, 'mitochondrion'], [0.84, 1200, 'nucleus']];

function draw(state) {
  const { angle, lambda, n2 } = state, n1 = 1.518;
  const { tc, d } = tirf(angle, lambda, n1, n2);
  // square-root depth axis: spreads out the first few hundred nm where the evanescent field lives
  const W = 720, H = 380, glassY = 300, zmax = 1500, zy = z => glassY - Math.sqrt(z / zmax) * 270;
  const grad = isFinite(d)
    ? Array.from({ length: 24 }, (_, i) => { const f = i / 23, z = f * f * zmax; return `<stop offset="${f}" stop-color="var(--accent3)" stop-opacity="${(0.75 * Math.exp(-z / d)).toFixed(3)}"/>`; }).join('')
    : '<stop offset="0" stop-color="var(--accent3)" stop-opacity=".45"/><stop offset="1" stop-color="var(--accent3)" stop-opacity=".45"/>';
  const ang = angle * Math.PI / 180, bx = 360, len = 120;
  const objs = OBJECTS.map(([x, z, label]) => {
    const e = isFinite(d) ? Math.exp(-z / d) : 1;
    return `<g><circle cx="${x * W}" cy="${zy(z)}" r="9" fill="var(--accent2)" fill-opacity="${(0.08 + 0.92 * e).toFixed(2)}" stroke="var(--accent2)" stroke-opacity=".6"/>
      <text x="${x * W}" y="${zy(z) - 14}" text-anchor="middle" class="axl">${esc(label)}</text>
      <text x="${x * W}" y="${zy(z) + 24}" text-anchor="middle">${z} nm · ${(100 * e).toFixed(e < 0.1 ? 1 : 0)} %</text></g>`;
  }).join('');
  const refl = isFinite(d);
  const beam = `<line x1="${bx - len * Math.sin(ang)}" y1="${glassY + len * Math.cos(ang)}" x2="${bx}" y2="${glassY}" stroke="var(--warn)" stroke-width="3"/>
    ${refl ? `<line x1="${bx}" y1="${glassY}" x2="${bx + len * Math.sin(ang)}" y2="${glassY + len * Math.cos(ang)}" stroke="var(--warn)" stroke-width="3" stroke-opacity=".7"/>`
    : `<line x1="${bx}" y1="${glassY}" x2="${bx + 260 * Math.tan(Math.asin(n1 / n2 * Math.sin(ang)))}" y2="${glassY - 260}" stroke="var(--warn)" stroke-width="3" stroke-opacity=".6"/>`}`;
  $('#tx-svg').innerHTML = `<svg class="plot" viewBox="0 0 ${W} ${H}" role="img" aria-label="TIRF cross-section">
    <defs><linearGradient id="ev" x1="0" y1="1" x2="0" y2="0">${grad}</linearGradient></defs>
    <rect x="0" y="${zy(zmax)}" width="${W}" height="${glassY - zy(zmax)}" fill="url(#ev)"/>
    <rect x="0" y="${glassY}" width="${W}" height="${H - glassY}" fill="var(--line)" fill-opacity=".6"/>
    <text x="10" y="${H - 12}">glass n1 = ${n1}</text><text x="10" y="${zy(zmax) + 16}">sample n2 = ${n2.toFixed(2)}</text>
    ${[0, 50, 100, 250, 500, 1000, 1500].map(z => `<text x="${W - 8}" y="${zy(z) + 4}" text-anchor="end">${z} nm</text>`).join('')}
    ${beam}${objs}</svg>`;
  $('#tx-out').innerHTML = refl
    ? `Critical angle <b>${tc.toFixed(1)}°</b> · penetration depth <b>${d.toFixed(0)} nm</b> · a molecule 100 nm up gets <b>${(100 * Math.exp(-100 / d)).toFixed(0)} %</b> of the surface excitation.`
    : `Below the critical angle (${tc.toFixed(1)}°): the beam is refracted into the sample and excites everything along its path (epi / HILO illumination).`;
}

route('tirf-explorer', () => {
  app().innerHTML = `<p class="kicker">Interactive</p><h1>TIRF explorer</h1>
    <p class="lead">Tilt the laser beam past the critical angle and the light no longer enters the cell: only an evanescent
    field, decaying over ~100 nm, excites fluorophores next to the glass. Brightness of each object = its excitation.</p>
    <div class="side"><div class="panel" id="tx-ctl"></div><div><div id="tx-svg"></div><p id="tx-out"></p></div></div>
    <p class="small mute">Depth axis is square-root scaled to show the first few hundred nm. I(z) = I(0) exp(-z / d), d = λ / (4π √(n1² sin²θ − n2²)). For the full calculation (interface
    intensities, NA limit) see the <a href="#/tool/tirf_field">TIRF evanescent field</a> tool.</p>`;
  const state = { angle: 68, lambda: 488, n2: 1.33 };
  const host = $('#tx-ctl');
  slider(host, { id: 'ang', label: 'Angle of incidence', min: 40, max: 80, step: 0.1, value: state.angle, unit: '°' }, v => { state.angle = v; draw(state); });
  slider(host, { id: 'lam', label: 'Wavelength', min: 400, max: 700, step: 1, value: state.lambda, unit: ' nm' }, v => { state.lambda = v; draw(state); });
  slider(host, { id: 'n2', label: 'Sample index n2', min: 1.33, max: 1.40, step: 0.005, value: state.n2, fmt: v => v.toFixed(3) }, v => { state.n2 = v; draw(state); });
  draw(state);
});
