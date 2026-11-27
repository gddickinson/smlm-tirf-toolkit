// Blinking single molecules: faint emitters switch on and off at random (like a PALM/STORM movie); when one switches
// off, a small cross marks where it would be localised, then fades. Cheap (~12 fps) and off under prefers-reduced-motion.
export function background(canvas) {
  if (!canvas || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const g = canvas.getContext('2d');
  const fit = () => { canvas.width = innerWidth; canvas.height = innerHeight; };
  fit(); addEventListener('resize', fit);
  const css = getComputedStyle(document.documentElement);
  const cols = ['--accent', '--accent2', '--accent3'].map(v => css.getPropertyValue(v).trim() || '#ff3fa4');
  const mols = Array.from({ length: 70 }, (_, i) => ({ x: Math.random(), y: Math.random(), c: cols[i % 3],
    on: Math.random() < 0.15, life: 0 }));
  const marks = [];
  let last = 0;
  const tick = t => {
    requestAnimationFrame(tick);
    if (document.hidden || t - last < 80) return;
    last = t;
    const W = canvas.width, H = canvas.height;
    g.clearRect(0, 0, W, H);
    for (const m of mols) {
      if (m.on && Math.random() < 0.12) { m.on = false; marks.push({ x: m.x, y: m.y, c: m.c, a: 0.5 }); }
      else if (!m.on && Math.random() < 0.012) { m.on = true; m.x = Math.random(); m.y = Math.random(); }
      if (!m.on) continue;
      const x = m.x * W, y = m.y * H, r = 9;
      const grad = g.createRadialGradient(x, y, 0, x, y, r);
      grad.addColorStop(0, m.c); grad.addColorStop(1, 'transparent');
      g.globalAlpha = 0.35 + 0.25 * Math.random(); g.fillStyle = grad;
      g.beginPath(); g.arc(x, y, r, 0, 6.283); g.fill();
    }
    for (let i = marks.length - 1; i >= 0; i--) {
      const k = marks[i], x = k.x * W, y = k.y * H;
      g.globalAlpha = k.a; g.strokeStyle = k.c; g.lineWidth = 1;
      g.beginPath(); g.moveTo(x - 3, y); g.lineTo(x + 3, y); g.moveTo(x, y - 3); g.lineTo(x, y + 3); g.stroke();
      k.a -= 0.008;
      if (k.a <= 0) marks.splice(i, 1);
    }
    g.globalAlpha = 1;
  };
  requestAnimationFrame(tick);
}
