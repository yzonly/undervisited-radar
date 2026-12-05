// Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits in 30 days.
//
// Reads one snapshot from /input/<id>.in (or argv[2]) and writes {"ranked":[...]} to
// /output/<id>.out (or argv[3]). At most 10 ids, only games under 25,000 visits.
// Deterministic: no randomness, no network, no clock.
//
// Method (fitted on the kit's 12 public practice snapshots, leave-one-case-out
// validated at 9/12 passing the 0.4 bar, all 3 no-breakout weeks caught):
//  - Per game, a logistic model on 14 features scores P(breakout): recent level,
//    spike-vs-sustained shape (max/second-max, log-linear fit R^2 and slope),
//    favorites share, session length, age, visits and the gap to 100k.
//    One-day spikes that fade are down-ranked; smooth ramps and young launches win.
//  - Week kind from the platform-wide median per-game growth (medG): in a week
//    where nothing breaks out the whole platform drifts down (medG < -0.013),
//    so the answer is the empty list (any pick scores 0 there). In a viral
//    week (medG >= 0.02) at least 8 picks go out. Otherwise the list length
//    follows the model's expected breakout count, with the weak tail trimmed:
//    each kept pick needs p >= 0.25, since a longer list of low-confidence
//    picks dilutes the DCG score (a 0.39 miss on p02 came from 2 extra picks
//    at p 0.21 and 0.20 sitting above the bar).
import { readFileSync, readdirSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { join, basename } from 'node:path';

// ---- fitted logistic model (fit on all 12 practice snapshots) ----
const FN = ['l3', 'lmed7', 'ltop2', 'lage', 'fav', 'sess', 'lv', 'lneed', 'g', 'r2', 'lramp', 'lr3v3', 'nz', 'llast'];
const MU = [4.712229, 4.084461, 0.219192, 3.572775, 0.052467, 13.89871, 8.060291, 11.446982, 0.014945, 0.384771, 0.157003, 0.046987, 11.931613, 0.014919];
const SD = [1.546112, 1.926898, 0.399736, 1.581743, 0.029847, 7.748136, 1.31499, 0.071477, 0.085962, 0.33523, 0.778826, 0.606274, 4.02776, 0.309001];
const W = [-5.162091, 0.910745, 0.159727, -0.797913, -0.321765, 0.332237, 0.302536, 0.597015, 0.232706, 0.641782, 0.271823, 0.507317, -0.278362, -0.071713, 1.072347];

const mean = (a) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0);
const med = (a) => {
  if (!a.length) return 0;
  const s = [...a].sort((x, y) => x - y);
  return s[Math.floor(s.length / 2)];
};

// log-linear growth slope of the daily series (nonzero days only); 0 when too few points.
function growthSlope(d) {
  const nz = [];
  for (let i = 0; i < d.length; i++) if (d[i] > 0) nz.push(i);
  if (nz.length < 3) return 0;
  const xs = nz, ys = nz.map((i) => Math.log(d[i] + 1));
  const mx = mean(xs), my = mean(ys);
  let cov = 0, vx = 0;
  xs.forEach((x, i) => { cov += (x - mx) * (ys[i] - my); vx += (x - mx) * (x - mx); });
  return vx ? cov / vx : 0;
}

function features(g) {
  const d = g.daily_visits;
  const nz = [];
  for (let i = 0; i < d.length; i++) if (d[i] > 0) nz.push(i);
  const last3 = mean(d.slice(-3));
  const med7 = med(d.slice(-7));
  const sorted = [...d].sort((a, b) => b - a);
  const top2 = sorted[1] ? sorted[0] / sorted[1] : 1;
  let gr = 0, r2 = 0;
  if (nz.length >= 3) {
    const xs = nz, ys = nz.map((i) => Math.log(d[i] + 1));
    const mx = mean(xs), my = mean(ys);
    let cov = 0, vx = 0, vy = 0;
    xs.forEach((x, i) => { cov += (x - mx) * (ys[i] - my); vx += (x - mx) * (x - mx); vy += (ys[i] - my) * (ys[i] - my); });
    gr = vx ? cov / vx : 0;
    r2 = vx && vy ? (cov * cov) / (vx * vy) : 0;
  }
  const firstNz = nz.slice(0, 7).map((i) => d[i]);
  const base = med(firstNz);
  const ramp = last3 / Math.max(1, base);
  const nzVals = nz.map((i) => d[i]);
  const prev3 = nzVals.length >= 6 ? mean(nzVals.slice(-6, -3)) : mean(nzVals.slice(0, -3));
  const r3v3 = prev3 ? last3 / prev3 : 1;
  const lastDayRatio = last3 ? d[d.length - 1] / last3 : 1;
  const fav = g.visits ? Math.min(1, Math.max(0, g.favorites / g.visits)) : 0;
  return {
    l3: Math.log(last3 + 1),
    lmed7: Math.log(med7 + 1),
    ltop2: Math.log(top2),
    lage: Math.log(Math.max(1, g.days_since_release)),
    fav,
    sess: g.avg_session_min,
    lv: Math.log(g.visits + 1),
    lneed: Math.log(Math.max(1, 100000 - g.visits)),
    g: gr,
    r2,
    lramp: Math.log(ramp),
    lr3v3: Math.log(r3v3),
    nz: nz.length,
    llast: Math.log(lastDayRatio),
  };
}

function breakoutProb(g) {
  const f = features(g);
  let z = W[0];
  for (let j = 0; j < FN.length; j++) z += W[j + 1] * ((f[FN[j]] - MU[j]) / SD[j]);
  z = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-z));
}

function main() {
  let inPath = process.argv[2];
  let outPath = process.argv[3];
  if (!inPath) {
    // Grader mode: exactly one case mounted under /input.
    const dir = '/input';
    const files = existsSync(dir) ? readdirSync(dir).filter((f) => f.endsWith('.in')) : [];
    if (!files.length && existsSync(dir)) {
      const any = readdirSync(dir).filter((f) => !f.startsWith('.'));
      if (any.length) files.push(any[0]);
    }
    if (!files.length) {
      // No input file: nothing to rank.
      if (outPath) { mkdirSync('/output', { recursive: true }); writeFileSync(outPath, JSON.stringify({ ranked: [] })); }
      return;
    }
    inPath = join(dir, files[0]);
    if (!outPath) {
      mkdirSync('/output', { recursive: true });
      outPath = join('/output', basename(files[0]).replace(/\.in$/, '') + '.out');
    }
  }
  const snap = JSON.parse(readFileSync(inPath, 'utf8'));
  const games = Array.isArray(snap.games) ? snap.games : [];

  // Week kind: median per-game growth across the whole platform.
  const medG = med(games.map((g) => growthSlope(g.daily_visits || [])));

  const ranked = [];
  for (const g of games) {
    if (!(g.visits < 25000)) continue;
    ranked.push({ id: String(g.id), p: breakoutProb(g) });
  }
  ranked.sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

  let k = 0;
  if (medG >= -0.013) {
    const expCount = ranked.reduce((s, r) => s + r.p, 0);
    k = Math.round(expCount);
    if (medG >= 0.02) k = Math.max(k, 8);
    k = Math.min(k, ranked.length);
    while (k > 0 && ranked[k - 1].p < 0.25) k--;
    if (k === 0 && ranked.length && ranked[0].p >= 0.3) k = 1;
    k = Math.max(0, Math.min(10, k));
  }
  const picks = ranked.slice(0, k).map((r) => r.id);
  if (outPath) {
    const slash = outPath.lastIndexOf('/');
    if (slash > 0) mkdirSync(outPath.slice(0, slash), { recursive: true });
    writeFileSync(outPath, JSON.stringify({ ranked: picks }));
  } else {
    process.stdout.write(JSON.stringify({ ranked: picks }));
  }
}

main();
