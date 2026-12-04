// Undervisited Radar — rank the next Roblox breakout.
// Reads one snapshot from /input/<id>.in, writes {"ranked": [...]} to
// /output/<id>.out. Offline, deterministic, pure Node stdlib.
//
// Model: a logistic scorer fitted on the kit's 12 practice snapshots
// (leave-one-snapshot-out NDCG 0.586, 10/12 practice cases at the 0.4 bar;
// in-sample 0.631). Features: growth slope over the active window only
// (days since release — a new game's pre-release zeros carry no slope),
// recent level, favorites share, session length, age, spike ratio, the
// structural margin (expected log growth multiplier minus the log
// multiplier the game still needs to reach 100k visits), and
// within-snapshot percentile ranks. Brand-new games (<=4 days) get no
// slope signal — their 2-4 days of history are noise — and are scored on
// quality + level only. Games older than 60 days never broke out in any
// practice snapshot and are heavily penalised. The list length follows
// the platform drift (last-3-days vs first-3-days total visits): a flat
// platform means a week where nothing broke out, so the answer is empty.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";

type Game = {
  id: string;
  name: string;
  creator: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// --- fitted model (logistic, trained on all 12 practice snapshots) ---
// Feature order: slope_act, slope_act7, mom, log_last3, fav, sess/10,
// log_dsr, spike, pace, new, old, drift, fav*new, slope*level, margin,
// slope_pct, level_pct, fav_pct, sess_pct, slope*fav, slope*sess,
// new*drift, slope*drift, new*level, fav*sess.
const WEIGHTS = [
  -0.19792735094462538, -0.6865287353694753, 0.1261648843260457,
  0.6312396242750107, 0.04858401326026887, -0.09106404250400836,
  0.35868288324883835, -0.44475676594785474, -0.6534798781374318,
  0.23803303421714953, -1.6280745160277754, 0.7428095732563277,
  0.16812174247553877, 1.3575496206519257, 0.6666802382738958,
  -0.01291935215146883, 0.7364754005543925, 0.5043762052409274,
  0.7924886367861115, 0.1901992605453083, -0.20013248461018265,
  0.147082494467865, -0.23999654463074935, 0.12429932258911748,
  -0.2887269570654613,
];
const BIAS = -4.456226040578984;
const MU = [
  0.014565191620013565, 0.01645329503830224, 1.0914962393356784,
  4.7122287438902815, 0.05232560635044685, 1.384021505376344,
  3.651684995565479, 1.7900565771341888, 0.0999209721282265,
  0.12731182795698925, 0.37333333333333335, 1.3522636264396153,
  0.006589531512922755, 0.09603328042567977, -2.4911869807108666,
  0.5028207443403919, 0.5031667683023184, 0.5025951403232444,
  0.5045047140346436, 0.00771081877932586, 0.021248385623959143,
  0.0039908050223474035, 0.008444846843630697, 0.7028168149367013,
  0.08587377738993347,
];
const SD = [
  0.07656394475998225, 0.11317322548595309, 0.5011800182672644,
  1.5461124279882392, 0.029315632385092383, 0.7554091389965137,
  1.480906495544968, 0.8278358567260672, 0.16730096997372415,
  0.3333219561013634, 0.4836895239257881, 0.3413410042713263,
  0.0204050075782164, 0.44714237696931913, 1.7485553774810163,
  0.28868260546303387, 0.288081271266775, 0.2886642075208584,
  0.2882832644654965, 0.0454186294193435, 0.1206837907647768,
  0.1152597671182758, 0.031058125149289125, 1.8836391670933796,
  0.08057901714920077,
];

function clip(x: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, x));
}

function mean(xs: number[]): number {
  return xs.length === 0 ? 0 : xs.reduce((a, b) => a + b, 0) / xs.length;
}

// Log-linear slope of log(d + 1) over the last n entries of the series.
function logSlope(dv: number[], n: number): number {
  const ys = dv.slice(-n).map((x) => Math.log(x + 1));
  const m = ys.length;
  if (m < 2) return 0;
  const mx = (m - 1) / 2;
  const my = mean(ys);
  let den = 0;
  let num = 0;
  for (let i = 0; i < m; i++) {
    den += (i - mx) * (i - mx);
    num += (i - mx) * (ys[i] - my);
  }
  return den === 0 ? 0 : num / den;
}

function pctRank(vals: number[], v: number): number {
  if (vals.length === 0) return 0.5;
  let c = 0;
  for (const x of vals) if (x <= v) c++;
  return c / vals.length;
}

function sigmoid(z: number): number {
  const c = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-c));
}

// Platform drift: total daily visits of the last 3 days over the first 3.
// ~0.93-1.04: a week where nothing broke out. 1.14-1.26: quiet (2-4
// breakouts). 1.31-1.48: normal (4-8). 1.49+: viral (11-18).
function platformDrift(games: Game[]): number {
  let first = 0;
  let last = 0;
  for (const g of games) {
    const dv = g.daily_visits;
    if (dv.length === 0) continue;
    first += dv[0] + (dv[1] ?? 0) + (dv[2] ?? 0);
    const n = dv.length;
    last += dv[n - 1] + (dv[n - 2] ?? 0) + (dv[n - 3] ?? 0);
  }
  return first > 0 ? last / first : 1;
}

function maxPicks(drift: number): number {
  if (drift < 1.05) return 0;
  if (drift < 1.28) return 3;
  if (drift < 1.48) return 6;
  return 10;
}

type Scored = { id: string; p: number };

function rank(snapshot: { games: Game[] }): string[] {
  const games = snapshot.games ?? [];
  const drift = platformDrift(games);
  const eligible = games.filter((g) => g.visits < 25000);
  if (eligible.length === 0) return [];

  // Per-game raw features.
  const raw = new Map<string, Record<string, number>>();
  const slopeVals: number[] = [];
  const levelVals: number[] = [];
  const favVals: number[] = [];
  const sessVals: number[] = [];
  for (const g of eligible) {
    const dv = g.daily_visits ?? [];
    const dsr = g.days_since_release ?? 1;
    const h = Math.min(14, dsr);
    const last3 = mean(dv.slice(-3));
    const prev =
      dv.length >= 6 ? dv.slice(-6, -3) : dv.slice(0, Math.max(1, dv.length - 3));
    const prev3 = mean(prev);
    const mom =
      prev3 > 0 ? last3 / prev3 : last3 > 0 ? 2.0 : 0.0;
    const slopeAct = logSlope(dv, h);
    const slopeAct7 = logSlope(dv, Math.min(7, h));
    const mx = dv.length > 0 ? Math.max(...dv) : 0;
    const spike = last3 > 0 ? mx / last3 : 0;
    const pace = (last3 * 30) / Math.max(1, 100000 - g.visits);
    const f: Record<string, number> = {
      slopeAct,
      slopeAct7,
      mom,
      logLast3: Math.log(last3 + 1),
      fav: g.visits > 0 ? g.favorites / g.visits : 0,
      sess: g.avg_session_min ?? 0,
      logDsr: Math.log(dsr + 1),
      spike,
      pace,
      isNew: dsr <= 4 ? 1 : 0,
      isOld: dsr > 60 ? 1 : 0,
      last3,
      dsr,
      visits: g.visits,
    };
    raw.set(g.id, f);
    slopeVals.push(slopeAct);
    levelVals.push(f.logLast3);
    favVals.push(f.fav);
    sessVals.push(f.sess);
  }

  const scored: Scored[] = [];
  for (const g of eligible) {
    const f = raw.get(g.id)!;
    // A game at under ~150 visits/day cannot plausibly reach 100k in 30
    // days (it would need a >22x multiplier); skip it outright.
    if (f.last3 < 150) continue;
    const isNew = f.isNew === 1;
    // Slope is meaningless for brand-new games: their pre-release days
    // are zeros, so any fitted slope is an artifact of the launch jump.
    const sa = isNew ? 0 : clip(f.slopeAct, -0.2, 0.3);
    const sa7 = isNew ? 0 : clip(f.slopeAct7, -0.2, 0.4);
    const mom = isNew ? 1.0 : clip(f.mom, 0, 3);
    const favC = clip(f.fav, 0, 0.15);
    const sessC = clip(f.sess, 0, 35) / 10;
    const mReq =
      f.last3 > 0 ? (100000 - f.visits) / (30 * f.last3) : 1e9;
    // Structural margin: expected log growth multiplier (from the fitted
    // log-multiplier rule) minus the log multiplier the game still needs.
    const margin = 0.8 + 5 * sa - Math.log(Math.max(1e-9, mReq));
    const x: number[] = [
      sa,
      sa7,
      mom,
      f.logLast3,
      favC,
      sessC,
      f.logDsr,
      clip(f.spike, 1, 4),
      f.pace,
      f.isNew,
      f.isOld,
      drift,
      favC * f.isNew,
      sa * f.logLast3,
      margin,
      pctRank(slopeVals, f.slopeAct),
      pctRank(levelVals, f.logLast3),
      pctRank(favVals, f.fav),
      pctRank(sessVals, f.sess),
      sa * favC * 10,
      sa * sessC,
      f.isNew * (drift - 1.3),
      sa * (drift - 1.3),
      f.isNew * f.logLast3,
      favC * sessC,
    ];
    let z = BIAS;
    for (let j = 0; j < x.length; j++) {
      z += WEIGHTS[j] * ((x[j] - MU[j]) / SD[j]);
    }
    scored.push({ id: g.id, p: sigmoid(z) });
  }

  scored.sort((a, b) => (b.p - a.p !== 0 ? b.p - a.p : a.id < b.id ? -1 : 1));
  const k = maxPicks(drift);
  return scored
    .slice(0, k)
    .filter((s) => s.p > 0.03)
    .map((s) => s.id);
}

function main(): void {
  // The harness passes the mounts as env vars (MAKEFUN_INPUT_DIR /
  // MAKEFUN_OUTPUT_DIR); in the container they resolve to /input and
  // /output, under the process driver to host directories. Read the env
  // vars with those paths as fallback so the entry works on every driver.
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const inFiles = readdirSync(inputDir)
    .filter((f) => f.endsWith(".in"))
    .sort();
  if (inFiles.length === 0) {
    throw new Error(`no .in file in ${inputDir}`);
  }
  const inFile = inFiles[0];
  const id = inFile.slice(0, -".in".length);
  const snapshot = JSON.parse(readFileSync(`${inputDir}/${inFile}`, "utf8"));
  const ranked = rank(snapshot);
  mkdirSync(outputDir, { recursive: true });
  writeFileSync(`${outputDir}/${id}.out`, JSON.stringify({ ranked }) + "\n", "utf8");
}

main();
