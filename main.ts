// Undervisited Radar — rank the next Roblox breakout.
//
// Reads one snapshot of game records and writes a ranked list of at most 10
// eligible game ids (visits < 25,000) most likely to pass 100,000 visits
// within the 30 days after the snapshot.
//
// Input discovery (first match wins):
//   1. argv[2] = input file, argv[3] = output file
//   2. the single *.in file in /input  ->  /output/<id>.out
//   3. the single *.in file in ./input  ->  ./output/<id>.out
//   4. stdin  ->  stdout
//
// The ranking is a gradient-boosted-trees model (200 depth-2 trees, fitted
// offline on the 12 public practice snapshots shipped with the kit;
// weights in model.json). Features are per-game growth shape, level,
// quality (favorites share, session length) and age. A week-level gate
// outputs an empty list when the whole platform is flat (a week where
// nothing broke out is passed only by an empty list). The number of picks
// is chosen by maximising the expected DCG score of the pick list.
//
// Runs offline, no network, no randomness: the same input always yields
// the same bytes. Pure Node.js, no dependencies.

import { readFileSync, writeFileSync, readdirSync, mkdirSync, existsSync } from "node:fs";
import { join, basename } from "node:path";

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

type ModelNode = { v: number } | { f: number; t: number; l: number; r: number };
type Model = { init: number; lr: number; trees: ModelNode[][] };

const MODEL: Model = JSON.parse(
  readFileSync(join(import.meta.dirname, "model.json"), "utf8"),
);

// DCG weights: a pick at rank i (0-based) earns 1 / log2(i + 2).
const W: number[] = Array.from({ length: 10 }, (_, i) => 1 / Math.log2(i + 2));

function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return 0;
  return n % 2 === 1 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

function logSlope(values: number[]): number {
  const n = values.length;
  if (n < 2) return 0;
  const ys = values.map((v) => Math.log(v + 1));
  const mx = (n - 1) / 2;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - mx) * (ys[i] - my);
    den += (i - mx) * (i - mx);
  }
  return den === 0 ? 0 : num / den;
}

function features(g: Game): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const nz = d.filter((v) => v > 0).length;
  const med7 = median(d.slice(-7));
  const last3 = (d[n - 1] + d[n - 2] + d[n - 3]) / 3;
  const last7 = d.slice(-7).reduce((a, b) => a + b, 0) / 7;
  const first7 = d.slice(0, 7).reduce((a, b) => a + b, 0) / 7;
  // 3-day centred moving average, then log-linear slope over all days
  // and over the last 7 days.
  const sm: number[] = [];
  for (let i = 0; i < n; i++) {
    const lo = Math.max(0, i - 1);
    const hi = Math.min(n, i + 2);
    sm.push(d.slice(lo, hi).reduce((a, b) => a + b, 0) / (hi - lo));
  }
  const slope = logSlope(sm);
  const slope7 = logSlope(sm.slice(-7));
  let inc = 0;
  for (let i = 1; i < n; i++) if (d[i] > d[i - 1]) inc++;
  inc = inc / Math.max(1, n - 1);
  const mean = d.reduce((a, b) => a + b, 0) / n;
  const variance = d.reduce((a, b) => a + (b - mean) * (b - mean), 0) / n;
  const cv = Math.sqrt(variance) / Math.max(1, mean);
  const need = (100000 - g.visits) / 30;
  return [
    Math.log(Math.max(1, med7)),
    Math.log(Math.max(1, last3)),
    Math.log(Math.max(1, g.visits)),
    slope,
    slope7,
    slope * Math.min(1, nz / 7),
    last3 / Math.max(1, med7),
    d[n - 1] / Math.max(1, med7),
    Math.max(...d) / Math.max(1, med7),
    g.favorites / Math.max(1, g.visits),
    g.avg_session_min,
    Math.log(g.days_since_release),
    nz / 14,
    inc,
    cv,
    Math.log(Math.max(1, need)),
    last3 / Math.max(1, need),
    med7 / Math.max(1, need),
    (last7 - first7) / Math.max(1, first7),
    Math.log(Math.max(1, d[n - 1])),
  ];
}

function predict(x: number[]): number {
  let s = MODEL.init;
  for (const nodes of MODEL.trees) {
    let i = 0;
    while (!("v" in nodes[i])) {
      const nd = nodes[i] as { f: number; t: number; l: number; r: number };
      i = x[nd.f] <= nd.t ? nd.l : nd.r;
    }
    s += MODEL.lr * (nodes[i] as { v: number }).v;
  }
  return 1 / (1 + Math.exp(-s));
}

function platformGrowth(games: Game[]): number {
  let first = 0;
  let last = 0;
  for (const g of games) {
    first += g.daily_visits.slice(0, 7).reduce((a, b) => a + b, 0);
    last += g.daily_visits.slice(-7).reduce((a, b) => a + b, 0);
  }
  return (last - first) / Math.max(1, first);
}

function rank(snapshot: { games: Game[] }): string[] {
  const games = snapshot.games;
  const eligible = games.filter((g) => g.visits < 25000);
  if (eligible.length === 0) return [];
  // Week gate: when the whole platform is flat, nothing breaks out, and
  // only an empty list passes such a week. Skipped for tiny snapshots
  // (the brief's 2-game example), where the platform signal is meaningless.
  if (games.length >= 50 && platformGrowth(games) < 0.07) return [];
  const scored = eligible
    .map((g) => ({ id: g.id, p: predict(features(g)) }))
    .sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));
  const probs = scored.map((s) => s.p);
  const expectedBreakouts = probs.reduce((a, b) => a + b, 0);
  // Pick the k (1..10) that maximises the expected DCG score: each extra
  // pick adds its probability times its rank weight, but once the list is
  // longer than the expected number of breakouts every further pick also
  // grows the denominator.
  let bestK = 0;
  let bestV = 0;
  const maxK = Math.min(10, probs.length);
  for (let k = 1; k <= maxK; k++) {
    let got = 0;
    for (let i = 0; i < k; i++) got += probs[i] * W[i];
    const m = Math.max(k, Math.round(expectedBreakouts));
    let den = 0;
    for (let i = 0; i < Math.min(m, 10); i++) den += W[i];
    const v = den === 0 ? 0 : got / den;
    if (v > bestV) {
      bestV = v;
      bestK = k;
    }
  }
  return scored.slice(0, bestK).map((s) => s.id);
}

function main(): void {
  let inputPath = process.argv[2] ?? "";
  let outputPath = process.argv[3] ?? "";
  let inputText = "";
  if (inputPath) {
    inputText = readFileSync(inputPath, "utf8");
    if (!outputPath) {
      const id = basename(inputPath).replace(/\.in$/, "");
      outputPath = join(process.cwd(), "output", `${id}.out`);
    }
  } else {
    const dirs = ["/input", join(process.cwd(), "input")];
    let found = "";
    for (const dir of dirs) {
      if (!existsSync(dir)) continue;
      const ins = readdirSync(dir)
        .filter((f) => f.endsWith(".in"))
        .sort();
      if (ins.length > 0) {
        found = join(dir, ins[0]);
        const id = ins[0].replace(/\.in$/, "");
        outputPath = dir === "/input" ? join("/output", `${id}.out`) : join(process.cwd(), "output", `${id}.out`);
        break;
      }
    }
    if (found) {
      inputText = readFileSync(found, "utf8");
    } else {
      // Fallback: snapshot on stdin, answer on stdout.
      inputText = readFileSync(0, "utf8");
    }
  }
  const snapshot = JSON.parse(inputText) as { games: Game[] };
  const ranked = rank(snapshot);
  const out = JSON.stringify({ ranked });
  if (outputPath) {
    const dir = outputPath.slice(0, outputPath.lastIndexOf("/"));
    if (dir && !existsSync(dir)) mkdirSync(dir, { recursive: true });
    writeFileSync(outputPath, out + "\n", "utf8");
  } else {
    process.stdout.write(out + "\n");
  }
}

main();
