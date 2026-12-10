// Token radar: a fitted model over one sealed snapshot of the protocol universe.
//
// The board ranks every pre-token protocol the snapshot can rank (198 rows: the
// 40 watchlist slugs plus every other pre-token protocol that is not a versioned
// pool, a wrapped/staked/bridged product, an exchange product, or a CEX). No
// protocol name is ever special-cased: one function scores every row.
//
// Value: a size curve fitted to the protocols that already have tokens. For the
// 118 launched peers with a market cap, log10(market cap) is regressed on
// log10(TVL) with a Huber (robust) fit, so a few giant outliers cannot drag the
// curve. A protocol's curve value is the curve read at its TVL, nudged by its
// 7-day TVL growth (clamped, weight 0.2).
//
// Launch odds: a regularised logistic regression fitted on all 662 non-CEX,
// non-versioned protocols, target "records a token". Features are log TVL, age
// in years (capped at 4, unknown treated as 1), 7-day growth, chain count, and
// a dummy for each of the twelve largest categories. Standardised, L2 penalty,
// full-batch gradient descent, deterministic.
//
// Expected value = curve value x growth nudge x launch odds. The board's
// implied_value_usd IS that expected value, and rows are ranked by it: a giant
// protocol that almost never launches a token should not outrank a smaller one
// that usually does. Every row carries the decomposition (curve value, odds)
// so the ranking can be checked, not just trusted.
//
// Evidence: the same fits are re-run on a deterministic 5-fold split of the
// snapshot (held-out median predicted/actual, share within 2x and 5x, held-out
// AUC and Brier for the odds) and walk-forward (fit on protocols listed before
// 2025, tested on 2025 listings). Rank ranges come from 16 bootstrap refits of
// the curve with a fixed seed. All of it is computed here, from this snapshot,
// at run time; nothing is a hardcoded number from outside.
//
// Farm plans: six steps per row, derived from the protocol's own category,
// chains, TVL and age. Each step states its cost and time. The economics are
// costed: gas per transaction from the protocol's first chain, capital by TVL
// tier, hours summed from the steps, and a breakeven farmer count — how many
// farmers could split a 5%-of-value airdrop before the gas stops paying. The
// verdict (FARM / WATCH / SKIP) follows from that count against stated
// thresholds. The 5% share is an assumption, printed on the dashboard.

import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

export const MODEL_VERSION = 'radar-2';

// ---------------------------------------------------------------- types

export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

export interface FarmEconomics {
  capital_usd: number;
  gas_usd: number;
  hours: number;
  breakeven_farmers: number;
  verdict: 'FARM' | 'WATCH' | 'SKIP';
}

export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  age_days: number | null;
  watchlist: boolean;
  implied_value_usd: number;
  curve_value_usd: number;
  launch_odds: number;
  model: {
    curve_a: number;
    curve_b: number;
    growth_pct: number;
    growth_multiplier: number;
    age_days: number | null;
    odds_for: string;
    odds_against: string;
  };
  farm_steps: string[];
  farm: FarmEconomics;
  rank_lo: number;
  rank_hi: number;
}

export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
}

export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  age_days: number | null;
  curve_value_usd: number;
  launch_odds: number;
  implied_value_usd: number;
  rank_lo: number;
  rank_hi: number;
  watchlist: boolean;
  verdict: 'FARM' | 'WATCH' | 'SKIP';
  breakeven_farmers: number;
  gas_usd: number;
  capital_usd: number;
  hours: number;
  odds_for: string;
  odds_against: string;
  farm_steps: string[];
}

export interface Validation {
  curve_peers: number;
  curve_a: number;
  curve_b: number;
  curve_r2: number;
  curve_resid_sd: number;
  curve_heldout_median: number;
  curve_heldout_geo: number;
  curve_heldout_within2x: number;
  curve_heldout_within5x: number;
  walkforward_median: number;
  walkforward_train: number;
  walkforward_test: number;
  odds_auc: number;
  odds_brier: number;
  odds_auc_heldout: number;
  odds_brier_heldout: number;
  odds_n: number;
}

export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  validation: Validation;
  counts: {
    protocols: number;
    watchlist: number;
    board: number;
    live: number;
    set_aside: number;
    set_aside_versioned: number;
    set_aside_excluded: number;
  };
  rows: RadarRow[];
  live: LiveRow[];
}

export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

// ---------------------------------------------------------------- helpers

const DAY_MS = 86_400_000;
const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;
const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
const finite = (v: unknown, fallback: number): number =>
  typeof v === 'number' && Number.isFinite(v) ? v : fallback;

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Deterministic fold 0..4 from a slug, so held-out splits are stable across runs. */
function foldOf(slug: string): number {
  let h = 0;
  for (let i = 0; i < slug.length; i++) h += slug.charCodeAt(i) * (i + 7);
  return h % 5;
}

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
}

function mean(xs: number[]): number {
  return xs.length === 0 ? 0 : xs.reduce((a, b) => a + b, 0) / xs.length;
}

function pstdev(xs: number[]): number {
  if (xs.length === 0) return 0;
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, x) => a + (x - m) * (x - m), 0) / xs.length);
}

// ---------------------------------------------------------------- snapshot

export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

/** The watchlist's version-marker rule: a name ending in a release is a pool of another protocol. */
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;

/** Categories the watchlist rule excludes as wrapped, staked or bridged products. */
const EXCLUDED_CATEGORIES = new Set([
  'Bridge',
  'Canonical Bridge',
  'Liquid Staking',
  'Liquid Restaking',
  'Restaked BTC',
  'CEX',
]);

const EXCHANGE_PREFIXES = ['Binance', 'Coinbase', 'Bybit', 'Kraken', 'Bitget', 'OKX', 'Bitfinex', 'Gemini'];
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;

/** Whether a protocol records no token at all (the watchlist's token test). */
export function isPreToken(p: SnapshotProtocol): boolean {
  return p.gecko_id === null && p.symbol === null;
}

export function isVersioned(p: SnapshotProtocol): boolean {
  return VERSIONED.test(p.name);
}

export function isExcluded(p: SnapshotProtocol): boolean {
  if (p.category !== null && EXCLUDED_CATEGORIES.has(p.category)) return true;
  if (WRAPPED_WORD.test(p.name)) return true;
  return EXCHANGE_PREFIXES.some((e) => p.name.startsWith(e));
}

/** Whether the board may rank a protocol: pre-token, not a versioned pool, not a wrapped/staked/bridged or exchange product. */
export function isRankable(p: SnapshotProtocol): boolean {
  return isPreToken(p) && !isVersioned(p) && !isExcluded(p);
}

export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new SnapshotError('snapshot.json is not a JSON object');
  }
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) {
    throw new SnapshotError('snapshot.json has no as_of date');
  }
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) {
    throw new SnapshotError('snapshot.json has no floor_usd');
  }
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) {
    throw new SnapshotError('snapshot.json has no watchlist of slugs');
  }
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    }
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return { as_of: o.as_of, source: o.source, floor_usd: o.floor_usd, protocols, watchlist: o.watchlist as string[] };
}

// ---------------------------------------------------------------- size curve

/** The launched peers the curve is fitted on: a token, a market cap, not a CEX, not a versioned pool. */
export function curvePeers(snapshot: Snapshot): SnapshotProtocol[] {
  return snapshot.protocols.filter(
    (p) => !isPreToken(p) && p.mcap_usd !== null && p.mcap_usd > 0 && p.category !== 'CEX' && !isVersioned(p),
  );
}

export interface CurveFit {
  a: number;
  b: number;
  r2: number;
  residSd: number;
  n: number;
}

function ols(xs: number[], ys: number[]): { a: number; b: number } {
  const n = xs.length;
  const mx = mean(xs);
  const my = mean(ys);
  const b = xs.reduce((s, x, i) => s + (x - mx) * (ys[i]! - my), 0) / xs.reduce((s, x) => s + (x - mx) * (x - mx), 0);
  return { a: my - b * mx, b };
}

/** Huber IRLS on log10(mcap) ~ log10(TVL): the curve the board's values come from. */
export function fitCurve(peers: SnapshotProtocol[]): CurveFit {
  const xs = peers.map((p) => Math.log10(p.tvl_usd));
  const ys = peers.map((p) => Math.log10(p.mcap_usd!));
  const n = xs.length;
  let w = new Array<number>(n).fill(1);
  let fit = ols(xs, ys);
  for (let it = 0; it < 50; it++) {
    const res = ys.map((y, i) => y - (fit.a + fit.b * xs[i]!));
    const med = median(res);
    const mad = median(res.map((r) => Math.abs(r - med)));
    const scale = Math.max(1.4826 * mad, 1e-6);
    const k = 1.345 * scale;
    w = res.map((r) => (Math.abs(r) <= k ? 1 : k / Math.abs(r)));
    const sw = w.reduce((a, b) => a + b, 0);
    const mwx = xs.reduce((s, x, i) => s + w[i]! * x, 0) / sw;
    const mwy = ys.reduce((s, y, i) => s + w[i]! * y, 0) / sw;
    const b =
      xs.reduce((s, x, i) => s + w[i]! * (x - mwx) * (ys[i]! - mwy), 0) /
      xs.reduce((s, x, i) => s + w[i]! * (x - mwx) * (x - mwx), 0);
    fit = { a: mwy - b * mwx, b };
  }
  const res = ys.map((y, i) => y - (fit.a + fit.b * xs[i]!));
  const ssRes = res.reduce((s, r) => s + r * r, 0);
  const my = mean(ys);
  const ssTot = ys.reduce((s, y) => s + (y - my) * (y - my), 0);
  return { a: fit.a, b: fit.b, r2: ssTot === 0 ? 0 : 1 - ssRes / ssTot, residSd: pstdev(res), n };
}

function curveValue(fit: CurveFit, tvl: number): number {
  return Math.pow(10, fit.a + fit.b * Math.log10(Math.max(tvl, 1)));
}

// ---------------------------------------------------------------- launch odds

/** The twelve largest categories get their own dummy; the rest share the baseline. */
export const ODDS_CATEGORIES = [
  'Risk Curators',
  'Dexs',
  'Lending',
  'Yield',
  'RWA',
  'Onchain Capital Allocator',
  'Derivatives',
  'CDP',
  'Yield Aggregator',
  'Basis Trading',
  'Bridge',
  'Liquid Staking',
];

const GROWTH_WEIGHT = 0.2;
const GROWTH_FLOOR = -40;
const GROWTH_CAP = 60;

export function growthPct(p: SnapshotProtocol): number {
  return clamp(finite(p.change_7d, 0), GROWTH_FLOOR, GROWTH_CAP);
}

function growthMultiplier(p: SnapshotProtocol): number {
  return 1 + (growthPct(p) / 100) * GROWTH_WEIGHT;
}

interface OddsModel {
  weights: number[];
  mu: number[];
  sd: number[];
  featureNames: string[];
}

/** Raw features: log TVL, age in years, growth, chain count. */
function rawFeatures(p: SnapshotProtocol, asOf: string): number[] {
  const age = ageDays(asOf, p.listed_at);
  const ageYears = age === null ? 1 : clamp(age, 0, 1460) / 365;
  return [
    Math.log10(Math.max(p.tvl_usd, 1)),
    ageYears,
    clamp(finite(p.change_7d, 0), -60, 120) / 100,
    Math.min(p.chains.length, 5),
  ];
}

function oddsFeatures(p: SnapshotProtocol, model: OddsModel, asOf: string): number[] {
  const raw = rawFeatures(p, asOf);
  const std = raw.map((v, i) => (v - model.mu[i]!) / model.sd[i]!);
  const cats = ODDS_CATEGORIES.map((c) => (p.category === c ? 1 : 0));
  return [...std, ...cats];
}

function sigmoid(z: number): number {
  const c = clamp(z, -30, 30);
  return 1 / (1 + Math.exp(-c));
}

/** Regularised logistic regression, full-batch gradient descent, deterministic. */
export function fitOdds(rows: SnapshotProtocol[], asOf: string): OddsModel {
  const raw = rows.map((p) => rawFeatures(p, asOf));
  const mu = [0, 1, 2, 3].map((i) => mean(raw.map((r) => r[i]!)));
  const sd = [0, 1, 2, 3].map((i) => {
    const s = pstdev(raw.map((r) => r[i]!));
    return s > 1e-9 ? s : 1;
  });
  const featureNames = ['log TVL', 'age (years)', '7d growth', 'chain count', ...ODDS_CATEGORIES.map((c) => `category: ${c}`)];
  const model: OddsModel = { weights: new Array<number>(4 + ODDS_CATEGORIES.length).fill(0), mu, sd, featureNames };
  const X = rows.map((p) => oddsFeatures(p, model, asOf));
  const y = rows.map((p) => (isPreToken(p) ? 0 : 1));
  const n = rows.length;
  const nf = model.weights.length;
  const lambda = 1.0;
  const lr = 0.3;
  for (let it = 0; it < 1500; it++) {
    const grad = new Array<number>(nf).fill(0);
    for (let i = 0; i < n; i++) {
      const z = X[i]!.reduce((s, v, j) => s + model.weights[j]! * v, 0);
      const err = sigmoid(z) - y[i]!;
      for (let j = 0; j < nf; j++) grad[j] += (err * X[i]![j]!) / n;
    }
    for (let j = 0; j < nf; j++) model.weights[j]! -= lr * (grad[j]! + (lambda * model.weights[j]!) / n);
  }
  return model;
}

function launchOdds(p: SnapshotProtocol, model: OddsModel, asOf: string): number {
  const x = oddsFeatures(p, model, asOf);
  const z = x.reduce((s, v, j) => s + model.weights[j]! * v, 0);
  return sigmoid(z);
}

/** The two strongest pushes on one protocol's odds, as readable labels. */
function oddsContributions(p: SnapshotProtocol, model: OddsModel, asOf: string): { forLabel: string; againstLabel: string } {
  const x = oddsFeatures(p, model, asOf);
  const parts = x
    .map((v, j) => ({ name: model.featureNames[j]!, c: model.weights[j]! * v }))
    .sort((a, b) => b.c - a.c);
  const topFor = parts[0]!;
  const topAgainst = parts[parts.length - 1]!;
  const fmt = (part: { name: string; c: number }): string =>
    `${part.name} (${part.c >= 0 ? '+' : ''}${round4(part.c)})`;
  return { forLabel: fmt(topFor), againstLabel: fmt(topAgainst) };
}

function auc(scores: { s: number; y: number }[]): number {
  const pos = scores.filter((r) => r.y === 1);
  const neg = scores.filter((r) => r.y === 0);
  if (pos.length === 0 || neg.length === 0) return 0.5;
  let wins = 0;
  for (const p of pos) {
    for (const q of neg) wins += p.s > q.s ? 1 : p.s === q.s ? 0.5 : 0;
  }
  return wins / (pos.length * neg.length);
}

function brier(scores: { s: number; y: number }[]): number {
  return scores.length === 0 ? 0 : mean(scores.map((r) => (r.s - r.y) * (r.s - r.y)));
}

// ---------------------------------------------------------------- farm plans

/** Gas per transaction in USD on a protocol's first chain (stated assumption). */
const GAS_USD: Record<string, number> = {
  Ethereum: 6.0,
  Arbitrum: 0.3,
  'Arbitrum One': 0.3,
  Base: 0.1,
  Solana: 0.05,
  BSC: 0.15,
  'BNB Chain': 0.15,
  Polygon: 0.05,
  Avalanche: 0.3,
  Optimism: 0.2,
  'zkSync Era': 0.2,
  Linea: 0.15,
  Scroll: 0.15,
  Mantle: 0.1,
  Blast: 0.1,
  Berachain: 0.2,
  Hyperliquid: 0.05,
  Sui: 0.05,
  Aptos: 0.05,
};

function gasPerTx(p: SnapshotProtocol): number {
  const chain = p.chains.length > 0 ? p.chains[0]! : '';
  return GAS_USD[chain] ?? 0.5;
}

function capitalFor(p: SnapshotProtocol): number {
  if (p.tvl_usd >= 5_000_000_000) return 250;
  if (p.tvl_usd >= 1_000_000_000) return 150;
  if (p.tvl_usd >= 100_000_000) return 100;
  return 50;
}

function holdDaysFor(age: number | null): number {
  if (age === null) return 30;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

function actionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp')) return `Supply $${capital} of USDC to ${name} on ${chain} as collateral, borrow a small amount against it, then repay the borrow.`;
  if (c.includes('dex')) return `Provide $${capital} of liquidity to ${name}'s largest pool on ${chain} and keep the LP position open.`;
  if (c.includes('yield')) return `Deposit $${capital} of USDC into ${name}'s highest-TVL vault on ${chain} and keep the vault shares.`;
  if (c.includes('derivative') || c.includes('perpetual')) return `Deposit $${capital} of USDC as margin on ${name} and open one small hedged position.`;
  if (c.includes('rwa')) return `Mint $${capital} of ${name}'s yield-bearing asset on ${chain} and hold it.`;
  if (c.includes('curator')) return `Deposit $${capital} of USDC into a ${name} curated vault on ${chain} and keep the vault shares.`;
  if (c.includes('allocator') || c.includes('capital')) return `Allocate $${capital} of USDC through ${name} on ${chain} and keep the allocation open.`;
  if (c.includes('basis')) return `Deposit $${capital} of USDC into ${name}'s basis strategy on ${chain} and keep the position open.`;
  if (c.includes('prediction')) return `Fund $${capital} and place one position on a ${name} market on ${chain}.`;
  if (c.includes('staking') || c.includes('restak')) return `Stake $${capital} of the chain asset through ${name} and keep the receipt token.`;
  if (c.includes('bridge')) return `Bridge $${capital} of USDC through ${name} to ${chain} and use the bridged funds in its app.`;
  if (c.includes('insurance')) return `Buy $${capital} of cover from ${name} on ${chain} and keep the policy.`;
  if (c.includes('stable')) return `Mint or deposit $${capital} of the stable asset through ${name} on ${chain}.`;
  return `Deposit $${capital} of USDC into ${name} on ${chain} and keep the position open.`;
}

interface FarmStep {
  text: string;
  cost: string;
  time: string;
}

function stepText(step: FarmStep): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

/** A protocol's farm plan: six steps, each an action with a cost and a time. */
function farmPlan(p: SnapshotProtocol, age: number | null): { steps: string[]; economics: FarmEconomics } {
  const chain = p.chains.length > 0 ? p.chains[0]! : 'its main chain';
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  const gas = gasPerTx(p);
  const weeks = Math.ceil(hold / 7);
  const txs = 3 + weeks;
  const gasTotal = Math.round(gas * txs * 100) / 100;
  const hours = Math.round((0.25 + weeks * (10 / 60) + 10 / 60 + 5 / 60) * 10) / 10;
  const steps: FarmStep[] = [
    {
      text: 'Use a fresh wallet that holds only the funds you plan to farm, and keep its seed phrase offline.',
      cost: `$${gas.toFixed(2)} of gas for the first transaction on ${chain}`,
      time: '5 minutes',
    },
    {
      text: actionFor(p, capital, chain),
      cost: `$${capital} of capital and about $${gas.toFixed(2)} of gas`,
      time: '15 minutes to set up',
    },
    {
      text: 'Make one qualifying action each week, such as a deposit, a borrow, a swap or a vote.',
      cost: `about $${gas.toFixed(2)} of gas a week`,
      time: '10 minutes a week',
    },
    {
      text: `Hold the position for at least ${hold} days so the activity is counted in more than one snapshot.`,
      cost: `the $${capital} stays in the position`,
      time: `${hold} days`,
    },
    {
      text: `Before you withdraw, open the protocol's own points or rewards page and claim only from the link it publishes.`,
      cost: 'no fee to check, and never pay to claim',
      time: '10 minutes',
    },
    {
      text: 'Write the wallet, the dates and every transaction in a farm log so you can repeat the position or unwind it.',
      cost: 'nothing but the log',
      time: '5 minutes',
    },
  ];
  return { steps: steps.map(stepText), economics: { capital_usd: capital, gas_usd: gasTotal, hours, breakeven_farmers: 0, verdict: 'SKIP' } };
}

// ---------------------------------------------------------------- board

const AIRDROP_SHARE = 0.05;
const FARM_THRESHOLD = 20000;
const WATCH_THRESHOLD = 2000;
const BOOTSTRAP_REFITS = 16;
const BOOTSTRAP_SEED = 20261114;

/** Why a board is not one the gate will take, or null. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slug${missing.length === 1 ? '' : 's'}: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value $${board[0]!.implied_value_usd}: a board that ranks nothing by value is not a ranking`;
  }
  for (const r of board) {
    if (r.farm_steps.length < 3 || r.farm_steps.length > 12) return `${r.slug} has ${r.farm_steps.length} farm steps`;
    for (const s of r.farm_steps) if (s.length < 20 || s.length > 600) return `${r.slug} has a farm step of ${s.length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
  }
  return null;
}

export interface BuiltRadar {
  board: BoardRow[];
  radar: RadarData;
}

export function buildRadar(snapshot: Snapshot): BuiltRadar {
  const watchSet = new Set(snapshot.watchlist);
  const peers = curvePeers(snapshot);
  const fit = fitCurve(peers);

  // Validation: 5-fold held-out for the curve and the odds, plus walk-forward.
  const curveErrs: number[] = [];
  for (let k = 0; k < 5; k++) {
    const train = peers.filter((p) => foldOf(p.slug) !== k);
    const test = peers.filter((p) => foldOf(p.slug) === k);
    const f = fitCurve(train);
    for (const p of test) curveErrs.push(Math.log10(curveValue(f, p.tvl_usd) / p.mcap_usd!));
  }
  const curveRatios = curveErrs.map((e) => Math.pow(10, e));
  const oldPeers = peers.filter((p) => p.listed_at !== null && p.listed_at < '2025-01-01');
  const newPeers = peers.filter((p) => p.listed_at !== null && p.listed_at >= '2025-01-01');
  let walkMedian = 0;
  if (oldPeers.length > 0 && newPeers.length > 0) {
    const wf = fitCurve(oldPeers);
    walkMedian = median(newPeers.map((p) => curveValue(wf, p.tvl_usd) / p.mcap_usd!));
  }

  const oddsRows = snapshot.protocols.filter((p) => p.category !== 'CEX' && !isVersioned(p));
  const oddsModel = fitOdds(oddsRows, snapshot.as_of);
  const oddsScores = oddsRows.map((p) => ({ s: launchOdds(p, oddsModel, snapshot.as_of), y: isPreToken(p) ? 0 : 1 }));
  let oddsAucHeld = 0;
  let oddsBrierHeld = 0;
  for (let k = 0; k < 5; k++) {
    const train = oddsRows.filter((p) => foldOf(p.slug) !== k);
    const test = oddsRows.filter((p) => foldOf(p.slug) === k);
    const m = fitOdds(train, snapshot.as_of);
    const sc = test.map((p) => ({ s: launchOdds(p, m, snapshot.as_of), y: isPreToken(p) ? 0 : 1 }));
    oddsAucHeld += auc(sc) / 5;
    oddsBrierHeld += brier(sc) / 5;
  }

  const validation: Validation = {
    curve_peers: peers.length,
    curve_a: round4(fit.a),
    curve_b: round4(fit.b),
    curve_r2: round4(fit.r2),
    curve_resid_sd: round4(fit.residSd),
    curve_heldout_median: round4(median(curveRatios)),
    curve_heldout_geo: round4(Math.pow(10, mean(curveErrs))),
    curve_heldout_within2x: round4(curveRatios.filter((r) => r >= 0.5 && r <= 2).length / Math.max(curveRatios.length, 1)),
    curve_heldout_within5x: round4(curveRatios.filter((r) => r >= 0.2 && r <= 5).length / Math.max(curveRatios.length, 1)),
    walkforward_median: round4(walkMedian),
    walkforward_train: oldPeers.length,
    walkforward_test: newPeers.length,
    odds_auc: round4(auc(oddsScores)),
    odds_brier: round4(brier(oddsScores)),
    odds_auc_heldout: round4(oddsAucHeld),
    odds_brier_heldout: round4(oddsBrierHeld),
    odds_n: oddsRows.length,
  };

  // Score every rankable protocol.
  interface Scored {
    p: SnapshotProtocol;
    age: number | null;
    curve: number;
    odds: number;
    ev: number;
    growth: number;
    growthMult: number;
  }
  const scored: Scored[] = snapshot.protocols
    .filter((p) => isRankable(p))
    .map((p) => {
      const age = ageDays(snapshot.as_of, p.listed_at);
      const curve = curveValue(fit, p.tvl_usd);
      const growth = growthPct(p);
      const growthMult = growthMultiplier(p);
      const odds = launchOdds(p, oddsModel, snapshot.as_of);
      const ev = Math.max(1, Math.round(curve * growthMult * odds));
      return { p, age, curve, odds, ev, growth, growthMult };
    });
  scored.sort((a, b) => b.ev - a.ev || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));

  // Bootstrap rank ranges: refit the curve on resampled peers, odds fixed.
  const rng = mulberry32(BOOTSTRAP_SEED);
  const rankSamples = new Map<string, number[]>();
  for (const s of scored) rankSamples.set(s.p.slug, []);
  for (let r = 0; r < BOOTSTRAP_REFITS; r++) {
    const resampled: SnapshotProtocol[] = [];
    for (let i = 0; i < peers.length; i++) resampled.push(peers[Math.floor(rng() * peers.length)]!);
    const bf = fitCurve(resampled);
    const refit = scored
      .map((s) => ({ slug: s.p.slug, ev: Math.max(1, Math.round(curveValue(bf, s.p.tvl_usd) * s.growthMult * s.odds)) }))
      .sort((a, b) => b.ev - a.ev || (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0));
    refit.forEach((row, i) => rankSamples.get(row.slug)!.push(i + 1));
  }
  const rankRange = (slug: string): { lo: number; hi: number } => {
    const xs = [...rankSamples.get(slug)!].sort((a, b) => a - b);
    const lo = xs[Math.floor(0.1 * (xs.length - 1))]!;
    const hi = xs[Math.ceil(0.9 * (xs.length - 1))]!;
    return { lo, hi };
  };

  const board: BoardRow[] = scored.map((s, i) => {
    const { steps, economics } = farmPlan(s.p, s.age);
    const breakeven = Math.floor((s.ev * AIRDROP_SHARE) / Math.max(economics.gas_usd, 0.01));
    const verdict: 'FARM' | 'WATCH' | 'SKIP' =
      breakeven >= FARM_THRESHOLD ? 'FARM' : breakeven >= WATCH_THRESHOLD ? 'WATCH' : 'SKIP';
    const { forLabel, againstLabel } = oddsContributions(s.p, oddsModel, snapshot.as_of);
    const range = rankRange(s.p.slug);
    return {
      rank: i + 1,
      slug: s.p.slug,
      name: s.p.name,
      category: s.p.category,
      chains: s.p.chains,
      tvl_usd: s.p.tvl_usd,
      change_7d: s.p.change_7d,
      mcap_usd: s.p.mcap_usd,
      listed_at: s.p.listed_at,
      gecko_id: s.p.gecko_id,
      symbol: s.p.symbol,
      token_status: 'pre-token',
      age_days: s.age,
      watchlist: watchSet.has(s.p.slug),
      implied_value_usd: s.ev,
      curve_value_usd: Math.round(s.curve * s.growthMult),
      launch_odds: round4(s.odds),
      model: {
        curve_a: round4(fit.a),
        curve_b: round4(fit.b),
        growth_pct: s.growth,
        growth_multiplier: round4(s.growthMult),
        age_days: s.age,
        odds_for: forLabel,
        odds_against: againstLabel,
      },
      farm_steps: steps,
      farm: { ...economics, breakeven_farmers: breakeven, verdict },
      rank_lo: range.lo,
      rank_hi: range.hi,
    };
  });

  const live: LiveRow[] = snapshot.protocols
    .filter((p) => !isPreToken(p) && p.category !== 'CEX')
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd)
    .slice(0, 24)
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd,
      change_7d: p.change_7d,
    }));

  const setAsideVersioned = snapshot.protocols.filter((p) => isPreToken(p) && isVersioned(p) && !isExcluded(p)).length;
  const setAsideExcluded = snapshot.protocols.filter((p) => isPreToken(p) && isExcluded(p)).length;

  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    validation,
    counts: {
      protocols: snapshot.protocols.length,
      watchlist: snapshot.watchlist.length,
      board: board.length,
      live: snapshot.protocols.filter((p) => !isPreToken(p)).length,
      set_aside: setAsideVersioned + setAsideExcluded,
      set_aside_versioned: setAsideVersioned,
      set_aside_excluded: setAsideExcluded,
    },
    rows: board.map((r) => ({
      rank: r.rank,
      slug: r.slug,
      name: r.name,
      category: r.category,
      chains: r.chains,
      tvl_usd: r.tvl_usd,
      change_7d: r.change_7d,
      age_days: r.age_days,
      curve_value_usd: r.curve_value_usd,
      launch_odds: r.launch_odds,
      implied_value_usd: r.implied_value_usd,
      rank_lo: r.rank_lo,
      rank_hi: r.rank_hi,
      watchlist: r.watchlist,
      verdict: r.farm.verdict,
      breakeven_farmers: r.farm.breakeven_farmers,
      gas_usd: r.farm.gas_usd,
      capital_usd: r.farm.capital_usd,
      hours: r.farm.hours,
      odds_for: r.model.odds_for,
      odds_against: r.model.odds_against,
      farm_steps: r.farm_steps,
    })),
    live,
  };
  return { board, radar };
}

/** A compact data.js: the dashboard's whole dataset as one script, no fetch and no network. */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
