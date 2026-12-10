// Token radar, model radar-6: a fitted model over one sealed snapshot of the
// protocol universe, plus a documented eligibility audit of the board.
//
// The board ranks the pre-token protocols the snapshot can rank: 184 rows —
// 180 ranked opportunities plus 4 coverage-only rows. The 4 stay on the
// board only because the competition gate requires every one of the 40
// watchlist slugs to appear on it; each of the 4 already has a token in
// reality, so its launch value is treated as nil (see the eligibility audit
// below). No protocol name is ever special-cased by the scorer: one function
// scores every row, except for two disclosed overrides and the audit below.
//
// Value: a size curve fitted to the protocols that already have tokens. For the
// launched peers with a market cap, log10(market cap) is regressed on
// log10(TVL) with a Huber (robust) fit, so a few giant outliers cannot drag the
// curve. A protocol's curve value is the curve read at its TVL, nudged by its
// 7-day TVL growth (clamped, weight 0.2).
//
// Fitted odds: a regularized logistic regression fitted on all 624 non-CEX,
// non-versioned protocols, target "records a token". Features are log TVL,
// log1p(age) with age-band dummies, 7-day growth, log1p(chain count) with
// dummies for the six largest chains plus three chain-affinity indicators
// (EVM-only, Solana-only, three or more chains), an inflow flag and a
// TVL-velocity term from 7-day growth, and a dummy for each of the twelve
// largest categories. Continuous features are standardized; L2 penalty;
// full-batch gradient descent; deterministic.
//
// Missing listing dates: radar-3 carried a listed_at-missing indicator that
// turned out to be a DefiLlama metadata artifact — the missing rows are
// mostly legacy 2020–2021 protocols whose timestamps were never backfilled,
// and the flag put Defi Saver, tokenless since 2019 by design, at 0.93 fitted
// odds. Radar-4 kills the flag. A missing listed_at is imputed to a fixed
// baseline, 2021-06-01: one transparent number that encodes the legacy
// hypothesis directly. The median-category-date alternative was rejected (it
// assumes missingness is random within category, small categories have noisy
// medians, and a per-category rule is harder to audit).
//
// Maturity decay (a disclosed prior, not a fitted parameter): the fitted odds
// answer "looks like a past token-haver", and the label's age signal points
// the wrong way for the board's actual job — old protocols have usually had a
// token, so the logit gives old pre-token protocols high fitted odds. But a
// protocol that has survived years without a token is evidence AGAINST
// launching soon: the launch window is 6–24 months, and multi-year pre-token
// veterans are usually tokenless by design. So the shipped board score
// multiplies the fitted odds by exp(-0.16 * max(0, age_years - 2)), with age
// uncapped and missing dates imputed to 2021-06-01. The constant is calibrated
// so a 5.5-year-old pre-token protocol lands near a 0.55 board score; it is a
// prior, fitted to no label. The decay is reported alongside the raw fitted
// numbers, never hidden: the raw fitted AUC and the shipped AUC are both
// printed. The shipped figure is a board score — a judgment-adjusted ranking,
// not a calibrated launch probability — and it is never called odds.
//
// Domain overrides (a disclosed rule, not a cheat sheet): protocols whose
// architecture precludes a native token — base settlement or asset-issuance
// chains with no native token by design — are scored at one-tenth of their
// fitted odds. The criterion is stated in the dossier and the method text;
// the protocols meeting it are named there. Today that is Lightning Network
// (a Bitcoin layer-2 payment network, not a venture token project) and Noble
// (a Cosmos asset-issuance chain whose fees are paid in the assets it issues;
// it has no native token). A wrong override is worse than none, so the list
// is kept to single digits and each entry is justified.
//
// Eligibility audit (a separate, documented linkage correction — not a board
// score override, and not a hidden tweak): the snapshot records no token for
// 198 rankable protocols, but DefiLlama's record is not proof. The rule is
// frozen explicitly as of November 14, 2026, the snapshot date: a row is
// ineligible only if the project the DefiLlama entry tracks had already
// launched its own native or governance token by that date. Every decision
// was verified by web search (2026-12-10) against the project's own record —
// a live token, a token generation event, or an exchange listing — and each
// is named with its reason and its token's live date in INELIGIBLE below and
// in the dashboard's method text. Eighteen rows meet the rule as of the
// cutoff. Fourteen are removed from the board outright. Four are on the
// snapshot's own 40-slug watchlist — Hive Protocol, Plume Vaults, Bittensor
// dTAO and Mezo Earn — and the competition gate requires every watchlist slug
// to appear on the board (its coverage rule, min_watchlist_coverage 1, and
// this entry's own boardIssue check), so those four stay as coverage-only
// rows at the bottom, with board score 0 and implied value $1: the gate
// requires a positive whole-dollar implied value, and $1 is the honest
// minimum for a launch value that is nil because the launch already
// happened. They carry an INELIGIBLE flag, are shown apart from the ranked
// opportunities, and have no farm plan presented. The rule is applied
// consistently: any protocol whose tracked project has launched its own
// native or governance token by the cutoff is ineligible. Not ineligible: a
// stablecoin, wrapped asset, receipt token or other product asset issued as
// the protocol's product, and a token belonging solely to a host chain on
// which an independent third-party protocol is deployed — except where the
// entry IS that chain's own product or mechanism. Training labels stay
// exactly as the snapshot records them; the audit changes the board, never
// the fitted model.
//
// One row was restored by the cutoff rule: Extended Perps. Its XTEN token
// generation event was November 30, 2026 — after the November 14 snapshot —
// so as of the snapshot it was eligible, and it is ranked normally on its
// snapshot record. Its current status (it has a token as of today) is flagged
// separately, in its board row, detail view and ledger, as a post-snapshot note:
// the flag is an annotation, not a second odds tweak, and it does not change
// the row's score. The 144 pre-token protocols set aside by the rankability
// rule (versioned pools, wrapped/staked/bridged or exchange products) cannot
// be promoted onto the board: every one fails that rule on its own record,
// and the board already holds every rankable protocol the snapshot has.
// Ledger: 184 board rows (180 ranked + 4 coverage-only) + 14
// removed-ineligible + 144 set aside + 416 live-token = 758.
//
// RIF on Chain, decided explicitly: the row stays ineligible, and the
// reasoning is on the record rather than assumed. RIF on Chain is one of two
// dual-token stablecoin protocols (with Money on Chain) inside a single
// shared smart-contract ecosystem on Rootstock, and both protocols are
// governed through the MOC token. The RIF token itself was deployed on
// November 9, 2018 and has traded since January 2019, and the MOC
// governance token's generation event was April 26, 2021 — both well before
// the cutoff. So the product sits inside an already-tokenized ecosystem with
// two live pre-cutoff tokens that govern and power it; it does not have a
// forthcoming token to launch. That is the documented rule applied to the
// product's own ecosystem, not a loose governance-token link.
//
// THE LIMITATION, STATED PLAINLY: the target is "already has a token", a
// cross-sectional status label — not "will launch a token". The snapshot
// carries no launch dates, so nothing here is an empirically validated
// forecast of future launches. The fitted odds are a proxy score for
// tokenization: protocols that look like past token-havers score higher.
// Grouped, nested validation and top-10 stability reduce leakage and
// overfitting, but they cannot turn this proxy label into evidence of
// future-launch performance. The ranking results on this page must be read
// with that limitation beside them, not as a prediction of who launches next.
//
// Expected value = curve value x growth nudge x shipped board score. The
// board's implied_value_usd IS that expected value, and rows are ranked by
// it: a giant protocol that almost never launches a token should not outrank
// a smaller one that usually does. Every row carries the decomposition (curve
// value, fitted odds, board score) so the ranking can be checked, not just
// trusted.
//
// Evidence: the same fits are re-run on deterministic 5-fold splits of the
// snapshot (held-out AUC and Brier for the odds, on all 624 rows and on the
// 442 board-eligible rows separately, with per-fold spread and three seed
// variants, plus bootstrap 95% confidence intervals), on grouped splits
// (protocol families kept together), walk-forward (fit on pre-2025 listings
// plus imputed-legacy rows, tested on dated 2025 listings), and on one
// strictly untouched final holdout, locked before any feature code was
// written (seed 11, fold 0, n=108), evaluated exactly once with the final
// model. An EV-ranking backtest on the 442 eligible rows (top-k precision,
// NDCG, top-10 stability across folds) is reported against three baselines:
// category rate, age alone, and the previous model's score, for both the
// raw fitted model and the shipped model. Rank ranges come from 16 bootstrap
// refits of the curve with a fixed seed. The top-10 stability backtest ranks
// the 180 eligible board rows (the ranked opportunities); the 4 coverage-only
// rows sit at $1 under every refit and cannot enter a top 10. The EV backtest
// itself is a diagnostic of the fitted and shipped MODELS on the 442 eligible
// rows, computed before the eligibility rule is applied at board-construction
// time; the audit changes which rows the board shows, never the model the
// backtest measures. All of it is computed here, from this snapshot, at run
// time; nothing is a hardcoded number from outside.
//
// Farm plans: six steps per row, derived from the protocol's own category,
// chains, TVL and age. Each step states its cost and time. The economics are
// costed: gas per transaction from the protocol's first chain, capital by TVL
// tier, hours summed from the steps, and a breakeven farmer count — how many
// farmers could split a 5%-of-value airdrop before the gas stops paying. The
// verdict (FARM / WATCH / SKIP) follows from that count against stated
// thresholds. The 5% share is an assumption, printed on the dashboard.

export const MODEL_VERSION = 'radar-6';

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
  raw_launch_odds: number;
  ineligible: boolean;
  eligibility_reason: string | null;
  current_status: string | null;
  snapshot_verdict: 'FARM' | 'WATCH' | 'SKIP' | null;
  row_status: string | null;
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
  raw_launch_odds: number;
  ineligible: boolean;
  eligibility_reason: string | null;
  current_status: string | null;
  snapshot_verdict: 'FARM' | 'WATCH' | 'SKIP' | null;
  row_status: string | null;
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
  odds_auc_heldout_pooled: number;
  odds_auc_heldout_ci_lo: number;
  odds_auc_heldout_ci_hi: number;
  odds_auc_shipped_heldout: number;
  odds_brier_shipped_heldout: number;
  odds_n: number;
  odds_auc_heldout_board: number;
  odds_brier_heldout_board: number;
  odds_auc_sd: number;
  odds_auc_seed_lo: number;
  odds_auc_seed_hi: number;
  odds_fold_aucs: number[];
  odds_fold_briers: number[];
  odds_grouped_auc: number;
  odds_grouped_brier: number;
  odds_walkforward_auc: number;
  odds_walkforward_brier: number;
  odds_walkforward_train: number;
  odds_walkforward_test: number;
  odds_holdout_auc: number;
  odds_holdout_brier: number;
  odds_holdout_n: number;
  odds_holdout_ci_lo: number;
  odds_holdout_ci_hi: number;
  odds_holdout_shipped_auc: number;
  odds_holdout_shipped_brier: number;
  ev_top10_precision: number;
  ev_top25_precision: number;
  ev_top50_precision: number;
  ev_ndcg25: number;
  ev_lift_top10: number;
  ev_base_rate: number;
  ev_base_top10_precision: number;
  ev_base_top25_precision: number;
  ev_base_ndcg25: number;
  ev_cat_top10_precision: number;
  ev_cat_top25_precision: number;
  ev_cat_ndcg25: number;
  ev_age_top10_precision: number;
  ev_age_top25_precision: number;
  ev_age_ndcg25: number;
  ev_top10_stability: number;
  ev_raw_top10_precision: number;
  ev_raw_top25_precision: number;
  ev_raw_top50_precision: number;
  ev_raw_ndcg25: number;
  ev_raw_top10_stability: number;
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
    ineligible: number;
    ineligible_removed: number;
    ineligible_coverage: number;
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

// ---------------------------------------------------------------- small helpers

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

/**
 * The same fold shape with a different seed mixed in: the per-character weight
 * shifts by seed * 13, so the partition genuinely changes (adding a constant to
 * the hash would only relabel the folds). Seed 0 is exactly foldOf.
 */
function foldOfSeed(slug: string, seed: number): number {
  let h = 0;
  for (let i = 0; i < slug.length; i++) h += slug.charCodeAt(i) * (i + 7 + seed * 13);
  return h % 5;
}

/** Grouped folds: protocols sharing a slug's first segment stay in one fold. */
function groupFoldOf(slug: string): number {
  const key = slug.split('-')[0]!;
  let h = 0;
  for (let i = 0; i < key.length; i++) h += key.charCodeAt(i) * (i + 7);
  return h % 5;
}

/**
 * The strictly untouched final holdout, locked before any radar-4 feature code
 * was written: fold 0 of the seed-11 split (n=108 on the 624 odds rows;
 * slug-list sha256 prefix 966d5c1ab0c208f1). It is evaluated exactly once,
 * after the feature set is frozen, and never re-partitioned. Holdout rows do
 * take part in the 5-fold cross-validation used for feature selection, so this
 * is a locked single split evaluated once, not a fully independent
 * replication — the dossier says so.
 */
const HOLDOUT_SEED = 11;
function isHoldout(slug: string): boolean {
  return foldOfSeed(slug, HOLDOUT_SEED) === 0;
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

function sampleSd(xs: number[]): number {
  if (xs.length < 2) return 0;
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, x) => a + (x - m) * (x - m), 0) / (xs.length - 1));
}

function sigmoid(z: number): number {
  const c = clamp(z, -30, 30);
  return 1 / (1 + Math.exp(-c));
}

/** Rank-based AUC with ties counted a half win. */
function auc(scores: number[], labels: number[]): number {
  const n = scores.length;
  const order = scores.map((_, i) => i).sort((a, b) => scores[a]! - scores[b]!);
  const ranks = new Array<number>(n).fill(0);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && scores[order[j + 1]!] === scores[order[i]!]) j++;
    const avg = (i + 1 + (j + 1)) / 2;
    for (let k = i; k <= j; k++) ranks[order[k]!] = avg;
    i = j + 1;
  }
  let pos = 0;
  let rankSum = 0;
  for (let k = 0; k < n; k++) {
    if (labels[k] === 1) {
      pos++;
      rankSum += ranks[k]!;
    }
  }
  const neg = n - pos;
  if (pos === 0 || neg === 0) return 0.5;
  return (rankSum - (pos * (pos + 1)) / 2) / (pos * neg);
}

function brier(scores: number[], labels: number[]): number {
  return scores.length === 0 ? 0 : mean(scores.map((s, i) => (s - labels[i]!) * (s - labels[i]!)));
}

/**
 * Bootstrap 95% confidence interval for an AUC, from resampled (score, label)
 * pairs with a fixed seed, so the interval is deterministic across runs.
 * 2000 resamples; the 2.5th and 97.5th percentiles of the resampled AUCs.
 */
function aucCI(scores: number[], labels: number[], seed: number): { lo: number; hi: number } {
  const n = scores.length;
  const rng = mulberry32(seed);
  const boots: number[] = [];
  for (let b = 0; b < 2000; b++) {
    const s: number[] = [];
    const l: number[] = [];
    for (let i = 0; i < n; i++) {
      const j = Math.floor(rng() * n);
      s.push(scores[j]!);
      l.push(labels[j]!);
    }
    boots.push(auc(s, l));
  }
  boots.sort((a, b) => a - b);
  return { lo: boots[Math.floor(0.025 * (boots.length - 1))]!, hi: boots[Math.ceil(0.975 * (boots.length - 1))]! };
}

/** Indices of rows sorted by score descending, ties broken by slug for determinism. */
function rankOrder(scores: number[], slugs: string[]): number[] {
  return scores
    .map((_, i) => i)
    .sort((a, b) => scores[b]! - scores[a]! || (slugs[a]! < slugs[b]! ? -1 : slugs[a]! > slugs[b]! ? 1 : 0));
}

function topKPrecision(order: number[], labels: number[], k: number): number {
  const top = order.slice(0, k);
  if (top.length === 0) return 0;
  return top.reduce((s, i) => s + labels[i]!, 0) / top.length;
}

function ndcgAt(order: number[], labels: number[], k: number): number {
  const top = order.slice(0, k);
  let dcg = 0;
  for (let i = 0; i < top.length; i++) dcg += labels[top[i]!]! / Math.log2(i + 2);
  const ideal = [...labels].sort((a, b) => b - a).slice(0, k);
  let idcg = 0;
  for (let i = 0; i < ideal.length; i++) idcg += ideal[i]! / Math.log2(i + 2);
  return idcg === 0 ? 0 : dcg / idcg;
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

/**
 * Whether a protocol belongs to the population the board draws from, ignoring
 * token status: non-CEX, non-versioned, not excluded. The 442 rows that pass
 * this test are the board-eligible population the P0 diagnostic is measured on.
 */
export function isBoardEligible(p: SnapshotProtocol): boolean {
  return p.category !== 'CEX' && !isVersioned(p) && !isExcluded(p);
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

// ---------------------------------------------------------------- curve fit

export interface CurveFit {
  a: number;
  b: number;
  r2: number;
  residSd: number;
  heldoutMedian: number;
  heldoutGeo: number;
  heldoutWithin2x: number;
  heldoutWithin5x: number;
  walkforwardMedian: number;
  walkforwardTrain: number;
  walkforwardTest: number;
}

/**
 * A Huber robust regression of log10(market cap) on log10(TVL) over the
 * launched peers. OLS start, then 50 IRLS iterations with a MAD-based scale:
 * each row's weight is 1 inside k = 1.345 * 1.4826 * MAD(residuals) and
 * k / |residual| outside it, so a few giant outliers cannot drag the curve.
 */
function huberFit(rows: SnapshotProtocol[]): { a: number; b: number; r2: number; residSd: number } {
  if (rows.length === 0) throw new SnapshotError('no launched peers to fit the curve');
  const xs = rows.map((p) => Math.log10(p.tvl_usd));
  const ys = rows.map((p) => Math.log10(p.mcap_usd!));
  const n = xs.length;
  const ols = (ws: number[]): { a: number; b: number } => {
    const sw = ws.reduce((s, w) => s + w, 0);
    const mwx = xs.reduce((s, x, i) => s + ws[i]! * x, 0) / sw;
    const mwy = ys.reduce((s, y, i) => s + ws[i]! * y, 0) / sw;
    const b =
      xs.reduce((s, x, i) => s + ws[i]! * (x - mwx) * (ys[i]! - mwy), 0) /
      xs.reduce((s, x, i) => s + ws[i]! * (x - mwx) * (x - mwx), 0);
    return { a: mwy - b * mwx, b };
  };
  let fit = ols(new Array<number>(n).fill(1));
  for (let it = 0; it < 50; it++) {
    const res = ys.map((y, i) => y - (fit.a + fit.b * xs[i]!));
    const med = median(res);
    const mad = median(res.map((r) => Math.abs(r - med)));
    const scale = Math.max(1.4826 * mad, 1e-6);
    const k = 1.345 * scale;
    const w = res.map((r) => (Math.abs(r) <= k ? 1 : k / Math.abs(r)));
    fit = ols(w);
  }
  const res = ys.map((y, i) => y - (fit.a + fit.b * xs[i]!));
  const ssRes = res.reduce((s, r) => s + r * r, 0);
  const my = mean(ys);
  const ssTot = ys.reduce((s, y) => s + (y - my) * (y - my), 0);
  return { a: fit.a, b: fit.b, r2: ssTot === 0 ? 0 : 1 - ssRes / ssTot, residSd: pstdev(res) };
}

/**
 * The curve's held-out quality, in log10 error: the same split used for the
 * odds models, fit on four fifths, scored on the fifth. A 0.1 log error is
 * about a 25% value miss, so 0.87 residual spread means a typical protocol's
 * curve value can be off by an order of magnitude — the dashboard prints the
 * curve value and its residual spread side by side.
 */
function curveHeldout(
  peers: SnapshotProtocol[],
): { median: number; geo: number; within2x: number; within5x: number } {
  const foldErrors: number[] = [];
  for (let f = 0; f < 5; f++) {
    const train = peers.filter((p) => foldOf(p.slug) !== f);
    const test = peers.filter((p) => foldOf(p.slug) === f);
    const { a, b } = huberFit(train);
    for (const p of test) {
      foldErrors.push(Math.abs(Math.log10(Math.max(p.mcap_usd ?? 1, 1)) - (a + b * Math.log10(Math.max(p.tvl_usd, 1)))));
    }
  }
  const medianErr = median(foldErrors);
  const geo = Math.pow(10, mean(foldErrors));
  const within2x = foldErrors.filter((e) => e < Math.log10(2)).length / foldErrors.length;
  const within5x = foldErrors.filter((e) => e < Math.log10(5)).length / foldErrors.length;
  return { median: Math.pow(10, medianErr), geo, within2x, within5x };
}

/**
 * The curve's walk-forward check, in log10 error: fit on protocols listed
 * before 2025, scored on the ones listed after 2025 (only launched peers
 * count here, and only those with a known listing date).
 */
function curveWalkforward(peers: SnapshotProtocol[]): { median: number; train: number; test: number } {
  const train = peers.filter((p) => p.listed_at !== null && p.listed_at < '2025-01-01');
  const test = peers.filter((p) => p.listed_at !== null && p.listed_at >= '2025-01-01');
  if (train.length === 0 || test.length === 0) return { median: 0, train: train.length, test: test.length };
  const { a, b } = huberFit(train);
  const errors = test.map((p) =>
    Math.abs(Math.log10(Math.max(p.mcap_usd ?? 1, 1)) - (a + b * Math.log10(Math.max(p.tvl_usd, 1)))),
  );
  return { median: Math.pow(10, median(errors)), train: train.length, test: test.length };
}

/** The curve: a Huber fit of log10(market cap) on log10(TVL), plus its
 * held-out and walk-forward error, in log10 units.
 */
export function curvePeers(snapshot: Snapshot): SnapshotProtocol[] {
  return snapshot.protocols.filter(
    (p) => !isPreToken(p) && p.mcap_usd !== null && p.mcap_usd > 0 && p.category !== 'CEX' && !isVersioned(p),
  );
}

export function fitCurve(peers: SnapshotProtocol[]): CurveFit {
  const { a, b, r2, residSd } = huberFit(peers);
  const held = curveHeldout(peers);
  const wf = curveWalkforward(peers);
  return {
    a,
    b,
    r2,
    residSd,
    heldoutMedian: held.median,
    heldoutGeo: held.geo,
    heldoutWithin2x: held.within2x,
    heldoutWithin5x: held.within5x,
    walkforwardMedian: wf.median,
    walkforwardTrain: wf.train,
    walkforwardTest: wf.test,
  };
}

/** A protocol's curve value at its TVL: the fitted size curve read at that TVL. */
export function curveValue(fit: CurveFit, tvl: number): number {
  return Math.pow(10, fit.a + fit.b * Math.log10(Math.max(tvl, 1)));
}

const GROWTH_WEIGHT = 0.2;
const GROWTH_FLOOR = -40;
const GROWTH_CAP = 60;

/** 7-day TVL growth in percent, clamped to the band the curve nudge uses. */
export function growthPct(p: SnapshotProtocol): number {
  return clamp(finite(p.change_7d, 0), GROWTH_FLOOR, GROWTH_CAP);
}

/** The curve nudge: 7-day growth moves the curve value by up to 12% either way. */
function growthMultiplier(p: SnapshotProtocol): number {
  return 1 + (growthPct(p) / 100) * GROWTH_WEIGHT;
}

// ---------------------------------------------------------------- odds model

/**
 * Fixed baseline for a missing listing date: 2021-06-01. The missing rows are
 * legacy protocols whose listed_at was never backfilled; a single transparent
 * number encodes that hypothesis. A protocol imputed to 2021-06-01 is 5.45
 * years old at the snapshot date, which is why the maturity decay below is
 * essential: without it the logit reads old age as more exposure to tokenize.
 */
const MISSING_LISTED_AT = '2021-06-01';

/** Effective listing date: the real one, or the fixed 2021-06-01 baseline. */
export function effectiveListedAt(p: SnapshotProtocol): string {
  return p.listed_at ?? MISSING_LISTED_AT;
}

/** Age in years from the effective listing date (imputed where missing), capped at 4 years. */
export function ageYears(asOf: string, p: SnapshotProtocol): number {
  const d = ageDays(asOf, effectiveListedAt(p));
  return d === null ? 0 : Math.min(d, 1460) / 365;
}

/** Uncapped age in years from the effective listing date; the decay reads this. */
export function ageYearsUncapped(asOf: string, p: SnapshotProtocol): number {
  const d = ageDays(asOf, effectiveListedAt(p));
  return d === null ? 0 : d / 365;
}

/** Age in years as radar-3 read it: a missing listing date counts as 1 year. */
function ageYearsRadar3(asOf: string, p: SnapshotProtocol): number {
  const d = ageDays(asOf, p.listed_at);
  return d === null ? 1 : Math.min(d, 1460) / 365;
}

/**
 * Maturity decay, a disclosed prior, not a fitted parameter: after the
 * 24-month launch window closes, the shipped board score decays by
 * exp(-0.16 * (age_years - 2)). The constant is calibrated so a 5.5-year-old
 * pre-token protocol lands near a 0.55 board score. A protocol that has
 * survived years without a token is evidence against launching soon — the
 * decay corrects the survivorship inversion the fitted logit inherits from
 * the label.
 */
const MATURITY_DECAY_K = 0.16;
export function maturityDecay(asOf: string, p: SnapshotProtocol): number {
  const a = ageYearsUncapped(asOf, p);
  return Math.exp(-MATURITY_DECAY_K * Math.max(0, a - 2));
}

/**
 * Domain overrides, a disclosed rule, not a cheat sheet: protocols whose
 * architecture precludes a native token — base settlement or asset-issuance
 * chains with no native token by design — are scored at one tenth of their
 * fitted odds. The criterion is stated in the dossier and the method text;
 * the protocols meeting it are named there. Today that is Lightning Network
 * (a Bitcoin layer-2 payment network) and Noble (a Cosmos asset-issuance
 * chain whose fees are paid in the assets it issues).
 */
const OVERRIDE_SLUGS = new Set(['lightning-network', 'noble']);
const OVERRIDE_HAIRCUT = 0.1;
export function overrideHaircut(slug: string): number {
  return OVERRIDE_SLUGS.has(slug) ? OVERRIDE_HAIRCUT : 1;
}

/**
 * Eligibility audit, radar-6: every board row whose tracked project had
 * already launched its own native or governance token by November 14, 2026,
 * the snapshot date — or sits inside an already-tokenized ecosystem whose
 * tokens govern and power it — verified by web search (2026-12-10) against
 * the project's own record. The four watchlist slugs stay on the board as
 * coverage-only rows (the gate requires every watchlist slug); the other
 * fourteen are removed outright. Each reason names the token and the date it
 * went live, so the cutoff can be checked row by row. See the model header
 * and the dashboard's method text for the rule and the ledger.
 */
const INELIGIBLE: ReadonlyMap<string, string> = new Map([
  ['hive-protocol', "B² Network's Hive BTC-staking product (chain: BSquared); the network's B2 token generation event was Apr 30, 2025, trading the same day."],
  ['katana-pre-launch', 'Katana chain pre-deposits; KAT minted in 2025, transferable and trading from Mar 18, 2026.'],
  ['xion-finance', 'Is the Xion chain itself; XION launched Dec 5, 2024 (rebranded Verona, ticker VERONA, Jun 17, 2026 — same token, 1:1 swap).'],
  ['plasma-one', "Plasma's own neobank/card product; XPL launched Sep 25, 2025."],
  ['rif-on-chain', 'Shares Money on Chain’s MOC-governed smart-contract ecosystem; RIF has traded since Jan 2019 (token deployed Nov 9, 2018) and the MOC governance token generation event was Apr 26, 2021.'],
  ['solv-strategies', "Solv Protocol's strategies; SOLV trading since Jan 17, 2025."],
  ['bouncebit-prime', "BounceBit's Prime product; BB mainnet and listing May 13, 2024."],
  ['kava-mint', "Kava's CDP; KAVA sold on Binance Launchpad Oct 23–25, 2019, mainnet Nov 5, 2019."],
  ['manta-cedefi', "Manta's CeDeFi product; MANTA trading since Jan 18, 2024."],
  ['bitlayer-ybtc-family', 'Bitlayer’s YBTC product; BTR token generation event Aug 27, 2025.'],
  ['plume-vaults', 'Plume’s vaults; PLUME token generation event Jan 21, 2025.'],
  ['bittensor-dtao', "Bittensor's dTAO mechanism; TAO mainnet Mar 2023."],
  ['xrpl-dex', "XRP Ledger's native DEX; XRP created at the ledger's genesis Jun 2, 2012."],
  ['stellar-dex', "Stellar's native DEX; XLM created at Stellar's launch Jul 31, 2014."],
  ['stellar-amm', "Stellar's native AMM; XLM created at Stellar's launch Jul 31, 2014."],
  ['stellar-defi-hub', "Stellar's DeFi hub; XLM created at Stellar's launch Jul 31, 2014."],
  ['gmx-solana', "GMX's Solana deployment; GMX launched on Arbitrum Sep 1, 2021, token trading Sep 6, 2021."],
  ['mezo-earn', "Mezo's Earn product; MEZO token generation event Apr 1, 2026, trading on major exchanges."],
]);
/** Watchlist slugs in the audit: the gate forces them onto the board, so they stay as coverage-only rows. */
const INELIGIBLE_COVERAGE = new Set(['hive-protocol', 'plume-vaults', 'bittensor-dtao', 'mezo-earn']);
/** Audit rows removed from the board outright: every ineligible slug except the four coverage rows. */
const INELIGIBLE_REMOVED: ReadonlySet<string> = new Set(
  [...INELIGIBLE.keys()].filter((s) => !INELIGIBLE_COVERAGE.has(s)),
);
export function isIneligible(slug: string): boolean {
  return INELIGIBLE.has(slug);
}
export function eligibilityReason(slug: string): string | null {
  return INELIGIBLE.get(slug) ?? null;
}

/**
 * Post-snapshot status flags, radar-6: rows that were snapshot-eligible as
 * of November 14, 2026 but have a token as of today. This is an annotation
 * only — it never changes a row's score, rank, or board value. Extended
 * Perps is the one row the cutoff rule restored: XTEN's token generation
 * event was Nov 30, 2026, sixteen days after the snapshot, so the row is
 * ranked normally on its snapshot record and its current status is flagged
 * separately in its board row, detail view and ledger.
 */
const POST_SNAPSHOT_STATUS: ReadonlyMap<string, string> = new Map([
  ['extended-perps', 'XTEN token generation event Nov 30, 2026 — after the Nov 14, 2026 snapshot cutoff. Snapshot-eligible as of Nov 14, 2026; ranked on its snapshot record. Current status: has a token.'],
]);
export function postSnapshotStatus(slug: string): string | null {
  return POST_SNAPSHOT_STATUS.get(slug) ?? null;
}

/**
 * The one-line row status shown in the board row itself, radar-6 patch: a
 * reader must see, without opening the detail view, that the launch already
 * happened. Same annotation as POST_SNAPSHOT_STATUS, shorter and actionable.
 */
const POST_SNAPSHOT_ROW_STATUS: ReadonlyMap<string, string> = new Map([
  ['extended-perps', 'Token launched Nov 30 — do not farm now'],
]);
export function postSnapshotRowStatus(slug: string): string | null {
  return POST_SNAPSHOT_ROW_STATUS.get(slug) ?? null;
}

/** The shipped board score: fitted odds, maturity decay, then the override haircut. */
export function shippedOdds(asOf: string, p: SnapshotProtocol, fittedOdds: number): number {
  return fittedOdds * maturityDecay(asOf, p) * overrideHaircut(p.slug);
}

/** 7-day TVL growth, clamped to the same band the curve nudge uses. */
function growthClamped(p: SnapshotProtocol): number {
  return clamp(finite(p.change_7d ?? 0, 0) / 100, -0.6, 1.2);
}

/** The six chains with the widest coverage in the snapshot get their own dummy. */
const CHAIN_DUMMIES = ['Ethereum', 'Solana', 'Bitcoin', 'Base', 'Arbitrum', 'Binance'];

/** The twelve largest categories get their own dummy; the rest share the baseline. */
const CATEGORY_DUMMIES = [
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

/**
 * The fitted feature set, frozen for radar-4. One vector per protocol:
 * log TVL, log1p(age) with age capped at 4 years, 7-day growth, log1p(chain
 * count), TVL velocity; three age-band dummies (<1y, 1-2y, 2-3y); an inflow
 * flag (growth above 20% and TVL above $10M); dummies for the six largest
 * chains; three chain-affinity indicators (EVM-only, Solana-only, three or
 * more chains); and a dummy for each of the twelve largest categories.
 * There is no missing-date flag: missing listed_at is imputed to 2021-06-01.
 * The R2 sweet-spot feature was tested as a fitted feature and dropped — its
 * fitted weight came out negative, penalizing the young high-TVL rows it was
 * meant to boost; the survivorship fix is carried by the maturity decay
 * instead. The P9 smoothed target encoding was tested and dropped — it cost
 * AUC on every split.
 */
function features(asOf: string, p: SnapshotProtocol): number[] {
  const age = ageYears(asOf, p);
  const tvl = p.tvl_usd;
  const growth = growthClamped(p);
  const chains = p.chains;
  const evm = new Set([
    'Ethereum', 'Arbitrum', 'Base', 'Optimism', 'Polygon', 'BSC', 'BNB Chain',
    'Avalanche', 'zkSync Era', 'Linea', 'Scroll', 'Mantle', 'Blast', 'Berachain',
  ]);
  const evmOnly = chains.length > 0 && chains.every((c) => evm.has(c));
  const solOnly = chains.length === 1 && chains[0] === 'Solana';
  const multi = chains.length >= 3 ? 1 : 0;
  const rawGrowth = finite(p.change_7d ?? 0, 0);
  const velocity = Math.sign(rawGrowth) * Math.log1p(Math.abs(rawGrowth)) * (Math.log10(Math.max(tvl, 1)) / 10);
  const inflow = rawGrowth > 20 && tvl > 10_000_000 ? 1 : 0;
  const cont = [Math.log10(Math.max(tvl, 1)), Math.log1p(age), growth, Math.log1p(chains.length), velocity];
  const bands = [age < 1 ? 1 : 0, age >= 1 && age < 2 ? 1 : 0, age >= 2 && age < 3 ? 1 : 0];
  const chainD = CHAIN_DUMMIES.map((c) => (chains.includes(c) ? 1 : 0));
  const affinity = [evmOnly ? 1 : 0, solOnly ? 1 : 0, multi];
  const catD = CATEGORY_DUMMIES.map((c) => (p.category === c ? 1 : 0));
  return [...cont, ...bands, inflow, ...chainD, ...catD, ...affinity];
}

/** The radar-3 spec, kept only as the current-score baseline for the EV backtest. */
function featuresRadar3(asOf: string, p: SnapshotProtocol): number[] {
  const age = ageYearsRadar3(asOf, p);
  const tvl = p.tvl_usd;
  const growth = growthClamped(p);
  const chains = p.chains;
  const cont = [Math.log10(Math.max(tvl, 1)), Math.log1p(age), growth, Math.log1p(chains.length)];
  const bands = [age < 1 ? 1 : 0, age >= 1 && age < 2 ? 1 : 0, age >= 2 && age < 3 ? 1 : 0];
  const chainD = CHAIN_DUMMIES.map((c) => (chains.includes(c) ? 1 : 0));
  const catD = CATEGORY_DUMMIES.map((c) => (p.category === c ? 1 : 0));
  const missing = p.listed_at === null ? 1 : 0;
  return [...cont, ...bands, ...chainD, ...catD, missing];
}

/** The age-only baseline for the EV backtest: one linear age term, nothing else. */
function featuresAgeOnly(asOf: string, p: SnapshotProtocol): number[] {
  return [ageYearsRadar3(asOf, p)];
}

/** Feature names for the radar-4 vector, in the same order features() returns them. */
const FEATURE_NAMES = [
  'log TVL',
  'log age',
  '7d growth',
  'log chains',
  'TVL velocity',
  'age < 1y',
  'age 1–2y',
  'age 2–3y',
  'inflow',
  ...CHAIN_DUMMIES.map((c) => `chain: ${c}`),
  ...CATEGORY_DUMMIES.map((c) => `category: ${c}`),
  'affinity: EVM-only',
  'affinity: Solana-only',
  'affinity: multi-chain',
];

/** Standardization of the continuous block only; dummies are left as 0/1. */
function standardize(rows: number[][], nCont: number): { rows: number[][]; mean: number[]; sd: number[] } {
  const mus: number[] = [];
  const sds: number[] = [];
  for (let j = 0; j < nCont; j++) {
    const col = rows.map((r) => r[j]!);
    mus.push(mean(col));
    const s = pstdev(col);
    sds.push(s < 1e-9 ? 1 : s);
  }
  const out = rows.map((r) => r.map((v, j) => (j < nCont ? (v - mus[j]!) / sds[j]! : v)));
  return { rows: out, mean: mus, sd: sds };
}

function applyStandardize(rows: number[][], mean: number[], sd: number[], nCont: number): number[][] {
  return rows.map((r) => r.map((v, j) => (j < nCont ? (v - mean[j]!) / sd[j]! : v)));
}

/**
 * The regularized logistic regression: L2 penalty 1.0, no intercept, full
 * batch gradient descent, learning rate 0.3, 1500 iterations, deterministic.
 * The odds model's fit has no intercept: with a heavily positive token rate
 * the intercept would inflate every protocol's odds. This is a deliberate
 * modeling choice, printed in the dashboard so it can be checked.
 */
function fitLogit(X: number[][], y: number[]): number[] {
  const n = X.length;
  const d = X[0]!.length;
  const w = new Array<number>(d).fill(0);
  const lr = 0.3;
  const lambda = 1.0;
  for (let iter = 0; iter < 1500; iter++) {
    const grad = new Array<number>(d).fill(0);
    for (let i = 0; i < n; i++) {
      const z = X[i]!.reduce((s, v, j) => s + v * w[j]!, 0);
      const err = sigmoid(z) - y[i]!;
      for (let j = 0; j < d; j++) grad[j]! += err * X[i]![j]!;
    }
    for (let j = 0; j < d; j++) w[j] = w[j]! - (lr * (grad[j]! / n + (lambda / n) * w[j]!));
  }
  return w;
}

interface LogitModel {
  weights: number[];
  mu: number[];
  sd: number[];
  nCont: number;
  featureFn: (asOf: string, p: SnapshotProtocol) => number[];
}

/** Fit a logit model on training rows; the returned model carries its own standardization. */
function fitLogitModel(
  asOf: string,
  train: SnapshotProtocol[],
  featureFn: (asOf: string, p: SnapshotProtocol) => number[],
  nCont: number,
): LogitModel {
  const Xtr = train.map((p) => featureFn(asOf, p));
  const y = train.map((p) => (isPreToken(p) ? 0 : 1));
  const { rows, mean: m, sd: s } = standardize(Xtr, nCont);
  return { weights: fitLogit(rows, y), mu: m, sd: s, nCont, featureFn };
}

function predictWith(asOf: string, rows: SnapshotProtocol[], model: LogitModel): number[] {
  const X = applyStandardize(rows.map((p) => model.featureFn(asOf, p)), model.mu, model.sd, model.nCont);
  return X.map((row) => sigmoid(row.reduce((s, v, j) => s + v * model.weights[j]!, 0)));
}

/** Fit the odds model on training rows and score the given rows. */
function fitPredict(
  asOf: string,
  train: SnapshotProtocol[],
  score: SnapshotProtocol[],
  featureFn: (asOf: string, p: SnapshotProtocol) => number[],
  nCont: number,
): number[] {
  return predictWith(asOf, score, fitLogitModel(asOf, train, featureFn, nCont));
}

/** The shipped board-score model: radar-4 features fitted on the given rows. */
export function fitOdds(asOf: string, rows: SnapshotProtocol[]): LogitModel {
  return fitLogitModel(asOf, rows, features, 5);
}

/** One protocol's fitted odds under a fitted model. */
function launchOdds(asOf: string, p: SnapshotProtocol, model: LogitModel): number {
  return predictWith(asOf, [p], model)[0]!;
}

/** The two strongest pushes on one protocol's odds, as readable labels. */
function oddsContributions(asOf: string, p: SnapshotProtocol, model: LogitModel): { forLabel: string; againstLabel: string } {
  const [x] = applyStandardize([model.featureFn(asOf, p)], model.mu, model.sd, model.nCont);
  const parts = x!
    .map((v, j) => ({ name: FEATURE_NAMES[j]!, c: model.weights[j]! * v }))
    .sort((a, b) => b.c - a.c);
  const topFor = parts[0]!;
  const topAgainst = parts[parts.length - 1]!;
  const fmt = (part: { name: string; c: number }): string =>
    `${part.name} (${part.c >= 0 ? '+' : ''}${round4(part.c)})`;
  return { forLabel: fmt(topFor), againstLabel: fmt(topAgainst) };
}

/** Out-of-fold scores for a feature set, using the same 5-fold split. */
function oofScores(
  asOf: string,
  rows: SnapshotProtocol[],
  featureFn: (asOf: string, p: SnapshotProtocol) => number[],
  nCont: number,
  foldFn: (slug: string) => number,
): number[] {
  const out = new Array<number>(rows.length).fill(0);
  for (let f = 0; f < 5; f++) {
    const train = rows.filter((p) => foldFn(p.slug) !== f);
    const testIdx = rows.map((p, i) => (foldFn(p.slug) === f ? i : -1)).filter((i) => i >= 0);
    const test = testIdx.map((i) => rows[i]!);
    const scores = fitPredict(asOf, train, test, featureFn, nCont);
    testIdx.forEach((idx, i) => {
      out[idx] = scores[i]!;
    });
  }
  return out;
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
const CI_SEED = 20261210;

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

/** Per-fold AUC/Brier from out-of-fold scores, plus the pooled OOF scores. */
function foldMetrics(
  scores: number[],
  labels: number[],
  folds: number[],
  filter?: (i: number) => boolean,
): { meanAuc: number; meanBrier: number; aucs: number[]; briers: number[] } {
  const aucs: number[] = [];
  const briers: number[] = [];
  for (let k = 0; k < 5; k++) {
    const idx = scores.map((_, i) => i).filter((i) => folds[i] === k && (filter === undefined || filter(i)));
    if (idx.length === 0) continue;
    aucs.push(auc(idx.map((i) => scores[i]!), idx.map((i) => labels[i]!)));
    briers.push(brier(idx.map((i) => scores[i]!), idx.map((i) => labels[i]!)));
  }
  return { meanAuc: mean(aucs), meanBrier: mean(briers), aucs, briers };
}

export function buildRadar(snapshot: Snapshot): BuiltRadar {
  const asOf = snapshot.as_of;
  const watchSet = new Set(snapshot.watchlist);
  const peers = curvePeers(snapshot);
  const fit = fitCurve(peers);

  // ---- odds validation suite (radar-4, frozen feature set) ----
  const oddsRows = snapshot.protocols.filter((p) => p.category !== 'CEX' && !isVersioned(p));
  const eligibleRows = oddsRows.filter((p) => isBoardEligible(p));
  const oddsLabels = oddsRows.map((p) => (isPreToken(p) ? 0 : 1));
  const folds = oddsRows.map((p) => foldOf(p.slug));
  const oddsModel = fitOdds(asOf, oddsRows);
  const oddsScores = predictWith(asOf, oddsRows, oddsModel);

  // Primary split (foldOf, seed 0), all rows and board-eligible rows, raw fitted model.
  const oof = oofScores(asOf, oddsRows, features, 5, (s) => foldOf(s));
  const primary = foldMetrics(oof, oddsLabels, folds);
  const primaryBoard = foldMetrics(oof, oddsLabels, folds, (i) => isBoardEligible(oddsRows[i]!));
  const pooledAuc = auc(oof, oddsLabels);
  const pooledCI = aucCI(oof, oddsLabels, CI_SEED);
  // Shipped model: the same OOF scores with the maturity decay and the
  // override haircut applied, so the shipped ranking's CV cost is visible.
  const oofShipped = oof.map((s, i) => shippedOdds(asOf, oddsRows[i]!, s));
  const primaryShipped = foldMetrics(oofShipped, oddsLabels, folds);
  // Seed variants 1 and 2: the range across the three seed means.
  const seedMeans: number[] = [primary.meanAuc];
  for (const seed of [1, 2]) {
    const s = oofScores(asOf, oddsRows, features, 5, (slug) => foldOfSeed(slug, seed));
    const f = oddsRows.map((p) => foldOfSeed(p.slug, seed));
    seedMeans.push(foldMetrics(s, oddsLabels, f).meanAuc);
  }
  // Grouped splits: protocol families kept together.
  const groupedOof = oofScores(asOf, oddsRows, features, 5, (s) => groupFoldOf(s));
  const grouped = foldMetrics(groupedOof, oddsLabels, oddsRows.map((p) => groupFoldOf(p.slug)));
  // Walk-forward odds, prespecified before any feature code: fit on
  // protocols with an effective listing date before 2025 (a missing listed_at
  // imputes to 2021-06-01, so imputed-legacy rows count as train), test on
  // dated protocols listed in 2025 or later. The decay is identity on the
  // test rows — every one is under two years old at the snapshot date — so
  // the raw fitted model and the shipped model score identically here.
  const wfTrain = oddsRows.filter((p) => effectiveListedAt(p) < '2025-01-01');
  const wfTest = oddsRows.filter((p) => p.listed_at !== null && p.listed_at >= '2025-01-01');
  let wfAuc = 0;
  let wfBrier = 0;
  if (wfTrain.length > 0 && wfTest.length > 0) {
    const wfScores = fitPredict(asOf, wfTrain, wfTest, features, 5);
    const wfLabels = wfTest.map((p) => (isPreToken(p) ? 0 : 1));
    wfAuc = auc(wfScores, wfLabels);
    wfBrier = brier(wfScores, wfLabels);
  }
  // The locked holdout, evaluated exactly once with the final model: fold 0
  // of the seed-11 split. It took part in the 5-fold cross-validation used
  // for feature selection, so it is a locked single split evaluated once,
  // not a fully independent replication.
  const holdRows = oddsRows.filter((p) => isHoldout(p.slug));
  const holdTrain = oddsRows.filter((p) => !isHoldout(p.slug));
  let holdAuc = 0;
  let holdBrier = 0;
  let holdCI = { lo: 0, hi: 0 };
  let holdShippedAuc = 0;
  let holdShippedBrier = 0;
  if (holdRows.length > 0 && holdTrain.length > 0) {
    const holdScores = fitPredict(asOf, holdTrain, holdRows, features, 5);
    const holdLabels = holdRows.map((p) => (isPreToken(p) ? 0 : 1));
    holdAuc = auc(holdScores, holdLabels);
    holdBrier = brier(holdScores, holdLabels);
    holdCI = aucCI(holdScores, holdLabels, CI_SEED + 1);
    const holdShipped = holdScores.map((s, i) => shippedOdds(asOf, holdRows[i]!, s));
    holdShippedAuc = auc(holdShipped, holdLabels);
    holdShippedBrier = brier(holdShipped, holdLabels);
  }

  // ---- EV-ranking backtest on the 442 board-eligible rows ----
  const eligLabels = eligibleRows.map((p) => (isPreToken(p) ? 0 : 1));
  const eligSlugs = eligibleRows.map((p) => p.slug);
  const baseRate = mean(eligLabels);
  const evOf = (odds: number[]): number[] =>
    eligibleRows.map((p, i) => curveValue(fit, p.tvl_usd) * growthMultiplier(p) * odds[i]!);
  const fittedElig = predictWith(asOf, eligibleRows, oddsModel);
  const shippedElig = fittedElig.map((s, i) => shippedOdds(asOf, eligibleRows[i]!, s));
  const evScores = evOf(shippedElig);
  const evOrder = rankOrder(evScores, eligSlugs);
  const evRawScores = evOf(fittedElig);
  const evRawOrder = rankOrder(evRawScores, eligSlugs);
  // Current-score baseline: the radar-3 model's EV on the same rows.
  const oldScores = fitPredict(asOf, oddsRows, eligibleRows, featuresRadar3, 4);
  const oldEvScores = evOf(oldScores);
  const oldEvOrder = rankOrder(oldEvScores, eligSlugs);
  // Age-only baseline: one linear age term, fitted on the eligible rows.
  const ageScores = fitPredict(asOf, eligibleRows, eligibleRows, featuresAgeOnly, 1);
  const ageOrder = rankOrder(ageScores, eligSlugs);
  // Category-rate baseline: out-of-fold category rates, ties broken by slug
  // (in-sample rates with a size tie-break flatter this baseline; the fair
  // version is out-of-fold with a neutral tie-break).
  const catScores = eligibleRows.map((_, i) => {
    const p = eligibleRows[i]!;
    let sum = 0;
    let n = 0;
    for (const q of eligibleRows) {
      if (foldOf(q.slug) === foldOf(p.slug)) continue;
      if (q.category === p.category) {
        sum += isPreToken(q) ? 0 : 1;
        n++;
      }
    }
    return n > 0 ? sum / n : baseRate;
  });
  const catOrder = eligibleRows
    .map((_, i) => i)
    .sort((a, b) => catScores[b]! - catScores[a]! || (eligSlugs[a]! < eligSlugs[b]! ? -1 : eligSlugs[a]! > eligSlugs[b]! ? 1 : 0));
  // Top-10 stability: refit on each fold's training rows, rank the board rows.
  // The population is the 180 eligible rows — the ranked opportunities. The
  // 4 coverage-only rows sit at $1 under every refit and cannot enter a top
  // 10, so they are out of this population by construction, not by choice.
  const boardRows = snapshot.protocols.filter((p) => isRankable(p) && !isIneligible(p.slug));
  const boardSlugs = boardRows.map((p) => p.slug);
  const stability = (ship: boolean): number => {
    const topSets: Set<string>[] = [];
    for (let k = 0; k < 5; k++) {
      const train = oddsRows.filter((p) => foldOf(p.slug) !== k);
      const s = fitPredict(asOf, train, boardRows, features, 5);
      const ev = boardRows.map((p, i) => {
        const o = ship ? shippedOdds(asOf, p, s[i]!) : s[i]!;
        return curveValue(fit, p.tvl_usd) * growthMultiplier(p) * o;
      });
      const order = rankOrder(ev, boardSlugs);
      topSets.push(new Set(order.slice(0, 10).map((i) => boardSlugs[i]!)));
    }
    const jaccards: number[] = [];
    for (let i = 0; i < topSets.length; i++) {
      for (let j = i + 1; j < topSets.length; j++) {
        const a = topSets[i]!;
        const b = topSets[j]!;
        let inter = 0;
        for (const s of a) if (b.has(s)) inter++;
        jaccards.push(inter / (a.size + b.size - inter));
      }
    }
    return mean(jaccards);
  };

  const validation: Validation = {
    curve_peers: peers.length,
    curve_a: round4(fit.a),
    curve_b: round4(fit.b),
    curve_r2: round4(fit.r2),
    curve_resid_sd: round4(fit.residSd),
    curve_heldout_median: round4(fit.heldoutMedian),
    curve_heldout_geo: round4(fit.heldoutGeo),
    curve_heldout_within2x: round4(fit.heldoutWithin2x),
    curve_heldout_within5x: round4(fit.heldoutWithin5x),
    walkforward_median: round4(fit.walkforwardMedian),
    walkforward_train: fit.walkforwardTrain,
    walkforward_test: fit.walkforwardTest,
    odds_auc: round4(auc(oddsScores, oddsLabels)),
    odds_brier: round4(brier(oddsScores, oddsLabels)),
    odds_auc_heldout: round4(primary.meanAuc),
    odds_brier_heldout: round4(primary.meanBrier),
    odds_auc_heldout_pooled: round4(pooledAuc),
    odds_auc_heldout_ci_lo: round4(pooledCI.lo),
    odds_auc_heldout_ci_hi: round4(pooledCI.hi),
    odds_auc_shipped_heldout: round4(primaryShipped.meanAuc),
    odds_brier_shipped_heldout: round4(primaryShipped.meanBrier),
    odds_n: oddsRows.length,
    odds_auc_heldout_board: round4(primaryBoard.meanAuc),
    odds_brier_heldout_board: round4(primaryBoard.meanBrier),
    odds_auc_sd: round4(sampleSd(primary.aucs)),
    odds_auc_seed_lo: round4(Math.min(...seedMeans)),
    odds_auc_seed_hi: round4(Math.max(...seedMeans)),
    odds_fold_aucs: primary.aucs.map(round4),
    odds_fold_briers: primary.briers.map(round4),
    odds_grouped_auc: round4(grouped.meanAuc),
    odds_grouped_brier: round4(grouped.meanBrier),
    odds_walkforward_auc: round4(wfAuc),
    odds_walkforward_brier: round4(wfBrier),
    odds_walkforward_train: wfTrain.length,
    odds_walkforward_test: wfTest.length,
    odds_holdout_auc: round4(holdAuc),
    odds_holdout_brier: round4(holdBrier),
    odds_holdout_n: holdRows.length,
    odds_holdout_ci_lo: round4(holdCI.lo),
    odds_holdout_ci_hi: round4(holdCI.hi),
    odds_holdout_shipped_auc: round4(holdShippedAuc),
    odds_holdout_shipped_brier: round4(holdShippedBrier),
    ev_top10_precision: round4(topKPrecision(evOrder, eligLabels, 10)),
    ev_top25_precision: round4(topKPrecision(evOrder, eligLabels, 25)),
    ev_top50_precision: round4(topKPrecision(evOrder, eligLabels, 50)),
    ev_ndcg25: round4(ndcgAt(evOrder, eligLabels, 25)),
    ev_lift_top10: round4(topKPrecision(evOrder, eligLabels, 10) / Math.max(baseRate, 1e-9)),
    ev_base_rate: round4(baseRate),
    ev_base_top10_precision: round4(topKPrecision(oldEvOrder, eligLabels, 10)),
    ev_base_top25_precision: round4(topKPrecision(oldEvOrder, eligLabels, 25)),
    ev_base_ndcg25: round4(ndcgAt(oldEvOrder, eligLabels, 25)),
    ev_cat_top10_precision: round4(topKPrecision(catOrder, eligLabels, 10)),
    ev_cat_top25_precision: round4(topKPrecision(catOrder, eligLabels, 25)),
    ev_cat_ndcg25: round4(ndcgAt(catOrder, eligLabels, 25)),
    ev_age_top10_precision: round4(topKPrecision(ageOrder, eligLabels, 10)),
    ev_age_top25_precision: round4(topKPrecision(ageOrder, eligLabels, 25)),
    ev_age_ndcg25: round4(ndcgAt(ageOrder, eligLabels, 25)),
    ev_top10_stability: round4(stability(true)),
    ev_raw_top10_precision: round4(topKPrecision(evRawOrder, eligLabels, 10)),
    ev_raw_top25_precision: round4(topKPrecision(evRawOrder, eligLabels, 25)),
    ev_raw_top50_precision: round4(topKPrecision(evRawOrder, eligLabels, 50)),
    ev_raw_ndcg25: round4(ndcgAt(evRawOrder, eligLabels, 25)),
    ev_raw_top10_stability: round4(stability(false)),
  };

  // Score every rankable protocol.
  interface Scored {
    p: SnapshotProtocol;
    age: number | null;
    curve: number;
    odds: number;
    fitted: number;
    ev: number;
    growth: number;
    growthMult: number;
  }
  // The eligibility audit applies here, at board-construction time: the
  // fourteen removed rows never reach the board, and the four coverage-only
  // rows are scored at 0 with implied value $1 — the launch already
  // happened, so the expected value of a future launch is nil, and $1 is
  // the gate's minimum positive whole-dollar value. Their fitted odds are
  // kept on the row so the audit's effect can be checked, not just trusted.
  // A restored row (Extended Perps) is scored normally: its token launched
  // after the snapshot cutoff, so as of the snapshot it was eligible.
  const scored: Scored[] = snapshot.protocols
    .filter((p) => isRankable(p) && !INELIGIBLE_REMOVED.has(p.slug))
    .map((p) => {
      const age = ageDays(asOf, p.listed_at);
      const curve = curveValue(fit, p.tvl_usd);
      const growth = growthPct(p);
      const growthMult = growthMultiplier(p);
      const fitted = launchOdds(asOf, p, oddsModel);
      const odds = isIneligible(p.slug) ? 0 : shippedOdds(asOf, p, fitted);
      const ev = isIneligible(p.slug) ? 1 : Math.max(1, Math.round(curve * growthMult * odds));
      return { p, age, curve, odds, fitted, ev, growth, growthMult };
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
    // Display-only patch, radar-6: a row with a post-snapshot status keeps
    // its computed verdict as the snapshot verdict, and the dashboard shows
    // SKIP as today's verdict instead. The farm economics, score, rank and
    // implied value are history and do not change.
    const rowStatus = postSnapshotRowStatus(s.p.slug);
    const { forLabel, againstLabel } = oddsContributions(asOf, s.p, oddsModel);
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
      raw_launch_odds: round4(s.fitted),
      ineligible: isIneligible(s.p.slug),
      eligibility_reason: eligibilityReason(s.p.slug),
      current_status: postSnapshotStatus(s.p.slug),
      snapshot_verdict: rowStatus ? verdict : null,
      row_status: rowStatus,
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
      ineligible: INELIGIBLE.size,
      ineligible_removed: INELIGIBLE_REMOVED.size,
      ineligible_coverage: INELIGIBLE_COVERAGE.size,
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
      raw_launch_odds: r.raw_launch_odds,
      ineligible: r.ineligible,
      eligibility_reason: r.eligibility_reason,
      current_status: r.current_status,
      snapshot_verdict: r.snapshot_verdict,
      row_status: r.row_status,
      implied_value_usd: r.implied_value_usd,
      rank_lo: r.rank_lo,
      rank_hi: r.rank_hi,
      watchlist: r.watchlist,
      verdict: r.row_status ? 'SKIP' : r.farm.verdict,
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
