// Token Radar dashboard: renders window.RADAR as a sortable board plus
// detail, live-token, ledger and method views. Routing by hash:
//   #board  #watchlist  #detail-<slug>  #live  #ledger  #method
'use strict';
const R = window.RADAR;
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

const money = (v) => {
  if (v === null || v === undefined) return '—';
  const a = Math.abs(v);
  if (a >= 1e9) return '$' + (v / 1e9).toFixed(2) + 'B';
  if (a >= 1e6) return '$' + (v / 1e6).toFixed(1) + 'M';
  if (a >= 1e3) return '$' + (v / 1e3).toFixed(1) + 'K';
  return '$' + Math.round(v);
};
const moneyFull = (v) => '$' + Math.round(v).toLocaleString('en-US');
const pct = (v) => (v === null || v === undefined ? '—' : (v > 0 ? '+' : '') + v.toFixed(1) + '%');
const ageStr = (d) => (d === null || d === undefined ? 'unknown' : d >= 365 ? (d / 365).toFixed(1) + 'y' : d + 'd');
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

function evidence() {
  const v = R.validation, c = R.counts;
  const cells = [
    [c.board, 'protocols ranked — the full watchlist plus every other rankable pre-token protocol'],
    [c.watchlist, 'on the watchlist (TVL ≥ $50M, no token, not a pool or wrapped product)'],
    [v.curve_b.toFixed(2), 'size-curve slope: log₁₀(mcap) = ' + v.curve_a + ' + ' + v.curve_b + '·log₁₀(TVL), fitted on ' + v.curve_peers + ' launched peers'],
    [v.curve_heldout_median + '×', 'held-out median predicted / actual mcap; ' + Math.round(v.curve_heldout_within2x * 100) + '% within 2×, ' + Math.round(v.curve_heldout_within5x * 100) + '% within 5×'],
    ['AUC ' + v.odds_auc_heldout, 'launch-odds held-out AUC (95% CI ' + v.odds_auc_heldout_ci_lo + '–' + v.odds_auc_heldout_ci_hi + '); shipped AUC ' + v.odds_auc_shipped_heldout + '; in-sample AUC ' + v.odds_auc + ' on ' + v.odds_n + ' protocols'],
    ['AUC ' + v.odds_auc_heldout_board, 'launch-odds held-out AUC on the 442 board-eligible rows (diagnostic only — an easier population than all ' + v.odds_n + ' rows; Brier ' + v.odds_brier_heldout_board + ')'],
    ['AUC ' + v.odds_holdout_auc, 'locked final holdout (seed 11, fold 0, n=' + v.odds_holdout_n + '): AUC ' + v.odds_holdout_auc + ', 95% CI ' + v.odds_holdout_ci_lo + '–' + v.odds_holdout_ci_hi + '; shipped ' + v.odds_holdout_shipped_auc + '. Locked before any feature code'],
    ['AUC ' + v.odds_walkforward_auc, 'walk-forward odds: fit on ' + v.odds_walkforward_train + ' rows with an effective listing date before 2025 (missing dates impute to 2021-06-01), test on ' + v.odds_walkforward_test + ' dated 2025 listings (Brier ' + v.odds_walkforward_brier + ')'],
    [v.ev_top10_precision.toFixed(2), 'EV backtest top-10 precision on 442 eligible rows, shipped model (NDCG@25 ' + v.ev_ndcg25 + ', lift ' + v.ev_lift_top10 + '×); raw model top-10 ' + v.ev_raw_top10_precision.toFixed(2) + ' / NDCG@25 ' + v.ev_raw_ndcg25 + '; top-10 stability ' + v.ev_top10_stability],
    ['proxy, not a forecast', 'the label is "already has a token", not "will launch": these odds score how much a protocol looks like past token-havers. Grouped and nested validation reduce leakage, but cannot turn this proxy label into evidence of future-launch performance.', 'warn'],
    [v.walkforward_median + '×', 'walk-forward: curve fitted pre-2025 predicts 2025 listings at this × actual (n=' + v.walkforward_test + ') — newer launches price richer'],
  ];
  $('#evidence').innerHTML = cells.map(([b, s, cls], i) =>
    `<div class="ev${i === 0 ? ' hot' : ''}${cls ? ' ' + cls : ''}"><b>${b}</b><span>${s}</span></div>`).join('');
  $('#method-numbers').textContent =
    `Size curve: log₁₀(mcap) = ${v.curve_a} + ${v.curve_b}·log₁₀(TVL) on ${v.curve_peers} launched peers, R² ${v.curve_r2}, residual spread ${v.curve_resid_sd} dex. ` +
    `Held out (5-fold): median predicted/actual ${v.curve_heldout_median}×, geometric mean ${v.curve_heldout_geo}×, ${Math.round(v.curve_heldout_within2x * 100)}% within 2×, ${Math.round(v.curve_heldout_within5x * 100)}% within 5×. ` +
    `Walk-forward (fit on ${v.walkforward_train} pre-2025 listings, test on ${v.walkforward_test} 2025 listings): median ${v.walkforward_median}×. ` +
    `Launch odds (radar-4: log TVL, log age + bands, 7-day growth, log chains + 6 dummies + 3 affinity indicators, inflow flag + velocity, 12 category dummies; missing listed_at imputed to 2021-06-01, no flag): AUC ${v.odds_auc} in-sample, ${v.odds_auc_heldout} held out (95% CI ${v.odds_auc_heldout_ci_lo}–${v.odds_auc_heldout_ci_hi}); Brier ${v.odds_brier} / ${v.odds_brier_heldout}. ` +
    `Shipped (fitted × decay exp(-0.16·max(0, age-2)) × overrides): held-out AUC ${v.odds_auc_shipped_heldout}, Brier ${v.odds_brier_shipped_heldout} — the drop is the decay demoting old protocols the proxy label rewards. ` +
    `Fold AUCs ${v.odds_fold_aucs.join(', ')} (sample SD ${v.odds_auc_sd}); seed means range ${v.odds_auc_seed_lo}–${v.odds_auc_seed_hi}; grouped folds AUC ${v.odds_grouped_auc} (Brier ${v.odds_grouped_brier}); walk-forward odds AUC ${v.odds_walkforward_auc} (Brier ${v.odds_walkforward_brier}); locked final holdout (seed 11, fold 0, n=${v.odds_holdout_n}) AUC ${v.odds_holdout_auc} (95% CI ${v.odds_holdout_ci_lo}–${v.odds_holdout_ci_hi}, Brier ${v.odds_holdout_brier}), shipped ${v.odds_holdout_shipped_auc}. ` +
    `Board-eligible diagnostic: AUC ${v.odds_auc_heldout_board}, Brier ${v.odds_brier_heldout_board} — a different, easier population, not evidence of matching other entries. ` +
    `EV backtest (442 eligible rows): shipped top-10 ${v.ev_top10_precision}, top-25 ${v.ev_top25_precision}, top-50 ${v.ev_top50_precision}, NDCG@25 ${v.ev_ndcg25}, lift ${v.ev_lift_top10}× over base rate ${v.ev_base_rate}; raw top-10 ${v.ev_raw_top10_precision}, top-25 ${v.ev_raw_top25_precision}, top-50 ${v.ev_raw_top50_precision}, NDCG@25 ${v.ev_raw_ndcg25}; baselines — category rate ${v.ev_cat_top10_precision} / ${v.ev_cat_ndcg25}, age-only ${v.ev_age_top10_precision} / ${v.ev_age_ndcg25}, previous model ${v.ev_base_top10_precision} / ${v.ev_base_ndcg25}; top-10 stability ${v.ev_top10_stability} (raw ${v.ev_raw_top10_stability}). ` +
    `Limitation, carried beside the ranking: the odds are a proxy score for tokenization, not an empirically validated forecast of future launches — the snapshot has no launch dates. ` +
    `Rank ranges are the 10th–90th percentile over 16 bootstrap refits of the curve.`;
  $('#foot-src').textContent = `Snapshot: ${esc(R.source)} · as of ${R.as_of} · floor ${money(R.floor_usd)} · ${c.protocols} protocols.`;
}

let sortKey = 'rank', sortDir = 1;
function rows() {
  const q = $('#q').value.trim().toLowerCase();
  const cat = $('#cat').value, ch = $('#chain').value, vd = $('#verdict').value, wl = $('#wl').checked;
  let list = R.rows.filter((r) =>
    (!q || r.name.toLowerCase().includes(q) || r.slug.includes(q)) &&
    (!cat || r.category === cat) && (!ch || r.chains.includes(ch)) &&
    (!vd || r.verdict === vd) && (!wl || r.watchlist));
  list = [...list].sort((a, b) => {
    const av = a[sortKey], bv = b[sortKey];
    if (av === null || av === undefined) return 1;
    if (bv === null || bv === undefined) return -1;
    const d = typeof av === 'string' ? av.localeCompare(bv) : av - bv;
    return d * sortDir || (a.rank - b.rank);
  });
  return list;
}
function renderBoard() {
  const list = rows();
  $('#count').textContent = list.length + ' of ' + R.rows.length + ' rows';
  $('#board-table tbody').innerHTML = list.map((r) => `<tr data-slug="${r.slug}">
    <td>${r.rank}</td>
    <td class="name">${esc(r.name)}${r.watchlist ? '<span class="wl">WATCHLIST</span>' : ''}<small>${esc(r.slug)}</small></td>
    <td class="cat">${esc(r.category || '—')}</td>
    <td class="mut">${esc(r.chains[0] || '—')}${r.chains.length > 1 ? ' +' + (r.chains.length - 1) : ''}</td>
    <td>${money(r.tvl_usd)}</td>
    <td class="${r.change_7d === null ? 'mut' : r.change_7d >= 0 ? 'pos' : 'neg'}">${pct(r.change_7d)}</td>
    <td>${ageStr(r.age_days)}</td>
    <td>${money(r.curve_value_usd)}</td>
    <td>${r.launch_odds.toFixed(2)}</td>
    <td class="num">${money(r.implied_value_usd)}</td>
    <td class="mut">${r.rank_lo === r.rank_hi ? r.rank_lo : r.rank_lo + '–' + r.rank_hi}</td>
    <td><span class="pill ${r.verdict}">${r.verdict}</span></td></tr>`).join('');
}
function fillFilters() {
  const cats = [...new Set(R.rows.map((r) => r.category).filter(Boolean))].sort();
  $('#cat').innerHTML = '<option value="">All categories</option>' + cats.map((c) => `<option>${esc(c)}</option>`).join('');
  const chains = [...new Set(R.rows.flatMap((r) => r.chains))].sort();
  $('#chain').innerHTML = '<option value="">All chains</option>' + chains.map((c) => `<option>${esc(c)}</option>`).join('');
}

function renderDetail(slug) {
  const r = R.rows.find((x) => x.slug === slug);
  const box = $('#detail');
  if (!r) { box.innerHTML = '<p>Unknown protocol.</p>'; return; }
  const steps = r.farm_steps || [];
  const f = { capital_usd: r.capital_usd, gas_usd: r.gas_usd, hours: r.hours, breakeven_farmers: r.breakeven_farmers, verdict: r.verdict };
  box.innerHTML = `
    <h2>#${r.rank} ${esc(r.name)} ${r.watchlist ? '<span class="wl">WATCHLIST</span>' : ''}</h2>
    <div class="meta">${esc(r.slug)} · ${esc(r.category || 'no category')} · ${esc(r.chains.slice(0, 4).join(', ') || 'no chains')}${r.chains.length > 4 ? ' +' + (r.chains.length - 4) : ''} · TVL ${moneyFull(r.tvl_usd)} · 7d ${pct(r.change_7d)} · listed ${ageStr(r.age_days)} ago</div>
    <div class="kv">
      <div><b>${money(r.implied_value_usd)}</b><span>Implied value (expected value)</span></div>
      <div><b>${money(r.curve_value_usd)}</b><span>Curve value at this TVL</span></div>
      <div><b>${r.launch_odds.toFixed(2)}</b><span>Launch odds (shipped)</span></div>
      <div><b>${r.rank_lo === r.rank_hi ? '#' + r.rank_lo : '#' + r.rank_lo + '–' + r.rank_hi}</b><span>Bootstrap rank range (10–90th pct)</span></div>
    </div>
    <h3>Why this rank</h3>
    <table><tbody>
      <tr><td>Size curve</td><td>log₁₀(mcap) = ${R.validation.curve_a} + ${R.validation.curve_b}·log₁₀(TVL), fitted on ${R.validation.curve_peers} launched peers</td></tr>
      <tr><td>Curve value</td><td>${money(r.curve_value_usd)} at ${money(r.tvl_usd)} TVL</td></tr>
      <tr><td>Strongest push toward a token</td><td>${esc(r.odds_for)}</td></tr>
      <tr><td>Strongest push against</td><td>${esc(r.odds_against)}</td></tr>
      <tr><td>Implied value</td><td>${money(r.curve_value_usd)} × ${r.launch_odds.toFixed(2)} odds = ${money(r.implied_value_usd)}</td></tr>
    </tbody></table>
    <h3>Farm plan — costed</h3>
    <ol class="steps">${steps.map((s) => {
      const m = s.match(/^(.*?) Cost: (.*?)\. Time: (.*?)\.?$/);
      return m ? `<li>${esc(m[1])}<span class="cost">Cost: ${esc(m[2])} · Time: ${esc(m[3])}</span></li>` : `<li>${esc(s)}</li>`;
    }).join('')}</ol>
    <h3>Farm economics</h3>
    <div class="kv">
      <div><b>${money(f.gas_usd)}</b><span>Total gas</span></div>
      <div><b>${money(f.capital_usd)}</b><span>Capital at risk</span></div>
      <div><b>${f.hours}h</b><span>Hands-on time</span></div>
      <div><b>${f.breakeven_farmers.toLocaleString('en-US')}</b><span>Breakeven farmers*</span></div>
      <div><b><span class="pill ${f.verdict}">${f.verdict}</span></b><span>Verdict</span></div>
    </div>
    <p class="note">*Breakeven farmers = implied value × 5% ÷ gas. If fewer farmers than this split a 5%-of-value airdrop, the gas pays for itself. The 5% share is an assumption, not a fact. Capital is returned on exit; gas and time are the true costs.</p>`;
}

function renderLive() {
  $('#livetab tbody').innerHTML = R.live.map((p, i) => `<tr>
    <td>${i + 1}</td><td class="name">${esc(p.name)}<small>${esc(p.slug)}</small></td>
    <td>${esc(p.category || '—')}</td><td>${money(p.tvl_usd)}</td><td class="num">${money(p.mcap_usd)}</td>
    <td>${p.mcap_usd ? (p.mcap_usd / p.tvl_usd).toFixed(2) : '—'}</td>
    <td class="${p.change_7d === null ? 'mut' : p.change_7d >= 0 ? 'pos' : 'neg'}">${pct(p.change_7d)}</td></tr>`).join('');
}
function renderLedger() {
  const c = R.counts;
  const cats = {};
  R.rows.forEach((r) => { cats[r.category || 'Uncategorised'] = (cats[r.category || 'Uncategorised'] || 0) + 1; });
  const top = Object.entries(cats).sort((a, b) => b[1] - a[1]).slice(0, 8);
  $('#ledger').innerHTML = `
    <div class="ledger-grid">
      <div class="ev hot"><b>${c.board}</b><span>ranked on the board (watchlist ${c.watchlist} + ${c.board - c.watchlist} early rows below the floor)</span></div>
      <div class="ev"><b>${c.live}</b><span>already have a token — shown in Live tokens, never ranked</span></div>
      <div class="ev"><b>${c.set_aside}</b><span>set aside: ${c.set_aside_versioned} versioned pools (V2/V3/…) + ${c.set_aside_excluded} wrapped, staked, bridged or exchange products</span></div>
    </div>
    <p class="lede">Check: ${c.board} + ${c.live} + ${c.set_aside} = ${c.board + c.live + c.set_aside} protocols (snapshot holds ${c.protocols}).</p>
    <h3>Board by category (top 8)</h3>
    <table><tbody>${top.map(([k, n]) => `<tr><td>${esc(k)}</td><td>${n} protocols</td></tr>`).join('')}</tbody></table>`;
}

function show(view, slug) {
  $$('.view').forEach((v) => { v.hidden = true; });
  $$('.nav a').forEach((a) => a.classList.toggle('on', a.dataset.view === (view === 'detail' ? 'board' : view)));
  if (view === 'detail') { $('#view-detail').hidden = false; renderDetail(slug); }
  else if (view === 'live') { $('#view-live').hidden = false; renderLive(); }
  else if (view === 'ledger') { $('#view-ledger').hidden = false; renderLedger(); }
  else if (view === 'method') { $('#view-method').hidden = false; }
  else { $('#view-board').hidden = false; renderBoard(); }
  window.scrollTo(0, 0);
}
function route() {
  const h = location.hash.replace(/^#/, '');
  if (h.startsWith('detail-')) return show('detail', h.slice(7));
  if (h === 'watchlist') { $('#wl').checked = true; return show('board'); }
  if (['live', 'ledger', 'method'].includes(h)) return show(h);
  $('#wl').checked = false;
  show('board');
}

evidence();
fillFilters();
$('#board-table tbody').addEventListener('click', (e) => {
  const tr = e.target.closest('tr[data-slug]');
  if (tr) location.hash = 'detail-' + tr.dataset.slug;
});
$$('#board-table thead th').forEach((th) => th.addEventListener('click', () => {
  const k = th.dataset.sort;
  if (sortKey === k) sortDir *= -1; else { sortKey = k; sortDir = 1; }
  renderBoard();
}));
['q', 'cat', 'chain', 'verdict', 'wl'].forEach((id) =>
  document.getElementById(id).addEventListener('input', renderBoard));
window.addEventListener('hashchange', route);
route();
