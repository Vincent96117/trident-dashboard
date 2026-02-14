/*
  TRIDENT Signals Dashboard (BOT-behavior replica - front-end)
  - Data: Binance USD-M Futures PUBLIC market data (NO trading)
  - Pipeline: scan hundreds -> rank -> pick top10 -> send to AI
  - AI: Groq OpenAI-compatible endpoint (Meta Llama)
  - Journal: localStorage (records which model said what, with full context)

  Security note:
  - Groq API key is entered in the browser and stored in localStorage.
  - Do NOT publish the page with a production key.
*/

// ---------------------------
// Utilities
// ---------------------------
const $ = (id) => document.getElementById(id);
const fmt = (n, d=2) => (Number.isFinite(n) ? Number(n).toFixed(d) : '-');
const now = () => Date.now();
const sleep = (ms) => new Promise(r => setTimeout(r, ms));

function tsToLocal(ts){
  try{ return new Date(ts).toLocaleString('zh-TW', { hour12:false }); }
  catch{ return String(ts); }
}

function safeJsonParse(s){
  try{ return { ok:true, value: JSON.parse(s) }; } catch(e){ return { ok:false, error: e?.message || String(e) }; }
}

function clamp(x, a, b){ return Math.max(a, Math.min(b, x)); }

// ---------------------------
// RingBuffer + Z-score (ported idea from BOT)
// ---------------------------
class RingBuffer {
  constructor(max){ this.max=max; this.arr=[]; }
  push(x){
    this.arr.push(x);
    if(this.arr.length>this.max) this.arr.shift();
  }
  mean(){
    if(!this.arr.length) return 0;
    let s=0; for(const v of this.arr) s+=v;
    return s/this.arr.length;
  }
  std(){
    const n=this.arr.length; if(n<2) return 0;
    const m=this.mean();
    let ss=0; for(const v of this.arr){ const d=v-m; ss+=d*d; }
    return Math.sqrt(ss/(n-1));
  }
}

function zScoreOf(buf, x){
  const sd = buf.std();
  if(!sd || !Number.isFinite(sd)) return 0;
  return (x - buf.mean()) / sd;
}

// ---------------------------
// BOT-ish parameters (safe defaults for browser)
// ---------------------------
const ANOM_Z_WINDOW = 120;          // like your BOT window idea
const CVD_WINDOW = 80;
const MICRO_DEPTH_LEVELS = 5;

// ---------------------------
// Binance endpoints (USD-M Futures)
// ---------------------------
const BASE = 'https://fapi.binance.com';
const EP = {
  exchangeInfo: () => `${BASE}/fapi/v1/exchangeInfo`,
  ticker24h: () => `${BASE}/fapi/v1/ticker/24hr`,
  bookTickerAll: () => `${BASE}/fapi/v1/ticker/bookTicker`,
  premiumIndexAll: () => `${BASE}/fapi/v1/premiumIndex`,
  depth: (symbol, limit=5) => `${BASE}/fapi/v1/depth?symbol=${encodeURIComponent(symbol)}&limit=${limit}`,
  aggTrades: (symbol, limit=80) => `${BASE}/fapi/v1/aggTrades?symbol=${encodeURIComponent(symbol)}&limit=${limit}`,
};

async function fetchJson(url, timeoutMs=8000){
  const ctrl = new AbortController();
  const t = setTimeout(()=>ctrl.abort(), timeoutMs);
  try{
    const res = await fetch(url, { signal: ctrl.signal });
    if(!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } finally {
    clearTimeout(t);
  }
}

// ---------------------------
// Concurrency limiter
// ---------------------------
async function mapLimit(items, limit, fn){
  const out = new Array(items.length);
  let idx = 0;
  const workers = new Array(limit).fill(0).map(async ()=>{
    while(true){
      const i = idx++;
      if(i>=items.length) return;
      try{ out[i] = await fn(items[i], i); }
      catch(e){ out[i] = { __error: true, error: e?.message||String(e), item: items[i] }; }
    }
  });
  await Promise.all(workers);
  return out;
}

// ---------------------------
// State
// ---------------------------
let running = false;
let loopTimer = null;
let lastCycle = null;

let universeSymbols = [];     // trading USDT perpetual
let lastTop10 = [];           // [{symbol, score, features...}]

// rolling windows per symbol
const win = {
  spreadPct: new Map(),
  disloc: new Map(),
  liqImb: new Map(),
  vacuum: new Map(),
  cvd: new Map(),
};

function getBuf(map, sym, max){
  if(!map.has(sym)) map.set(sym, new RingBuffer(max));
  return map.get(sym);
}

// ---------------------------
// Journal (localStorage)
// ---------------------------
const LS_KEY = 'trident_journal_v2';
function loadJournal(){
  const s = localStorage.getItem(LS_KEY);
  if(!s) return [];
  const p = safeJsonParse(s);
  return p.ok && Array.isArray(p.value) ? p.value : [];
}
function saveJournal(arr){ localStorage.setItem(LS_KEY, JSON.stringify(arr)); }
function addJournal(entry){
  const j = loadJournal();
  j.unshift(entry);
  saveJournal(j);
  renderJournal();
}
function clearJournal(){
  localStorage.removeItem(LS_KEY);
  renderJournal();
}

// ---------------------------
// Prompt (very detailed + strict JSON)
// ---------------------------
const DEFAULT_PROMPT = `You are a trading signal interpreter.
Return STRICT JSON ONLY. No markdown. No extra text.

You will be given an array of candidates (Top-K) selected by an anomaly+microstructure scanner.
Your job:
- Pick best LONG candidate (or NONE)
- Pick best SHORT candidate (or NONE)
- Explain in great detail WHY each candidate ranked (use the provided features)
- Explicitly discuss traps, invalidations, and what data to watch next

Rules:
- If there is no high-quality opportunity, output decision_overall = "NO_TRADE".
- Be extremely detailed; prefer concrete references to numbers (spreadZ, disZ, liqZ, vacuumZ, cvdZ, mark_dislocation_pct, spread_pct, etc.).
- If uncertain, say so and reduce confidence.

Output JSON schema (MUST follow exactly):
{
  "timestamp": number,
  "decision_overall": "LONG"|"SHORT"|"NO_TRADE",
  "confidence": number,                 // 0-100
  "best_long": {"symbol": string, "confidence": number} | null,
  "best_short": {"symbol": string, "confidence": number} | null,
  "ranking_explainer": {
    "scanner_logic": string[],           // how the scanner picked these top K
    "market_regime": string[],           // volatility/liquidity notes
    "correlation_cluster_warning": string[]
  },
  "per_symbol": [
    {
      "symbol": string,
      "bias": "UP"|"DOWN"|"NEUTRAL",
      "bias_strength": number,
      "anomaly_score": number,
      "key_drivers": string[],           // 6-14 bullets
      "risk": {
        "invalidations": string[],
        "common_traps": string[],
        "suggested_positioning": string[]
      },
      "what_to_watch_next": string[]
    }
  ],
  "assistant_notes": string[]
}`;

// ---------------------------
// UI helpers
// ---------------------------
function setRunStatus(ok, text){
  $('runDot').style.color = ok ? 'var(--ok)' : 'var(--danger)';
  $('runStatus').textContent = text;
}

function pushLogLine(s){
  const box = $('logBox');
  const prev = box.textContent.trim();
  const next = `[${tsToLocal(now())}] ${s}`;
  box.textContent = (prev ? (next + "\n" + prev) : next).split('\n').slice(0, 120).join('\n');
}

function renderTop10(){
  const tb = $('top10Body');
  tb.innerHTML = '';
  for(const r of lastTop10){
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td class="mono">${r.symbol}</td>
      <td>${fmt(r.score,2)}</td>
      <td>${fmt(r.anomaly_score,2)}</td>
      <td>${fmt(r.spreadZ,2)}</td>
      <td>${fmt(r.disZ,2)}</td>
      <td>${fmt(r.liqZ,2)}</td>
      <td>${fmt(r.vacuumZ,2)}</td>
      <td>${fmt(r.cvdZ,2)}</td>
      <td>${fmt(r.spread_pct*100,3)}%</td>
      <td>${fmt(r.mark_dislocation_pct*100,3)}%</td>
    `;
    tb.appendChild(tr);
  }
  $('top10Count').textContent = String(lastTop10.length);
  $('lastCycleAt').textContent = lastCycle ? tsToLocal(lastCycle) : '-';
}

function renderJournal(){
  const j = loadJournal();
  $('journalCount').textContent = String(j.length);
  const box = $('journalBox');
  if(!j.length){
    box.textContent = '（尚無日誌）';
    return;
  }
  const lines = [];
  for(const e of j.slice(0, 30)){
    lines.push(`=== ${tsToLocal(e.ts)} | model=${e.model} | topK=${e.topK} | decision=${e.ai?.decision_overall ?? e.ai?.decision ?? '-'} | conf=${e.ai?.confidence ?? '-'} ===`);
    lines.push(`candidates: ${(e.candidates||[]).map(x=>x.symbol).join(', ')}`);
    lines.push(`prompt_hash: ${e.prompt_hash}`);
    lines.push(`latency_ms: ${e.latency_ms}`);
    if(e.ai_raw){
      lines.push(`ai_raw: ${e.ai_raw.substring(0, 600)}${e.ai_raw.length>600?'...':''}`);
    }
    lines.push('');
  }
  box.textContent = lines.join('\n');
}

function hashStr(s){
  // simple non-crypto hash for prompt versioning
  let h = 2166136261;
  for(let i=0;i<s.length;i++){
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h>>>0).toString(16);
}

// ---------------------------
// Scanner core: hundreds -> top candidates -> enrich -> top10
// ---------------------------
function sumTopLevels(levels){
  let s=0;
  for(let i=0;i<Math.min(MICRO_DEPTH_LEVELS, levels.length);i++){
    const q = Number(levels[i][1]);
    if(Number.isFinite(q)) s += q;
  }
  return s;
}

function computeCvdFromAggTrades(trades){
  // Approx CVD: buyer is maker => sell pressure
  let cvd = 0;
  for(const t of trades){
    const qty = Number(t.q);
    if(!Number.isFinite(qty)) continue;
    const isSell = !!t.m;
    cvd += isSell ? -qty : qty;
  }
  return cvd;
}

async function bootstrapUniverse(){
  pushLogLine('載入交易對清單(exchangeInfo)...');
  const ex = await fetchJson(EP.exchangeInfo(), 10000);
  // USDT perpetual only
  universeSymbols = (ex.symbols||[])
    .filter(s => s.contractType === 'PERPETUAL' && s.quoteAsset === 'USDT' && s.status === 'TRADING')
    .map(s => s.symbol);
  $('universeTotal').textContent = String(universeSymbols.length);
  pushLogLine(`交易對(USDT PERP)總數: ${universeSymbols.length}`);
}

function indexBySymbol(arr, key='symbol'){
  const m = new Map();
  for(const x of arr){
    const s = x[key];
    if(s) m.set(s, x);
  }
  return m;
}

async function runOneCycle(){
  const universeSize = clamp(Number($('universeSize').value)||300, 50, 800);
  const preselectSize = clamp(Number($('preselectSize').value)||60, 20, 200);
  const topK = clamp(Number($('topK').value)||10, 3, 25);
  const concur = clamp(Number($('concurrency').value)||8, 2, 25);

  setRunStatus(true, '掃描中...');
  lastCycle = now();

  // Stage 0: 24h ticker -> pick top universeSize by quoteVolume
  const [tickers, bookAll, premAll] = await Promise.all([
    fetchJson(EP.ticker24h(), 10000),
    fetchJson(EP.bookTickerAll(), 10000),
    fetchJson(EP.premiumIndexAll(), 10000),
  ]);

  const tickerMap = indexBySymbol(tickers);
  const bookMap = indexBySymbol(bookAll);
  const premMap = indexBySymbol(premAll);

  const candidates0 = [];
  for(const sym of universeSymbols){
    const t = tickerMap.get(sym);
    if(!t) continue;
    const qv = Number(t.quoteVolume);
    if(!Number.isFinite(qv) || qv<=0) continue;
    candidates0.push({ symbol: sym, quoteVolume: qv, lastPrice: Number(t.lastPrice)||0 });
  }
  candidates0.sort((a,b)=>b.quoteVolume-a.quoteVolume);
  const universe = candidates0.slice(0, universeSize);
  $('universeUsed').textContent = String(universe.length);

  // Stage 1: quick features from bookTicker + premiumIndex (already fetched all)
  const quick = [];
  for(const u of universe){
    const b = bookMap.get(u.symbol);
    const p = premMap.get(u.symbol);
    if(!b || !p) continue;
    const bid = Number(b.bidPrice);
    const ask = Number(b.askPrice);
    const mid = (bid+ask)/2;
    if(!(bid>0 && ask>0 && mid>0)) continue;
    const spread_pct = (ask-bid)/mid;
    const mark = Number(p.markPrice);
    const mark_dislocation_pct = Number.isFinite(mark) ? (mark-mid)/mid : 0;

    // update windows
    const spreadBuf = getBuf(win.spreadPct, u.symbol, ANOM_Z_WINDOW);
    spreadBuf.push(spread_pct);
    const disBuf = getBuf(win.disloc, u.symbol, ANOM_Z_WINDOW);
    disBuf.push(mark_dislocation_pct);

    const spreadZ = zScoreOf(spreadBuf, spread_pct);
    const disZ = zScoreOf(disBuf, mark_dislocation_pct);

    // quick pre-score (BOT-ish: combine anomalies)
    const volFactor = Math.log10(u.quoteVolume+1);
    const preScore = (Math.abs(spreadZ)*1.2 + Math.abs(disZ)*1.0) * (1 + 0.06*volFactor);

    quick.push({
      symbol: u.symbol,
      quoteVolume: u.quoteVolume,
      spread_pct,
      mark_dislocation_pct,
      spreadZ,
      disZ,
      preScore,
      bid, ask, mid, mark,
    });
  }

  quick.sort((a,b)=>b.preScore-a.preScore);
  const preselected = quick.slice(0, preselectSize);
  $('preselected').textContent = String(preselected.length);

  // Stage 2: enrich only for preselected (depth + aggTrades)
  const enriched = await mapLimit(preselected, concur, async (x)=>{
    const [depth, trades] = await Promise.all([
      fetchJson(EP.depth(x.symbol, 5), 8000),
      fetchJson(EP.aggTrades(x.symbol, 80), 8000),
    ]);

    const bids = depth?.bids || [];
    const asks = depth?.asks || [];
    const bidLiq = sumTopLevels(bids);
    const askLiq = sumTopLevels(asks);
    const liqImb = (bidLiq - askLiq) / Math.max(1e-9, (bidLiq + askLiq)); // [-1,1]

    // vacuum: if one side top levels are thin relative to the other
    const vacuum = Math.min(bidLiq, askLiq) / Math.max(1e-9, Math.max(bidLiq, askLiq)); // [0,1], lower => more vacuum

    const cvd = computeCvdFromAggTrades(trades || []);

    const liqBuf = getBuf(win.liqImb, x.symbol, ANOM_Z_WINDOW);
    liqBuf.push(liqImb);
    const vacBuf = getBuf(win.vacuum, x.symbol, ANOM_Z_WINDOW);
    vacBuf.push(vacuum);
    const cvdBuf = getBuf(win.cvd, x.symbol, CVD_WINDOW);
    cvdBuf.push(cvd);

    const liqZ = zScoreOf(liqBuf, liqImb);
    const vacuumZ = zScoreOf(vacBuf, vacuum);
    const cvdZ = zScoreOf(cvdBuf, cvd);

    // anomaly_score (replica spirit): weighted composite
    const anomaly_score = (
      Math.abs(x.spreadZ)*0.9 +
      Math.abs(x.disZ)*0.9 +
      Math.abs(liqZ)*0.7 +
      Math.abs(vacuumZ)*0.7 +
      Math.abs(cvdZ)*0.5
    );

    // micro bias (rough)
    const bias_raw = (liqImb*0.8) + (cvdZ*0.2) - (x.disZ*0.15);
    const bias = bias_raw > 0.15 ? 'UP' : (bias_raw < -0.15 ? 'DOWN' : 'NEUTRAL');
    const bias_strength = clamp(Math.abs(bias_raw)*100, 0, 100);

    // final ranking score
    const volFactor = Math.log10(x.quoteVolume+1);
    const score = anomaly_score * (1 + 0.04*volFactor) + bias_strength*0.01;

    return {
      ...x,
      bidLiq, askLiq, liqImb, vacuum,
      liqZ, vacuumZ, cvd, cvdZ,
      anomaly_score,
      bias, bias_strength,
      score,
    };
  });

  const good = enriched.filter(e => e && !e.__error);
  good.sort((a,b)=>b.score-a.score);
  lastTop10 = good.slice(0, topK);

  renderTop10();
  $('scannerStatus').textContent = `完成：Universe ${universe.length} → Preselect ${preselected.length} → Top${topK}`;

  // auto-AI?
  if($('autoAI').checked && lastTop10.length){
    await runAIForTop10();
  }

  setRunStatus(true, '運行中');
}

async function loop(){
  const intervalSec = clamp(Number($('intervalSec').value)||30, 10, 300);
  while(running){
    const t0 = now();
    try{
      await runOneCycle();
    } catch(e){
      pushLogLine(`Cycle error: ${e?.message||String(e)}`);
      $('scannerStatus').textContent = `錯誤：${e?.message||String(e)}`;
      setRunStatus(false, '錯誤');
    }
    const dt = now() - t0;
    const waitMs = Math.max(0, intervalSec*1000 - dt);
    $('nextCycleIn').textContent = `${Math.round(waitMs/1000)}s`;
    // countdown
    for(let s=Math.round(waitMs/1000); running && s>0; s--){
      $('nextCycleIn').textContent = `${s}s`;
      await sleep(1000);
    }
  }
}

// ---------------------------
// AI (Groq)
// ---------------------------
const GROQ_URL = 'https://api.groq.com/openai/v1/chat/completions';

async function callGroqChat({ apiKey, model, messages, temperature=0.2, max_tokens=900 }){
  const res = await fetch(GROQ_URL, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${apiKey}`
    },
    body: JSON.stringify({ model, messages, temperature, max_tokens })
  });
  if(!res.ok){
    const t = await res.text().catch(()=> '');
    throw new Error(`Groq HTTP ${res.status}: ${t.slice(0,200)}`);
  }
  return await res.json();
}

function buildAiPayload(){
  const prompt = ($('promptOverride').value || DEFAULT_PROMPT).trim();
  const topK = lastTop10.length;
  const snapshot = {
    ts: now(),
    universe_used: Number($('universeUsed').textContent)||0,
    preselected: Number($('preselected').textContent)||0,
    topK,
    candidates: lastTop10.map(x => ({
      symbol: x.symbol,
      score: x.score,
      anomaly_score: x.anomaly_score,
      bias: x.bias,
      bias_strength: x.bias_strength,
      spread_pct: x.spread_pct,
      mark_dislocation_pct: x.mark_dislocation_pct,
      spreadZ: x.spreadZ,
      disZ: x.disZ,
      liqImb: x.liqImb,
      liqZ: x.liqZ,
      vacuum: x.vacuum,
      vacuumZ: x.vacuumZ,
      cvd: x.cvd,
      cvdZ: x.cvdZ,
      quoteVolume: x.quoteVolume
    }))
  };

  const userContent = JSON.stringify(snapshot);
  const messages = [
    { role: 'system', content: prompt },
    { role: 'user', content: userContent }
  ];
  return { prompt, messages, snapshot };
}

async function runAIForTop10(){
  const apiKey = ($('groqKey').value || localStorage.getItem('groq_key') || '').trim();
  if(!apiKey){
    alert('請先輸入 Groq API Key');
    return;
  }
  localStorage.setItem('groq_key', apiKey);

  const model = ($('groqModel').value || 'llama-3.3-70b-versatile').trim();
  const { prompt, messages, snapshot } = buildAiPayload();
  const prompt_hash = hashStr(prompt);

  $('aiStatus').textContent = 'AI 分析中...';
  const t0 = now();
  let raw = '';
  let parsed = null;
  try{
    const resp = await callGroqChat({ apiKey, model, messages });
    raw = resp?.choices?.[0]?.message?.content ?? '';
    const pj = safeJsonParse(raw);
    parsed = pj.ok ? pj.value : null;
    const latency = now()-t0;

    $('aiStatus').textContent = pj.ok ? `AI 完成（${latency}ms）` : `AI 回傳非 JSON（${latency}ms）`;
    $('aiOut').textContent = pj.ok ? JSON.stringify(parsed, null, 2) : raw;

    addJournal({
      ts: now(),
      model,
      topK: snapshot.topK,
      universe_used: snapshot.universe_used,
      preselected: snapshot.preselected,
      prompt_hash,
      prompt,
      candidates: snapshot.candidates,
      latency_ms: latency,
      ai: parsed,
      ai_raw: raw,
      snapshot
    });

  } catch(e){
    $('aiStatus').textContent = `AI 錯誤：${e?.message||String(e)}`;
    pushLogLine(`AI error: ${e?.message||String(e)}`);
  }
}

// ---------------------------
// Export journal
// ---------------------------
function downloadText(filename, text){
  const blob = new Blob([text], { type:'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function exportJournalJSON(){
  const j = loadJournal();
  downloadText(`trident_journal_${Date.now()}.json`, JSON.stringify(j, null, 2));
}

function exportJournalCSV(){
  const j = loadJournal();
  const headers = [
    'ts','model','topK','universe_used','preselected','decision_overall','confidence','best_long','best_short','latency_ms','prompt_hash','candidates'
  ];
  const rows = [headers.join(',')];
  for(const e of j){
    const ai = e.ai||{};
    const decision = ai.decision_overall ?? ai.decision ?? '';
    const conf = ai.confidence ?? '';
    const bl = ai.best_long?.symbol ?? '';
    const bs = ai.best_short?.symbol ?? '';
    const cands = (e.candidates||[]).map(x=>x.symbol).join('|');
    const vals = [
      e.ts,
      e.model,
      e.topK,
      e.universe_used,
      e.preselected,
      JSON.stringify(decision),
      JSON.stringify(conf),
      JSON.stringify(bl),
      JSON.stringify(bs),
      e.latency_ms,
      e.prompt_hash,
      JSON.stringify(cands)
    ];
    rows.push(vals.join(','));
  }
  downloadText(`trident_journal_${Date.now()}.csv`, rows.join('\n'));
}

// ---------------------------
// Controls
// ---------------------------
async function start(){
  if(running) return;
  running = true;
  $('startBtn').disabled = true;
  $('stopBtn').disabled = false;
  setRunStatus(true, '啟動中');

  try{
    if(!universeSymbols.length) await bootstrapUniverse();
    setRunStatus(true, '運行中');
    loop();
  } catch(e){
    pushLogLine(`Start error: ${e?.message||String(e)}`);
    setRunStatus(false, '啟動失敗');
    running = false;
    $('startBtn').disabled = false;
    $('stopBtn').disabled = true;
  }
}

function stop(){
  running = false;
  $('startBtn').disabled = false;
  $('stopBtn').disabled = true;
  setRunStatus(false, '已停止');
}

// ---------------------------
// Init
// ---------------------------
function init(){
  // Load saved key
  const saved = localStorage.getItem('groq_key');
  if(saved) $('groqKey').value = saved;

  $('promptOverride').value = DEFAULT_PROMPT;

  $('startBtn').addEventListener('click', start);
  $('stopBtn').addEventListener('click', stop);
  $('aiBtn').addEventListener('click', runAIForTop10);
  $('clearJournalBtn').addEventListener('click', ()=>{ if(confirm('確定清空日誌？')) clearJournal(); });
  $('exportJsonBtn').addEventListener('click', exportJournalJSON);
  $('exportCsvBtn').addEventListener('click', exportJournalCSV);
  $('resetPromptBtn').addEventListener('click', ()=> $('promptOverride').value = DEFAULT_PROMPT);

  renderJournal();
  renderTop10();
  setRunStatus(false, '未啟動');
}

document.addEventListener('DOMContentLoaded', init);
