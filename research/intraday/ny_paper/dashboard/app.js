import { summarize } from './stats.js';

const $ = (id) => document.getElementById(id);
const MODELS = ['BOOK', 'MINUTE', 'FLOW'];
const names = { BOOK: '盘口', MINUTE: '分钟 0.1%', FLOW: '同向逐笔 1%' };
const colors = { BOOK: '#007d6c', MINUTE: '#416bd3', FLOW: '#be6a17' };
const pages = { overview: '总览', daily: '每日交易', research: '成交研究', system: '系统状态' };
const headings = { ...pages, overview: '账户总览' };
const stages = {
  idle: '空闲待机',
  daily_market: '准备行情',
  armed: '等待信号',
  entering: '开仓中',
  holding: '持仓中',
  reducing: '退出中',
  checking: '核对结算',
  funding_pending: '资金费待核',
  finished: '已结算',
  retry: '正在重试',
};
const reasons = {
  major: '主币优先',
  fallback: '空仓日补单',
  no_signal: '无达标信号',
  range_filter: '波动过滤',
  pending: '等待信号',
  missing_range: '缺少波动数据',
  incomplete_major: '主币数据不全',
  incomplete_pool: '候选数据不全',
  missed_window: '错过入场',
  venue_block: '合约不可交易',
  late_signal: '信号过晚',
};
const stateLabel = {
  missing: '行情缺失',
  filled: '全部成交',
  partial: '部分成交',
  unfilled: '未成交',
  minimum: '低于下限',
};
const issueLabels = {
  heartbeat_stale: '心跳超时',
  mark_stale: '标记价过期',
  mark_gaps: '标记价采样间隔过长',
  risk_incomplete: '风险数据不完整',
  risk_warning: '风险预警',
  risk_stop: '风险保护',
  risk_blocked: '禁止新增风险',
  missed_entry: '错过入场',
  missed_exit: '错过退出',
  funding_pending: '资金费待核',
  funding_error: '资金费查询失败',
  worker_retry: '交易进程重试',
  worker_stalled: '交易进程停滞',
  identity_missing: '账本未就绪',
  unsettled: '交易未结清',
  state_invalid: '账本异常',
  entry_overdue: '入场超时',
  exit_overdue: '退出超时',
  signal_unavailable: '信号缺失',
  stage_unknown: '未知阶段',
};
const paths = {
  overview: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  daily: 'M3 6h18v15H3z M3 10h18 M8 3v5 M16 3v5 M8 14h2 M14 14h2 M8 17h2',
  research: 'M4 20V4m0 16h17 M8 15l4-5 3 2 5-7 M16 5h4v4',
  system: 'M2 12h5l3-9 4 18 3-9h5',
  refresh: 'M20 6v5h-5 M4 18v-5h5 M4 9a8 8 0 0 1 14-3l2 4 M20 15a8 8 0 0 1-14 3l-2-4',
  download: 'M12 3v12 M6 10l6 6 6-6 M4 16v4h16v-4',
  next: 'M9 5l7 7-7 7',
  back: 'M15 5l-7 7 7 7',
  arrow: 'M4 12h16 M14 6l6 6-6 6',
  clock: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M12 7v5l4 2',
  help: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M10 9a2 2 0 1 1 3 2l-1 1v1 M12 16h.01',
  empty: 'M3 7l9-4 9 4-9 5z M3 12l9 5 9-5 M3 17l9 5 9-5',
};
const icon = (i, w = 17) =>
  `<svg width="${w}" height="${w}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[i]}"/></svg>`;
const num = Number.isFinite;
const esc = (v) =>
  String(v ?? '').replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]
  );
const fmt = (v, k = 3) =>
  num(v) ? v.toLocaleString('zh-CN', { minimumFractionDigits: k, maximumFractionDigits: k }) : '—';
const px = (v) => (num(v) ? v.toLocaleString('zh-CN', { maximumFractionDigits: 9 }) : '—');
const signed = (v, k = 3) => (num(v) ? (v > 0 ? '+' : '') + fmt(v, k) : '—');
const tone = (v) => (num(v) ? (v > 0 ? 'gain' : v < 0 ? 'loss' : '') : '');
const cash = (v, k = 3) => `<span class="${tone(v)}">${signed(v, k)}</span>`;
const pct = (v, k = 2, sign = false) => (num(v) ? (sign ? signed : fmt)(v * 100, k) + '%' : '—');
const when = (t, zone = 'America/New_York', year = false) =>
  num(t)
    ? new Intl.DateTimeFormat('sv-SE', {
        timeZone: zone,
        ...(year ? { year: 'numeric' } : {}),
        month: '2-digit',
        day: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hourCycle: 'h23',
      }).format(t)
    : '—';
const beijing = (t) => when(t, 'Asia/Shanghai', true);
const clock = (t) => (num(t) ? when(t, 'America/New_York', true).slice(11, 16) : '—');
const pill = (text, c = '') => `<span class="pill ${c}">${esc(text)}</span>`;
const dot = (m) => `<i class="swatch" style="--line:${colors[m]}"></i>${names[m]}`;
const diff = (a, b) => (num(a) && num(b) ? a - b : null);
const desc = (k, obj) => esc(obj[k] ?? k ?? '—');
const reason = (d) => desc(d.group, reasons);
const side = (k) => (!k ? '—' : k.side === 1 ? pill('做多', 'good') : pill('做空', 'bad'));
const symbol = (d) => esc(d.ticket?.symbol || '—');
const title = (label) => `<h2>${label}</h2>`;
const muted = (t) => `<p class="muted">${t}</p>`;
const group = (key, values, selected) =>
  `<div class="switch">${Object.entries(values)
    .map(
      ([v, label]) =>
        `<button type="button" data-action="${key}" data-value="${v}" aria-pressed="${v === selected}">${label}</button>`
    )
    .join('')}</div>`;
const select = (key, items, selected, label) =>
  `<label class="picker"><span class="sr">${label}</span><select data-select="${key}" aria-label="${label}">${items.map(([v, k]) => `<option value="${esc(v)}" ${v === selected ? 'selected' : ''}>${esc(k)}</option>`).join('')}</select>${icon('next', 14)}</label>`;
const panel = (html, cls = '') => `<section class="panel ${cls}">${html}</section>`;
const row = (k, v) => `<div class="pair"><span>${k}</span><strong>${v}</strong></div>`;
const note = (s, kind = '') => `<div class="note ${kind}">${s}</div>`;
const table = (heads, rows, empty = '暂无记录') =>
  `<div class="scroll"><table><thead><tr>${heads.map((h) => `<th scope="col">${h}</th>`).join('')}</tr></thead><tbody>${rows.length ? rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join('')}</tr>`).join('') : `<tr><td class="empty" colspan="${heads.length}">${empty}</td></tr>`}</tbody></table></div>`;
const details = (label, body, id) =>
  `<details data-detail="${esc(id)}"><summary>${label}${icon('next')}</summary>${body}</details>`;
const nyLink = (d, txt) => `<a class="link" href="#daily/${esc(d.day)}">${txt}${icon('arrow', 15)}</a>`;
const metric = (label, value, extra = '') =>
  `<div class="metric"><div>${label}</div><b>${value}</b><small>${extra}</small></div>`;
const seconds = (v) => (num(v) ? fmt(v, 1) + ' 秒' : '—');
let data,
  health,
  summary = {},
  busy = false,
  failed = false,
  page = 'overview',
  chosen = '',
  historyLimit = 10;
const ui = { model: 'BOOK', measure: 'pnl', range: 'all', category: 'all', phase: 'all', view: 'days' };
const hidden = new Set();
const last = () => data.days.at(-1);
const chosenDay = () => data.days.find((d) => d.day === chosen) || last();
const isWait = (d) => !d.closed && !d.ticket;
const sessionStage = (d) => (d.closed ? '已结算' : stages[data.stage] || '等待更新');
function modelExplain() {
  return details(
    '盘口、分钟和同向逐笔有什么不同？',
    `<div class="explain"><div><h3>${dot('BOOK')}</h3>按委托时的 20 档深度定限价，模拟 250 毫秒后立即成交，剩余取消。点差、等待和跨档影响已经包含在成交价里。</div>
  <div><h3>${dot('MINUTE')}</h3>按前一分钟和当前分钟总成交量各自的 0.1% 限制成交量，取本分钟成交量加权均价。</div>
  <div><h3>${dot('FLOW')}</h3>首次委托受前一分钟总量 1% 限制，从本分钟第 500 毫秒起，按与委托同方向的主动成交量的 1% 逐笔估算。</div></div>` +
      muted(
        '0.1% 和 1% 是市场成交量参与上限。三者每边均按 5 bp 收费，两套历史估算另扣 3 bp。1 bp 等于 0.01%。成交与盈利均为模拟结果。'
      ),
    'models'
  );
}
function exposure(d) {
  const x = d.accounts?.[ui.model],
    k = d.ticket;
  const open = x?.qty > 0 && !d.closed;
  const empty = !open && !d.closed;
  const label = open ? '当前持仓' : empty ? '交易进度' : '最近结算';
  const status = d.closed ? pill('已结算', 'good') : pill(sessionStage(d), open ? 'good' : '');
  let body = `<div class="row">${title(label)}${status}</div>`;
  if (k && x) {
    body += `<div class="asset"><strong>${symbol(d)}</strong>${side(k)}<span>${reason(d)}</span></div>`;
    if (open) {
      body +=
        row('未平数量', px(x.qty) + ' ' + esc(k.symbol.replace(/USDT$/, ''))) +
        row('入场均价', px(x.price)) +
        row('标记价', px(d.last?.[1])) +
        row('未实现毛利', cash(x.marked?.pnl)) +
        row('已入账资金费', cash(x.funding, 5)) +
        `<div class="schedule">${icon('clock', 16)}<span>${data.stage === 'reducing' ? '正在退出' : '计划退出'}　${clock(d.timing.exit)} 纽约<br>${beijing(d.timing.exit).slice(5, 16)} 北京</span></div>`;
    } else {
      body +=
        row('交易日', esc(d.day)) +
        row('入场数量', px(x.entry_qty)) +
        row('日内盈亏', cash(diff(x.balance, x.capital))) +
        row('手续费与额外摩擦', fmt(x.commission + x.extra, 4)) +
        row('资金费', cash(x.funding, 5)) +
        row('剩余数量', px(x.qty));
    }
  } else {
    body +=
      `<div class="flat">${icon('empty', 32)}<h3>${reason(d)}</h3>${muted(d.closed ? '当日未开仓' : '等待可核验的委托记录')}</div>` +
      row('交易日', esc(d.day)) +
      row('纽约决策时间', clock(d.timing.signal));
  }
  return panel(body + `<div class="card-foot">${nyLink(d, '查看每日交易')}</div>`, 'position');
}
function history() {
  const a = summary[ui.model],
    days = data.days.slice(-historyLimit).reverse(),
    diffView = ui.view === 'compare';
  const head = diffView
    ? ['纽约交易日', '合约', '状态', ...MODELS.map((m) => names[m] + '权益'), '详情']
    : ['纽约交易日', '合约 / 方向', '日内盈亏', '当日收益率', '账户权益', '累计收益率', '状态', '详情'];
  const rows = days.map((d, i) => {
    const j = data.days.length - 1 - i,
      x = a.days[j],
      status = pill(sessionStage(d), d.closed ? '' : 'good');
    const item = `<a href="#daily/${esc(d.day)}">${esc(d.day)}</a>`;
    const jump = nyLink(d, '查看');
    return diffView
      ? [item, symbol(d), status, ...MODELS.map((m) => fmt(summary[m].days[j].equity)), jump]
      : [
          item,
          `${symbol(d)} ${d.ticket ? side(d.ticket) : ''}`,
          cash(x.pnl),
          `<span class="${tone(x.returnRate)}">${pct(x.returnRate, 2, true)}</span>`,
          fmt(x.equity),
          pct(x.cumulative, 2, true),
          status,
          jump,
        ];
  });
  return panel(
    `<div class="row section-head">${title('历史表现')}${group('view', { days: '逐日明细', compare: '三账户对比' }, ui.view)}</div>` +
      table(head, rows) +
      (days.length < data.days.length
        ? `<button class="more" data-action="more">显示更多交易日</button>`
        : '') +
      muted(
        '交易日按纽约日期排列。未结算日含浮盈亏，三套模拟账户各自从 ' +
          fmt(a.initial, 0) +
          ' USDT 开始，权益不可相加。'
      )
  );
}
function overview() {
  const a = summary[ui.model],
    d = last(),
    today = a.days.at(-1);
  const metrics =
    metric('账户权益', fmt(a.equity) + ` <em>USDT</em>`, '初始 ' + fmt(a.initial, 0)) +
    metric(
      '累计盈亏',
      cash(a.pnl),
      `<span class="${tone(a.returnRate)}">${pct(a.returnRate, 2, true)}</span> · ${d.closed ? "已结算" : "含浮盈亏"}`
    ) +
    metric('最近交易日盈亏', cash(today.pnl), esc(d.day.slice(5)) + ' · ' + sessionStage(d)) +
    metric('最大回撤', pct(a.drawdown), '跨日 · 分钟末权益') +
    metric('胜率', pct(a.winRate, 1), `${a.wins} 胜 / ${a.trades} 个有成交结算日`);
  return (
    panel(metrics, 'metrics') +
    `<div class="layout">${chartShell(false)}${exposure(d)}</div>` +
    panel(
      `<div class="row section-head">${title('累计收支')}<small>${names[ui.model]} · USDT</small></div><div class="totals">` +
        row('已结算日净盈亏', cash(a.closedPnl)) +
        row('当前未实现毛利', cash(a.unrealized)) +
        row('累计佣金', fmt(a.fees, 4)) +
        row('额外摩擦', fmt(a.extra, 4)) +
        row('累计资金费', cash(a.funding, 5)) +
        '</div>' +
        muted('费用已计入权益。持仓按标记价重估，尚未扣未来退出费用。已结算日净盈亏只计算完整结算日。')
    ) +
    history() +
    panel(modelExplain(), 'fold')
  );
}

function chartShell(daily) {
  const label = daily ? '当日盈亏' : ui.measure === 'pnl' ? '累计盈亏' : '账户权益';
  const series = daily
    ? ''
    : select(
        'range',
        [
          ['all', '全部历史'],
          ['7', '近 7 个运行日'],
          ['30', '近 30 个运行日'],
        ],
        ui.range,
        '曲线范围'
      );
  return panel(
    `<div class="row plot-head">${title(label + ' <small>USDT</small>')}
  <div class="row">${!daily ? group('measure', { pnl: '盈亏', equity: '权益' }, ui.measure) : ''}${series}</div></div>
  <div class="legends">${MODELS.map((m) => `<button data-action="legend" data-value="${m}" aria-pressed="${!hidden.has(m)}">${dot(m)}</button>`).join('')}</div>
  <div id="plot" tabindex="0" role="group" aria-label="${label}，可用左右方向键查看数值"></div><small id="plotNote"></small>`,
    'plot-panel'
  );
}
// Keep cash-only sessions visible, but do not stretch the overnight wait
// into invented prices. For longer histories plot one equity observation a day.
function plot() {
  const box = $('plot');
  if (!box || !data) return;
  const W = box.clientWidth,
    H = box.clientHeight;
  if (W < 100) return;
  const daily = page === 'daily',
    valueMode = !daily && ui.measure === 'equity';
  const count = ui.range === 'all' ? data.days.length : Math.min(data.days.length, +ui.range);
  const days = daily ? [chosenDay()] : data.days.slice(-count);
  const compact = days.length > 7,
    active = MODELS.filter((m) => !hidden.has(m));
  const windows = [];
  let span = 0;
  for (const d of days) {
    const idx = data.days.indexOf(d);
    const sets = Object.fromEntries(MODELS.map((m) => [m, summary[m].days[idx]]));
    const first = Math.min(d.timing.entry, data.generated);
    const lastTime = Math.max(...MODELS.map((m) => sets[m].points.at(-1)?.[0] ?? first), first);
    const size = compact ? 1 : Math.max(lastTime - first, d.ticket ? 60000 : 1200000);
    windows.push({ d, sets, idx, first, lastTime, offset: span, size });
    span += size;
  }
  const points = {};
  let min = Infinity,
    max = -Infinity;
  const delta = (m, r, v) =>
    !num(v) ? null : valueMode ? v : diff(v, daily ? r.opening : summary[m].initial);
  for (const m of active) {
    const coords = [];
    function add(t, r, v, breakLine = false) {
      const n = delta(m, r, v);
      if (num(n)) {
        min = Math.min(min, n);
        max = Math.max(max, n);
      }
      coords.push({ t, n, breakLine });
    }
    for (const { sets, d, first, offset, size } of windows) {
      const r = sets[m];
      if (compact) {
        if (!offset) add(0, r, r.opening);
        add(offset + size, r, r.equity);
      } else {
        add(offset, r, r.opening);
        let prev = first;
        for (const [ts, v] of r.points) {
          if (ts < first) continue;
          add(offset + ts - first, r, v, ts - prev > 125000 && !!d.ticket);
          prev = ts;
        }
        if (!d.ticket || d.closed) add(offset + size, r, r.equity);
      }
    }
    points[m] = coords;
  }
  const noteEl = $('plotNote');
  noteEl.textContent =
    (daily
      ? '纽约时间 · 相对当日期初权益'
      : compact
        ? '按纽约交易日取期末或最新权益'
        : days.length > 1
          ? '按纽约交易日拼接持仓窗口，省略隔夜空仓时段'
          : '纽约时间 · 每分钟最后观测') +
    (days.some((d) => !d.closed) ? ' · 最近交易日未结算' : '') +
    (daily || !compact ? ' · 长缺口断线' : '');
  if (!num(min) || !num(max)) {
    box.innerHTML = '<div class="empty">暂无可绘制的权益数据</div>';
    return;
  }
  const range = Math.max(max - min, 0.02);
  const scale = 10 ** Math.floor(Math.log10(range / 4));
  const step = ([1, 2, 2.5, 5, 10].find((v) => v * scale >= range / 5) || 10) * scale;
  const low = Math.floor((min - range * 0.055) / step) * step,
    high = Math.ceil((max + range * 0.055) / step) * step;
  const precision =
    step >= 1
      ? Number(!Number.isInteger(step))
      : Math.min(5, Math.ceil(-Math.log10(step)) + Number(step / scale === 2.5));
  const left = Math.max(35, Math.max(fmt(low, precision).length, fmt(high, precision).length) * 7.4 + 13);
  const right = W - 11,
    top = 13,
    bottom = H - 31;
  const x = (t) => left + ((right - left) * t) / span,
    y = (v) => top + ((bottom - top) * (high - v)) / (high - low);
  const baseline = Math.max(low, Math.min(high, valueMode ? summary.BOOK.initial : 0));
  const line = (x1, y1, x2, y2, c, ds = '') =>
    `<path d="M${x1} ${y1}L${x2} ${y2}" stroke="${c}" stroke-dasharray="${ds}"/>`;
  const label = (x0, y0, txt, anchor = 'middle') =>
    `<text x="${x0}" y="${y0}" text-anchor="${anchor}">${esc(txt)}</text>`;
  let svg = `<svg viewBox="0 0 ${W} ${H}" aria-hidden="true"><defs><linearGradient id="tint" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="${colors[ui.model]}" stop-opacity=".13"/><stop offset="1" stop-color="${colors[ui.model]}" stop-opacity=".015"/></linearGradient></defs>`;
  for (let i = 0; i < 12 && low + i * step <= high + step / 100; i++) {
    const v = low + i * step,
      zero = Math.abs(v - baseline) < step / 100;
    svg +=
      line(left, y(v), right, y(v), zero ? '#adbcc3' : '#e7edf0', zero ? '4 3' : '') +
      label(left - 9, y(v) + 4, fmt(Math.abs(v) < 1e-10 ? 0 : v, precision), 'end');
  }
  const labels = Math.max(2, Math.floor((right - left) / 86));
  if (days.length === 1) {
    const s = windows[0];
    const count = Math.max(1, Math.min(labels, Math.floor((s.lastTime - s.first) / 60000)));
    if (s.lastTime - s.first >= 60000)
      for (let i = 0; i <= count; i++) {
        svg += label(
          x((span * i) / count),
          H - 8,
          clock(s.first + (span * i) / count),
          !i ? 'start' : i === count ? 'end' : 'middle'
        );
      }
    else svg += label(left, H - 8, s.d.day, 'start');
  } else {
    let prev = -Infinity;
    for (const w of windows) {
      const xx = x(w.offset + w.size / 2);
      if (!compact && w.offset) svg += line(x(w.offset), top, x(w.offset), bottom, '#bbcace', '3 4');
      if (xx - prev > 54 && (right - xx >= 60 || w === windows.at(-1))) {
        const md = w.d.day.slice(5).replace('-', '/');
        svg += label(Math.min(right - 17, Math.max(left + 17, xx)), H - 8, md);
        prev = xx;
      }
    }
  }
  const order = active.filter((m) => m !== ui.model).reverse();
  if (active.includes(ui.model)) order.push(ui.model);
  for (const m of order) {
    const series = points[m];
    let chunk = [];
    function flush() {
      if (!chunk.length) return;
      const path = chunk.map((p) => x(p.t).toFixed(2) + ' ' + y(p.n).toFixed(2)).join(' L');
      if (m === ui.model)
        svg += `<path d="M${path} L${x(chunk.at(-1).t)} ${bottom} H${x(chunk[0].t)} Z" fill="url(#tint)"/>`;
      svg += `<path d="M${path}" fill="none" stroke="${colors[m]}" stroke-width="${m === ui.model ? 2.3 : 1.75}" stroke-linejoin="round" stroke-linecap="round"/>`;
      chunk = [];
    }
    for (const p of series) {
      if (!num(p.n) || p.breakLine) flush();
      if (num(p.n)) chunk.push(p);
    }
    flush();
    const p = series.at(-1);
    if (p && num(p.n))
      svg += `<circle cx="${x(p.t)}" cy="${y(p.n)}" r="4" fill="${colors[m]}" stroke="white" stroke-width="1.5"/>`;
  }
  box.innerHTML = svg + '<g id="guide"></g></svg><div class="tooltip" id="tip" hidden></div>';
  let cursor = span;
  function pick(t) {
    cursor = Math.max(0, Math.min(span, t));
    if (compact) cursor = Math.min(span, Math.max(1, Math.ceil(cursor)));
    const w = windows.find((s) => s.offset + s.size >= cursor) || windows.at(-1);
    const ts = Math.min(w.first + cursor - w.offset, w.lastTime);
    let txt = `<b>${esc(w.d.day)}${compact || !w.d.ticket ? '' : '　' + clock(ts) + ' 纽约'}</b>`;
    let overlay = line(x(cursor), top, x(cursor), bottom, '#728696', '3 3');
    for (const m of active) {
      const v = points[m].findLast((p) => p.t <= cursor + 0.001);
      const valid = num(v?.n) && (!w.d.ticket || compact || cursor - v.t < 125000);
      txt += row(dot(m), valid ? (valueMode ? fmt(v.n) : signed(v.n)) : '—');
      if (valid) overlay += `<circle cx="${x(cursor)}" cy="${y(v.n)}" r="3" fill="${colors[m]}"/>`;
    }
    $('guide').innerHTML = overlay;
    const tip = $('tip');
    tip.hidden = false;
    tip.innerHTML = txt;
    const width = tip.offsetWidth;
    tip.style.left =
      Math.max(0, Math.min(W - width, x(cursor) + width + 16 < W ? x(cursor) + 9 : x(cursor) - width - 9)) +
      'px';
  }
  const clear = () => {
    $('guide').replaceChildren();
    $('tip').hidden = true;
  };
  box.onpointermove = box.onpointerdown = (e) =>
    pick(((e.clientX - box.getBoundingClientRect().left - left) / (right - left)) * span);
  box.onpointerleave = box.onblur = clear;
  box.onkeydown = (e) => {
    if (e.key === 'Escape') clear();
    if (['ArrowLeft', 'ArrowRight'].includes(e.key)) {
      e.preventDefault();
      pick(cursor + (e.key === 'ArrowLeft' ? -1 : 1) * (compact ? 1 : 60000));
    }
  };
}

function legView(z, d) {
  const b = z.orders.BOOK,
    match = z.matched;
  const name = z.opening ? '开仓' : z.first ? '计划退出' : '退出重试';
  let out = `<div class="row"><h3>${name} · ${clock(z.t)} 纽约</h3>${b ? pill((b.side === 1 ? '买入 ' : '卖出 ') + px(b.intent * d.ticket.info.step)) : ''}</div>`;
  if (!b)
    return (
      out +
      muted('盘口账户已无待平数量，只有对照账户处理余量。') +
      table(
        ['账户', '状态', '成交量', '均价', '费用及摩擦'],
        Object.entries(z.orders).map(([m, v]) => [
          dot(m),
          desc(v.status, stateLabel),
          px(v.qty),
          px(v.price),
          fmt(v.paid, 4),
        ])
      )
    );
  const orders = { BOOK: b, ...(match?.refs || {}) };
  out += muted('委托中价 ' + px(b.midpoint) + '　限价 ' + px(b.limit) + '　·　北京时间 ' + beijing(z.t));
  out += table(
    ['模型', '状态', '成交量', '成交比例', '成交均价', '费用及摩擦', '综合成本 bp'],
    Object.entries(orders).map(([m, v]) => {
      const miss = v.status === 'missing';
      return [
        dot(m),
        desc(v.status, stateLabel),
        miss ? '—' : px(v.qty),
        miss || !v.intent ? '—' : pct(v.lots / v.intent),
        px(v.price),
        miss ? '—' : fmt(v.paid, 4),
        fmt(match?.cost_bp?.[m] ?? v.quote_cost_bp),
      ];
    })
  );
  if (!match) out += muted('对照结果须等成交分钟结束后复核。');
  if (b.problem) out += note(esc(b.problem), 'warn');
  if (b.lots)
    out += muted(
      '盘口成本（bp）　等待 ' +
        signed(b.wait_bp) +
        '　半点差 ' +
        signed(b.spread_bp) +
        '　跨档 ' +
        signed(b.impact_bp) +
        '　佣金 ' +
        signed(b.commission_bp)
    );
  const yn = (x) => (x == null ? '未配对' : x ? '一致' : '存在差异');
  if (b.top)
    out += muted(
      `首档保守成交比例 ${pct(b.top.lots / b.intent, 2)}　·　报价年龄 ${px(b.order_age)} ms，到达时 ${px(b.arrival_age)} ms　·　采样延迟 ${px(b.submit_lag)} ms　·　时钟误差上限 ${px(z.clock?.uncertainty)} ms`
    );
  if (num(z.trades))
    out += muted(
      `聚合成交 ${px(z.trades)} 笔　·　实时与事后逐笔${yn(z.web_check)}　·　聚合成交与分钟线${yn(z.bar_check)}`
    );
  if (z.control_error) out += note(esc(z.control_error), 'warn');
  return out;
}
function daily() {
  const d = chosenDay(),
    k = d.ticket,
    j = data.days.indexOf(d);
  const selector = MODELS.map((m) => {
    const a = summary[m].days[j],
      v = d.accounts?.[m];
    const state = v?.missing?.length
      ? '数据待核'
      : v?.qty
        ? '尚余 ' + px(v.qty) + ' ' + esc(k?.symbol?.replace(/USDT$/, ''))
        : v?.opened
          ? '已退出'
          : isWait(d)
            ? '等待窗口'
            : '无持仓';
    return `<div class="daycard" style="--line:${colors[m]}"><div class="row"><b>${dot(m)}</b>${pill(state)}</div>
   <div class="large">${fmt(a.equity)} <em>USDT</em></div>日内 ${cash(a.pnl)}　<span>期初 ${fmt(a.opening)}</span></div>`;
  }).join('');
  let body =
    panel(
      `<div class="row"><div class="row tight"><h2>${k ? symbol(d) : reason(d)}</h2>${side(k)} ${k ? pill(reason(d)) : ''}</div>${pill(sessionStage(d), 'good')}</div>` +
        muted(
          `纽约时间　${clock(d.timing.signal)} 决策　·　${clock(d.timing.entry)} 开仓　·　${clock(d.timing.exit)} 起退出　·　候选 ${d.universe} 个合约` +
            (k
              ? '　·　开盘涨跌 ' +
                pct(k.change, 2, true) +
                (num(d.ratio) ? '　·　24 小时高低比 ' + fmt(d.ratio) : '')
              : '')
        )
    ) + `<div class="cards">${selector}</div>`;
  if (d.stale || d.pending?.length || d.final?.blocked?.length)
    body += note(
      [
        d.stale ? '标记价已过期' : '',
        d.pending?.length ? '资金费待核' : '',
        d.final?.blocked?.length ? '风险复核，暂停新增风险' : '',
      ]
        .filter(Boolean)
        .join('　·　'),
      'warn'
    );
  if (k && d.legs.length) {
    body += chartShell(true);
    body += panel(
      title('同一笔委托的三种结果') +
        muted('按盘口账户的委托数量重算。综合成本以委托时中价为基准，含成交价差和费用，资金费另列。') +
        d.legs.map((z) => `<div class="leg">${legView(z, d)}</div>`).join('')
    );
  } else
    body += panel(
      muted(d.closed ? '该交易日没有入场成交，余额按结算账本展示。' : '等待信号和可核验的盘口记录。')
    );
  if (d.accounts) {
    const f = d.final;
    body += panel(
      title('独立账户对账') +
        muted(
          '各自按期初权益计算委托量。扣除佣金和额外摩擦，按正负号计入资金费，持仓阶段未扣未来退出费用。'
        ) +
        table(
          ['模型', '期初', '入场量', '已平毛利', '手续费', '额外摩擦', '资金费', '未平毛利', '权益'],
          MODELS.map((m) => {
            const x = d.accounts[m];
            return [
              dot(m),
              fmt(x.capital),
              px(x.entry_qty),
              cash(x.gross),
              fmt(x.commission, 4),
              fmt(x.extra, 4),
              cash(x.funding, 5),
              x.left ? cash(x.marked?.pnl) : '—',
              fmt(x.balance),
            ];
          })
        ) +
        (d.funds.length
          ? details(
              '资金费结算明细（' + d.funds.length + '）',
              table(
                ['北京时间', '公布费率', '结算标记价'],
                d.funds.map((v) => [beijing(v.time), pct(v.rate, 6), px(v.mark)])
              ),
              'funds'
            )
          : muted('尚无入账的资金费记录。')) +
        (f?.risk
          ? details(
              '当日风险核查',
              table(
                ['账户', '观察数', '最长间隔', '最低权益 / 敞口', '日内回撤', '含整分钟高低的回撤'],
                MODELS.map((m) => {
                  const r = f.risk[m];
                  return [
                    dot(m),
                    px(r.count),
                    r.count ? seconds(r.widest_ms / 1000) : '—',
                    pct(r.min_margin),
                    pct(r.drawdown),
                    pct(r.official?.drawdown),
                  ];
                })
              ) +
                muted(
                  '按秒级记录核算当日风险，另用完整分钟的标记价高低复核。总览回撤使用分钟末权益，口径不同。'
                ),
              'risk'
            )
          : '')
    );
  }
  let aux = '';
  if (d.signal?.length) {
    const list = d.signal
      .slice(0, 2)
      .concat(d.signal.slice(2).sort((a, b) => Math.abs(b.change) - Math.abs(a.change)));
    aux += details(
      '当日信号与候选名单（' + list.length + '）',
      muted('BTC、ETH 优先。其他合约需具备至少 20 次有效在池观测并通过波动过滤。') +
        table(
          ['合约', '开盘涨跌', '有效次数', '类别 / 历史条件', '达到 0.6%', '入选'],
          list.map((v, i) => [
            esc(v.symbol),
            pct(v.change, 3, true),
            px(v.prior),
            i < 2 ? '主币' : v.mature ? '满足' : '不足',
            v.hit ? '是' : '否',
            v.symbol === k?.symbol ? pill('入选', 'good') : '—',
          ])
        ),
      'signal'
    );
  }
  if (d.shadow)
    aux += details(
      '独立影子观察 · ' + esc(d.shadow.symbol),
      muted('固定 600 USDT 目标，不进入三个账户和配对样本。') +
        d.shadow.legs
          .map((z) =>
            legView(z, { ticket: { info: { step: z.matched?.intent_qty / z.orders.BOOK?.intent } } })
          )
          .join(''),
      'shadow'
    );
  return body + panel(aux + modelExplain() + details('数据与版本检查', auditDay(d), 'audit'), 'fold');
}
function auditDay(d) {
  const a = d.audit || {};
  return (
    muted(
      `复算 ${a.legs || 0} 个执行分钟，校验 ${px(a.prints || 0)} 条聚合成交。${a.current_code ? '最近登记的执行版本一致。' : '执行版本待核对。'}`
    ) +
    (a.revisions || [])
      .map((r) => muted(`北京时间 ${beijing(r.time)}　程序版本登记　${esc(r.files.join('、'))}`))
      .join('') +
    (a.notices || [])
      .map((v) =>
        note(
          `纽约 ${clock(v[0])}　${v[1] === 'aggregates differ from minute' ? '聚合成交与分钟线存在差异' : esc(v[1])}，详见完整报告。`,
          'warn'
        )
      )
      .join('')
  );
}
function research() {
  const s = data.stats[ui.category + '-' + ui.phase],
    v = s.volume_error,
    c = s.cost_error_bp;
  const comparator = (x, name, scale, unit) => {
    const one = (m) => (num(x.mae[m]) ? fmt(x.mae[m] * scale, 2) : '—');
    const verdict = x.closer
      ? names[x.closer] + ' 误差较小'
      : x.days < data.review
        ? '样本不足'
        : x.different
          ? '误差相同'
          : '假设无差异';
    return panel(
      `<div class="row">${title(name)}${pill(verdict, x.closer ? 'good' : '')}</div>` +
        muted(`${x.days} 个配对日 · 其中 ${x.different} 天两种假设有差异`) +
        `<div class="compare">${['MINUTE', 'FLOW'].map((m) => `<div>${dot(m)}<b>${one(m)} <em>${unit}</em></b></div>`).join('')}</div>` +
        `<div class="track"><div style="width:${Math.min(100, (x.days / data.review) * 100)}%"></div></div>` +
        muted(`首次复核进度　${x.days} / ${data.review} 个有效配对日`)
    );
  };
  const filters =
    group('category', { all: '全部币种', major: '主币', fallback: '补单' }, ui.category) +
    group('phase', { all: '全部阶段', entry: '开仓', exit: '退出' }, ui.phase);
  const rows = [];
  for (const d of [...data.days].reverse()) {
    if (!['major', 'fallback'].includes(d.group) || (ui.category !== 'all' && d.group !== ui.category))
      continue;
    const valid = d.legs.filter((l) => l.matched).every((l) => l.matched.quantity_valid);
    for (const z of d.legs) {
      const x = z.matched;
      if (!z.orders.BOOK || (ui.phase !== 'all' && z.opening !== (ui.phase === 'entry'))) continue;
      rows.push([
        nyLink(d, esc(d.day)),
        `${symbol(d)} · ${z.opening ? '开仓' : z.first ? '退出' : '重试'}`,
        px(x?.intent_qty),
        ...MODELS.map((m) => pct(x?.rates?.[m])),
        ...MODELS.map((m) => fmt(x?.cost_bp?.[m], 2)),
        !d.closed
          ? pill('未结算')
          : x?.quantity_valid && valid
            ? pill(x.cost_valid ? '已配对' : '仅数量', 'good')
            : pill('待核', 'bad'),
      ]);
    }
  }
  return (
    panel(
      `<div class="row"><div>${title('同量比较')}${muted(`累计已结算样本 · 主币 ${s.major} 天，补单 ${s.fallback} 天，共 ${s.orders} 次数量可核委托`)}</div><div class="row filters">${filters}</div></div>`
    ) +
    `<div class="cards two">${comparator(v, '成交比例误差', 100, '个百分点')}${comparator(c, '综合成本误差', 1, 'bp')}</div>` +
    panel(
      title('逐笔执行对比') +
        muted('统一用盘口账户的目标量回放。未结算日只展示明细，不参与上方统计。') +
        table(
          [
            '纽约交易日',
            '委托',
            '目标数量',
            '盘口成交',
            '分钟成交',
            '逐笔成交',
            '盘口 bp',
            '分钟 bp',
            '逐笔 bp',
            '状态',
          ],
          rows,
          '所选范围内暂无盘口委托'
        )
    ) +
    panel(
      title('如何判断哪种假设更接近盘口？') +
        muted(
          '比较成交比例与综合成本的平均绝对误差，越小越接近盘口。先平均同一日的退出尝试，再平均开仓与退出，最后按交易日等权。两种指标分别达到 ' +
            data.review +
            ' 个有效配对日，且两套假设有差异后才做初步归纳。'
        ) +
        muted(
          '数量比较保留有效的零成交。成本只比较三方都有成交价的委托，按买卖方向计算成交价相对委托中价的偏差并加上费用，正值表示付出成本。资金费另计。'
        ) +
        modelExplain()
    )
  );
}

function statusInfo() {
  const stale = failed || !health || !data?.heartbeat || Date.now() - data?.generated > 75000 || !!last()?.stale;
  const closed = health?.closed && last()?.closed && health?.day === last()?.day;
  const prior = [],
    active = [];
  for (const issue of health?.issues || []) {
    if (closed && ['mark_gaps', 'risk_warning', 'missed_entry', 'missed_exit'].includes(issue))
      prior.push(issue);
    else active.push(issue);
  }
  const healthy = !stale && !active.length && (health.ok || prior.length > 0);
  return { prior, active, healthy, stale };
}
function system() {
  const { prior, active, healthy } = statusInfo(),
    d = last();
  const mark = health?.mark_age_s;
  const watch = (health?.stage || data.stage) === 'holding';
  const logs = [];
  for (const r of [...data.days].reverse()) {
    const risk = Object.values(r.final?.risk || {});
    const longest = Math.max(0, ...risk.map((x) => x.widest_ms || 0));
    const gaps = Math.max(0, ...risk.map((x) => x.gaps || 0));
    if (
      gaps ||
      risk.some((x) => x.partial_unknown) ||
      r.audit.notices?.length ||
      !r.audit.current_code ||
      r.final?.blocked?.length ||
      r.pending?.length ||
      r.stale
    ) {
      const notes = [];
      if (gaps) notes.push('标记价最长间隔 ' + seconds(longest / 1000));
      if (risk.some((x) => x.partial_unknown)) notes.push('风险数据不完整');
      if (r.stale) notes.push('标记价过期');
      if (r.final?.blocked?.length) notes.push('风险保护');
      if (r.pending?.length) notes.push('资金费待核');
      if (!r.audit.current_code) notes.push('版本差异');
      if (r.audit.notices?.length) notes.push(r.audit.notices.length + ' 项数据差异');
      logs.push([nyLink(r, esc(r.day)), symbol(r), r.closed ? '已结算' : '进行中', notes.join(' · ')]);
    }
  }
  for (const s of data.missing || []) logs.push([esc(s), '—', '缺报', '未发现该工作日账本']);
  const issues = active.map((i) => desc(i, issueLabels)).join(' · ');
  return (
    panel(
      `<div class="row"><h2>模拟进程</h2>${pill(healthy ? '运行正常' : stale ? '状态待核' : '需要检查', healthy ? 'good' : 'bad')}</div>` +
        `<div class="sysgrid">${row('运行阶段', desc(health?.stage || data.stage, stages))}${row('心跳距采样', seconds(health?.heartbeat_age_s))}
    ${row('标记价距采样', num(mark) ? seconds(mark) : watch ? '待核' : '当前无需监测')}${row('最近交易日', esc(health?.day || d.day))}
    ${row('结算状态', d.closed ? '已结算' : sessionStage(d))}${row('账本更新时间（北京）', beijing(data.generated))}</div>` +
        (issues ? note(issues, 'warn') : '') +
        (prior.length
          ? note(
              '最近结算日留有历史记录　' + prior.map((i) => desc(i, issueLabels)).join(' · ') + '。详见下表。'
            )
          : '') +
        muted(
          '页面每 20 秒读取一次健康摘要。心跳应小于 45 秒，持仓阶段标记价应小于 10 秒。周末和交易时段外的空闲属于正常状态。'
        )
    ) +
    panel(
      title('历史数据质量') +
        muted('保留已结束交易日的采样缺口、核对差异与风险记录。历史缺口不等于当前断线。') +
        table(['纽约交易日', '合约', '阶段', '核查记录'], logs, '暂无异常记录')
    ) +
    panel(
      title('运行与审计') +
        `<div class="sysgrid">${row('策略', esc(data.experiment))}${row('冻结参数摘要', esc(data.spec.slice(0, 16)))}
    ${row('报告运行日', data.days.length)}${row('缺报工作日', data.missing?.length || 0)}
    ${row('盘口数据', 'Binance USDⓈ-M 公开行情')}${row('执行方式', '模拟交易 · 只读')}</div>` +
        details('最近交易日核查', auditDay(d), 'latestAudit') +
        muted(
          '纽约工作日 09:15 开始准备，10:00 决策，10:01 开仓，18:01 起退出。按纽约当地时间自动切换夏令时。'
        ) +
        `<div class="row links"><a class="link" href="/api/status" target="_blank" rel="noopener">账户状态 JSON</a><a class="link" href="/health/observer" target="_blank" rel="noopener">进程健康 JSON</a></div>`
    )
  );
}
function download() {
  const list = [
    [
      '北京时间',
      '纽约交易日',
      '合约',
      '方向',
      '状态',
      '模型',
      '期初权益',
      '期末或标记权益',
      '日内盈亏',
      '累计盈亏',
      '累计收益率（小数）',
      '佣金',
      '额外摩擦',
      '资金费',
      '剩余数量',
    ],
  ];
  data.days.forEach((d, i) =>
    MODELS.forEach((m) => {
      const a = summary[m],
        r = a.days[i],
        v = d.accounts?.[m];
      const symbol = /^[A-Z0-9_]+$/.test(d.ticket?.symbol) ? d.ticket.symbol : '';
      list.push([
        beijing(data.generated),
        d.day,
        symbol,
        d.ticket ? (d.ticket.side === 1 ? '多' : '空') : '',
        sessionStage(d),
        names[m],
        r.opening,
        r.equity,
        r.pnl,
        diff(r.equity, a.initial),
        r.cumulative,
        v?.commission,
        v?.extra,
        v?.funding,
        v?.qty,
      ]);
    })
  );
  const csv = list
    .map((r) =>
      r
        .map((v) => {
          const s = num(v) ? String(+v.toFixed(9)) : String(v ?? '').replace(/^[=+@-]/, "'$&");
          return '"' + s.replaceAll('"', '""') + '"';
        })
        .join(',')
    )
    .join('\r\n');
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob(['\ufeff', csv], { type: 'text/csv;charset=utf-8' }));
  link.download = 'NY8-' + last().day + '.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
function render() {
  const focus = document.activeElement,
    active = focus?.dataset?.select;
  const expanded = new Set([...document.querySelectorAll('details[open]')].map((x) => x.dataset.detail));
  const scrolled = [...document.querySelectorAll('.scroll')].map((el) => el.scrollLeft);
  const [route, day] = location.hash.slice(1).split('/');
  page = Object.hasOwn(pages, route) ? route : 'overview';
  chosen = /^\d{4}-\d{2}-\d{2}$/.test(day) ? day : '';
  $('nav').innerHTML = Object.entries(pages)
    .map(
      ([v, label]) => `<a href="#${v}" ${v === page ? 'aria-current="page"' : ''}>${icon(v, 18)}${label}</a>`
    )
    .join('');
  document.title = pages[page] + ' · NY8 日内模拟';
  $('title').textContent = headings[page];
  if (!data) {
    if (failed) {
      $('content').innerHTML = panel(
        '<h2>暂时无法读取模拟账本</h2><p>请检查登录与网络，系统将自动重试。</p><button data-action="refresh">重新加载</button>',
        'empty'
      );
      $('live').textContent = '连接异常';
    }
    return;
  }
  const status = statusInfo();
  const d = last(),
    summaryNow = summary[ui.model];
  $('live').innerHTML =
    `<a href="#system"><span class="pulse ${status.healthy ? '' : 'offline'}"></span>${status.healthy ? '运行正常' : '状态待核'}</a><span title="每 20 秒自动更新">北京 ${beijing(data.generated).slice(5)}</span>`;
  const intro = {
    overview: `${data.days[0].day} 至 ${d.day}　·　${data.days.length} 个运行日，${summaryNow.settled} 天已结算`,
    daily: '按纽约交易日查看信号、持仓、执行过程与费用',
    research: '以实时盘口模拟为基准，分别比较成交比例与综合成本',
    system: '独立查看进程健康、行情时效和历史核查记录',
  };
  $('subtitle').textContent = intro[page];
  let tools = '';
  if (page === 'overview') {
    tools =
      select(
        'model',
        MODELS.map((m) => [m, names[m] + '账户']),
        ui.model,
        '选择账户'
      ) + `<button class="btn" data-action="csv">${icon('download')}导出 CSV</button>`;
  } else if (page === 'daily') {
    const i = data.days.indexOf(chosenDay());
    tools =
      `<div class="stepper"><button data-action="prev" ${!i ? 'disabled' : ''} aria-label="上一日">${icon('back')}</button>` +
      select(
        'day',
        [...data.days].reverse().map((v) => [v.day, v.day]),
        chosenDay().day,
        '纽约交易日'
      ) +
      `<button data-action="next" ${i === data.days.length - 1 ? 'disabled' : ''} aria-label="下一日">${icon('next')}</button></div>`;
  }
  $('controls').innerHTML =
    tools +
    `<button class="btn refresh" aria-label="立即刷新" title="每 20 秒自动更新，点击立即刷新" data-action="refresh">${icon('refresh', 18)}</button>`;
  let warnings = '';
  if (failed) warnings += note('请求失败，保留上次快照。请检查网络或重新登录。', 'warn');
  else if (!status.healthy)
    warnings += note('进程健康或数据时效需核对。<a class="link" href="#system">查看系统状态</a>', 'warn');
  else if (!summaryNow.complete && page === 'overview') {
    warnings += `<a class="history-note" href="#system">${icon('help', 15)}部分观测缺失或待核，统计基于现有记录。查看详情 ${icon('next', 14)}</a>`;
  }
  $('notice').innerHTML = warnings;
  $('content').innerHTML = { overview, daily, research, system }[page]();
  if (active) document.querySelector('[data-select="' + active + '"]')?.focus({ preventScroll: true });
  document.querySelectorAll('details').forEach((el) => {
    el.open = expanded.has(el.dataset.detail);
  });
  document.querySelectorAll('.scroll').forEach((el, i) => {
    el.scrollLeft = scrolled[i] || 0;
  });
  plot();
}
async function request(path) {
  const r = await fetch(path, {
    cache: 'no-store',
    credentials: 'same-origin',
    redirect: 'error',
    signal: AbortSignal.timeout(16000),
  });
  if (!r.ok) throw Error('HTTP ' + r.status);
  return r.json();
}
async function refresh() {
  if (busy) return;
  busy = true;
  document.body.classList.add('busy');
  try {
    const [report, h] = await Promise.all([
      request('/api/report'),
      request('/health/observer').catch(() => null),
    ]);
    if (!report.days?.length || !num(report.generated)) throw Error('empty report');
    const sums = Object.fromEntries(MODELS.map((m) => [m, summarize(report, m)]));
    data = report;
    health = h;
    summary = sums;
    failed = false;
  } catch {
    failed = true;
  } finally {
    busy = false;
    document.body.classList.remove('busy');
  }
  render();
}
document.addEventListener('change', (e) => {
  const k = e.target.dataset.select;
  if (!k) return;
  if (k === 'day') {
    location.hash = 'daily/' + e.target.value;
    return;
  }
  ui[k] = e.target.value;
  if (k === 'model') hidden.delete(ui.model);
  render();
});
document.addEventListener('click', (e) => {
  const el = e.target.closest('[data-action]');
  if (!el) return;
  const { action, value } = el.dataset;
  if (action === 'refresh') {
    refresh();
    return;
  }
  if (action === 'csv') {
    download();
    return;
  }
  if (action === 'legend') {
    if (hidden.has(value)) hidden.delete(value);
    else if (hidden.size < MODELS.length - 1) hidden.add(value);
  } else if (action === 'more') {
    historyLimit += 25;
  } else if (action === 'prev' || action === 'next') {
    const d = data.days[data.days.indexOf(chosenDay()) + (action === 'next' ? 1 : -1)];
    if (d) location.hash = 'daily/' + d.day;
    return;
  } else if (Object.hasOwn(ui, action)) {
    ui[action] = value;
  }
  render();
});
window.addEventListener('hashchange', () => {
  hidden.clear();
  render();
  window.scrollTo(0, 0);
});
window.addEventListener('resize', plot);
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) refresh();
});
setInterval(() => {
  if (!document.hidden) refresh();
}, 20000);
render();
refresh();
