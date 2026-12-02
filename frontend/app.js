/* KütüphaneGöz — Akıllı Çalışma Alanı Kontrol Paneli
 * Veri: data/timeline.js (masa_analiz.py --export ile üretilir)
 */
(() => {
  const D = window.DEMO_DATA;
  if (!D) {
    document.body.innerHTML = '<p style="padding:40px">data/timeline.js bulunamadı. Önce masa_analiz.py --export çalıştırın.</p>';
    return;
  }

  // ---------- SABİTLER & SVG İKONLAR ----------
  const STATE = {
    BOS:        { label: 'Boş',        color: '#10b981' },
    DOLU:       { label: 'Dolu',       color: '#f43f5e' },
    MOLA:       { label: 'Molada',     color: '#f59e0b' },
    SURE_DOLDU: { label: 'Süre doldu', color: '#06b6d4' },
  };
  const TR_ITEM = {
    laptop: 'Laptop', backpack: 'Sırt çantası', handbag: 'El çantası', suitcase: 'Valiz',
    bottle: 'Şişe', cup: 'Bardak', mouse: 'Mouse', keyboard: 'Klavye',
    'cell phone': 'Telefon', book: 'Kitap', person: 'Öğrenci',
  };
  const SVG = {
    play: '<polygon points="6 4 20 12 6 20 6 4"/>',
    pause: '<rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/>',
    person: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="7" r="4"/><path d="M5.5 21a6.5 6.5 0 0 1 13 0"/></svg>',
    laptop: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="12" rx="2"/><line x1="2" x2="22" y1="20" y2="20"/></svg>',
    backpack: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M5 10a7 7 0 0 1 14 0v9a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2z"/><path d="M9 6V4a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2v2"/><path d="M8 14h8"/></svg>',
    bottle: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10 2h4v3l2 3v12a2 2 0 0 1-2 2h-4a2 2 0 0 1-2-2V8l2-3z"/></svg>',
    item: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="6" width="16" height="12" rx="2"/></svg>',
  };
  const itemSvg = (cls) => {
    if (cls === 'laptop' || cls === 'keyboard') return SVG.laptop;
    if (cls === 'backpack' || cls === 'handbag' || cls === 'suitcase') return SVG.backpack;
    if (cls === 'bottle' || cls === 'cup') return SVG.bottle;
    return SVG.item;
  };

  const VIEW_TITLES = {
    overview: 'Genel Bakış',
    floorplan: 'Kütüphane Kat Planı',
    camera: 'Canlı Kamera Akışı',
    analytics: 'Analitik ve Olay Kaydı',
  };

  const START_CLOCK = 16 * 3600 + 22 * 60 + 30;
  const LIMIT = D.meta.limit;
  const STEP = D.meta.step;
  const N = D.desks.length;

  // ---------- ELEMANLAR ----------
  const $ = (id) => document.getElementById(id);
  const video = $('video');
  const overlay = $('overlay');
  const octx = overlay.getContext('2d');
  const chart = $('chart');
  const cctx = chart.getContext('2d');
  const chartY = $('chartY');
  const yctx = chartY.getContext('2d');
  const chartScroll = $('chartScroll');
  const chartTip = $('chartTip');

  // ---------- DURUM ----------
  let selected = null;
  let filter = 'ALL';
  let seeking = false;
  let lastT = 0;
  let lastIdx = -1;
  const overrides = {};
  const resetEvents = [];
  const tileCache = {};
  let detailSig = '';
  let eventSig = '';

  // ---------- YARDIMCILAR ----------
  const pad = (n) => String(n).padStart(2, '0');
  const mmss = (s) => { s = Math.max(0, Math.floor(s)); return `${pad(Math.floor(s / 60))}:${pad(s % 60)}`; };
  const clock = (t) => {
    const s = Math.floor(START_CLOCK + t);
    return `${pad(Math.floor(s / 3600) % 24)}:${pad(Math.floor(s / 60) % 60)}:${pad(s % 60)}`;
  };
  const idxAt = (t) => Math.max(0, Math.min(D.times.length - 1, Math.floor(t / STEP + 1e-6)));
  const duration = () => (isFinite(video.duration) && video.duration > 0 ? video.duration : D.meta.duration);
  const deskById = Object.fromEntries(D.desks.map((d) => [d.id, d]));
  const deskName = (id) => (deskById[id] ? deskById[id].name : `Masa ${id}`);
  const shortTag = (d) => d.name.replace(/^Masa\s+/i, 'M');

  function pointInPoly(x, y, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j];
      if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }

  const since = {};
  for (const d of D.desks) {
    const st = D.desk_states[d.id].state;
    const arr = new Array(st.length);
    let start = D.times[0];
    for (let i = 0; i < st.length; i++) {
      if (i > 0 && st[i] !== st[i - 1]) start = D.times[i];
      arr[i] = start;
    }
    since[d.id] = arr;
  }

  function deskInfo(id, t) {
    const s = D.desk_states[id];
    const i = idxAt(t);
    const ov = overrides[id];
    if (ov && t >= ov.t && t < ov.until) {
      return { state: 'BOS', items: [], person: false, remaining: null, overdue: null, reset: true, since: ov.t, i };
    }
    const state = s.state[i];
    let remaining = null, overdue = null;
    const cs = s.countdown_start[i];
    if (state === 'MOLA' && cs != null) remaining = Math.max(0, LIMIT - (t - cs));
    if (state === 'SURE_DOLDU' && cs != null) overdue = Math.max(0, t - cs - LIMIT);
    return { state, items: s.items[i], person: s.person[i], remaining, overdue, reset: false, since: since[id][i], i };
  }

  // ---------- MİMARİ KAT PLANI (GERÇEK KÜTÜPHANE SIRALARI) ----------
  function buildFloorplan() {
    const withCenter = D.desks.map((d) => ({
      d,
      cx: d.polygon.reduce((s, p) => s + p[0], 0) / d.polygon.length,
      cy: d.polygon.reduce((s, p) => s + p[1], 0) / d.polygon.length,
    })).sort((a, b) => a.cy - b.cy);

    // Kamera Y konumuna göre fiziksel masa sıralarına (Sıra A, B, C, D) grupla
    const rows = [];
    for (const item of withCenter) {
      const last = rows[rows.length - 1];
      if (!last || item.cy - last[last.length - 1].cy > 98) {
        rows.push([item]);
      } else {
        last.push(item);
      }
    }
    const container = $('floorRows');
    container.innerHTML = '';
    const letters = 'ABCDEFGH';
    rows.forEach((row, rIdx) => {
      row.sort((a, b) => a.cx - b.cx);
      const rowEl = document.createElement('div');
      rowEl.className = 'bench-row';

      const tag = document.createElement('span');
      tag.className = 'bench-tag';
      tag.textContent = `Sıra ${letters[rIdx] || rIdx + 1}`;
      rowEl.appendChild(tag);

      const group = document.createElement('div');
      group.className = 'bench-group';
      group.style.setProperty('--cols', row.length);
      for (const { d } of row) {
        const pod = document.createElement('div');
        pod.className = 'desk-pod';
        pod.id = `desk-${d.id}`;
        pod.addEventListener('click', () => selectDesk(d.id));
        group.appendChild(pod);
      }
      rowEl.appendChild(group);
      container.appendChild(rowEl);
    });
  }

  function matchesFilter(st) {
    if (filter === 'ALL') return true;
    if (filter === 'AVAILABLE') return st === 'BOS' || st === 'SURE_DOLDU';
    return st === filter;
  }

  function renderPod(d, info, t) {
    const el = document.getElementById(`desk-${d.id}`);
    if (!el) return;
    const st = info.state;
    let timer = '', sub = '', bar = 0;
    if (info.reset) sub = 'Görevli boşalttı';
    else if (st === 'BOS') sub = 'Müsait';
    else if (st === 'DOLU') sub = `${mmss(t - info.since)} aktif`;
    else if (st === 'MOLA') {
      timer = mmss(info.remaining);
      sub = 'Geri sayım';
      bar = Math.round((info.remaining / LIMIT) * 100);
    } else if (st === 'SURE_DOLDU') {
      timer = `+${mmss(info.overdue)}`;
      sub = 'Oturulabilir';
    }

    const icons = (info.person ? SVG.person : '') + info.items.map(itemSvg).join('');
    const html =
      `<div class="desk-surface">` +
        `<div class="desk-head"><span class="desk-name">${d.name}</span><span class="desk-dot"></span></div>` +
        `<div class="desk-mid">${timer ? `<span class="desk-timer">${timer}</span>` : `<span class="desk-sub">${sub}</span>`}<span class="desk-items">${icons}</span></div>` +
        (timer ? `<div class="desk-sub">${sub}</div>` : '') +
        (st === 'MOLA' ? `<div class="desk-bar" style="width:${bar}%"></div>` : '') +
      `</div>` +
      `<div class="chair-sil"></div>`;

    const cls = `desk-pod ${st}${selected === d.id ? ' selected' : ''}${matchesFilter(st) ? '' : ' dim'}`;
    if (tileCache[d.id] !== html) { el.innerHTML = html; tileCache[d.id] = html; }
    if (el.className !== cls) el.className = cls;
  }

  // ---------- KAMERA ÜSTÜ ÇİZİM ----------
  function resizeCanvas(cv) {
    const r = cv.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(r.width * dpr), h = Math.round(r.height * dpr);
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    return { w, h, dpr };
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function drawOverlay(t, infos) {
    const { w, h, dpr } = resizeCanvas(overlay);
    if (!w || !h) return;
    octx.clearRect(0, 0, w, h);
    const sx = w / D.meta.width, sy = h / D.meta.height;

    if ($('toggleBoxes').checked) {
      const boxes = D.boxes[idxAt(t)] || [];
      octx.lineWidth = 1.5 * dpr;
      octx.font = `600 ${10.5 * dpr}px Plus Jakarta Sans, Segoe UI, sans-serif`;
      for (const [cls, conf, x1, y1, x2, y2] of boxes) {
        const c = cls === 'person' ? '#c084fc' : '#22d3ee';
        octx.strokeStyle = c;
        octx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
        const label = `${TR_ITEM[cls] || cls} ${Math.round(conf * 100)}%`;
        const tw = octx.measureText(label).width + 8 * dpr;
        const ly = Math.max(2 * dpr, y1 * sy - 16 * dpr);
        octx.fillStyle = c;
        octx.fillRect(x1 * sx, ly, tw, 15 * dpr);
        octx.fillStyle = '#090a0f';
        octx.fillText(label, x1 * sx + 4 * dpr, ly + 11 * dpr);
      }
    }

    if (!$('toggleZones').checked) return;
    const blink = (Math.floor(performance.now() / 650) % 2) === 0;
    for (const d of D.desks) {
      const info = infos[d.id];
      const col = STATE[info.state].color;
      const path = new Path2D();
      d.polygon.forEach(([x, y], k) => (k ? path.lineTo(x * sx, y * sy) : path.moveTo(x * sx, y * sy)));
      path.closePath();
      let alpha = info.state === 'BOS' ? 0.08 : 0.2;
      if (info.state === 'SURE_DOLDU' && blink) alpha = 0.34;
      octx.fillStyle = col + Math.round(alpha * 255).toString(16).padStart(2, '0');
      octx.fill(path);
      octx.lineWidth = (selected === d.id ? 3 : 1.75) * dpr;
      octx.strokeStyle = selected === d.id ? '#ffffff' : col;
      octx.stroke(path);

      // Kompakt etiket (d.name tabanlı, dar poligonlarda komşuya taşmaz)
      let label = shortTag(d);
      if (info.state === 'MOLA') label += ` ${mmss(info.remaining)}`;
      else if (info.state === 'SURE_DOLDU') label += ' !';
      else if (info.state === 'DOLU') label += ' ●';
      octx.font = `700 ${9.5 * dpr}px JetBrains Mono, monospace`;
      const tw = octx.measureText(label).width + 8 * dpr;
      const [lx, ly] = [d.polygon[0][0] * sx + 4 * dpr, d.polygon[0][1] * sy + 4 * dpr];
      roundRect(octx, lx, ly, tw, 16 * dpr, 4 * dpr);
      octx.fillStyle = col;
      octx.fill();
      octx.fillStyle = info.state === 'DOLU' ? '#fff' : '#090a0f';
      octx.fillText(label, lx + 4 * dpr, ly + 11.5 * dpr);
    }
  }

  // ---------- METRİKLER ----------
  function renderStats(infos) {
    const c = { BOS: 0, DOLU: 0, MOLA: 0, SURE_DOLDU: 0 };
    Object.values(infos).forEach((i) => c[i.state]++);
    $('statBos').textContent = c.BOS;
    $('statDolu').textContent = c.DOLU;
    $('statMola').textContent = c.MOLA;
    $('statSure').textContent = c.SURE_DOLDU;

    const occ = Math.round(((c.DOLU + c.MOLA) / N) * 100);
    const avail = c.BOS + c.SURE_DOLDU;
    $('occPct').textContent = `${occ}%`;
    $('occBar').style.width = `${occ}%`;
    $('heroNum').textContent = avail;
    $('navAvailPill').textContent = avail;
    $('headerSummary').textContent = `${N} masa · ${avail} müsait`;
  }

  // ---------- OLAY KAYDI ----------
  function eventText(e) {
    const m = `<b>${deskName(e.desk)}</b>`;
    const items = (e.items || []).map((i) => (TR_ITEM[i] || i).toLowerCase()).join(', ');
    switch (e.to) {
      case 'DOLU': return `${m} doldu — öğrenci oturdu`;
      case 'MOLA': return `${m}: eşya var${items ? ` (${items})` : ''}, kişi yok — geri sayım`;
      case 'SURE_DOLDU': return `${m}: süre doldu — <b>boş kabul edildi</b>`;
      case 'BOS': return e.from === 'DOLU' ? `${m} boşaldı` : `${m}: eşyalar alındı, boşaldı`;
      case 'RESET': return `${m} görevli tarafından boşaltıldı`;
      default: return `${m}: ${e.to}`;
    }
  }

  function renderEvents(t) {
    const list = [...D.events, ...resetEvents].filter((e) => e.t <= t).sort((a, b) => b.t - a.t);
    const sig = list.map((e) => `${e.t}-${e.desk}-${e.to}`).join(',');
    if (sig === eventSig) return;
    eventSig = sig;
    $('eventCount').textContent = `${list.length} kayıt`;
    const ul = $('events');
    if (!list.length) { ul.innerHTML = '<li class="empty">Henüz kayıt yok. Oynatmayı başlatın.</li>'; return; }
    ul.innerHTML = list.slice(0, 50).map((e) =>
      `<li class="${e.to}" data-t="${e.t}" data-desk="${e.desk}"><span class="ev-time">${clock(e.t)}</span><span>${eventText(e)}</span></li>`
    ).join('');
  }
  $('events').addEventListener('click', (ev) => {
    const li = ev.target.closest('li[data-t]');
    if (!li) return;
    seek(Math.max(0, +li.dataset.t - 2));
    selectDesk(+li.dataset.desk);
  });

  function toast(e) {
    const el = document.createElement('div');
    el.className = `toast ${e.to}`;
    const name = deskName(e.desk);
    const title = e.to === 'SURE_DOLDU' ? `${name} — süre doldu` : `${name} — geri sayım başladı`;
    const body = e.to === 'SURE_DOLDU'
      ? 'Sahibi süre boyunca dönmedi; masa artık boş kabul ediliyor.'
      : 'Masada eşya tespit edildi, kişi yok.';
    el.innerHTML = `<b>${title}</b>${body}`;
    $('toasts').appendChild(el);
    setTimeout(() => { el.classList.add('out'); setTimeout(() => el.remove(), 300); }, 4200);
  }

  function buildMarkers() {
    const dur = duration();
    $('seek').max = dur;
    $('timelineMarkers').innerHTML = D.events
      .filter((e) => e.to === 'SURE_DOLDU' || e.to === 'MOLA' || e.to === 'DOLU')
      .map((e) => `<i class="marker ${e.to === 'SURE_DOLDU' ? 'sure' : e.to === 'MOLA' ? 'mola' : 'dolu'}" style="left:${(e.t / dur) * 100}%" title="${clock(e.t)} ${deskName(e.desk)}"></i>`)
      .join('');
  }

  // ---------- KAYDIRMALI DOLULUK GRAFİĞİ ----------
  let chartZoom = 2.5;
  const chartCounts = D.times.map((_, i) => {
    const c = { BOS: 0, DOLU: 0, MOLA: 0, SURE_DOLDU: 0 };
    for (const d of D.desks) c[D.desk_states[d.id].state[i]]++;
    return c;
  });

  function drawChart(t, autoScroll = true) {
    const viewW = chartScroll.clientWidth || 400;
    const cssW = Math.max(viewW, Math.round(viewW * chartZoom));
    const cssH = 205;
    const dpr = window.devicePixelRatio || 1;
    const T = 10 * dpr, B = 24 * dpr, L = 12 * dpr, R = 14 * dpr;

    const yw = Math.round(32 * dpr), yh = Math.round(cssH * dpr);
    if (chartY.width !== yw || chartY.height !== yh) { chartY.width = yw; chartY.height = yh; }
    yctx.clearRect(0, 0, yw, yh);
    const ph = yh - T - B;
    const Y = (v) => T + ph - (v / N) * ph;
    yctx.fillStyle = '#6e768c';
    yctx.font = `${10 * dpr}px JetBrains Mono, monospace`;
    yctx.textAlign = 'right';
    const yStep = Math.max(1, Math.round(N / 4));
    for (let v = 0; v <= N; v += yStep) {
      yctx.fillText(String(v), yw - 6 * dpr, Y(v) + 3 * dpr);
    }

    chart.style.width = `${cssW}px`;
    const w = Math.round(cssW * dpr), h = yh;
    if (chart.width !== w || chart.height !== h) { chart.width = w; chart.height = h; }
    cctx.clearRect(0, 0, w, h);
    const pw = w - L - R;
    const dur = duration();
    const X = (tt) => L + (tt / dur) * pw;

    cctx.strokeStyle = 'rgba(255,255,255,0.06)'; cctx.lineWidth = 1;
    for (let v = 0; v <= N; v += yStep) {
      cctx.beginPath(); cctx.moveTo(L, Y(v)); cctx.lineTo(w - R, Y(v)); cctx.stroke();
    }
    const tickSec = chartZoom >= 4 ? 30 : chartZoom >= 2 ? 60 : 120;
    cctx.fillStyle = '#6e768c'; cctx.font = `${10 * dpr}px JetBrains Mono, monospace`;
    cctx.textAlign = 'center';
    for (let tt = 0; tt <= dur; tt += tickSec) {
      const gx = X(tt);
      cctx.strokeStyle = 'rgba(255,255,255,0.04)';
      cctx.beginPath(); cctx.moveTo(gx, T); cctx.lineTo(gx, T + ph); cctx.stroke();
      cctx.fillText(clock(tt).slice(0, 5), gx, h - 6 * dpr);
    }
    cctx.textAlign = 'start';

    const layers = [['DOLU', '#f43f5e'], ['MOLA', '#f59e0b'], ['SURE_DOLDU', '#06b6d4']];
    const base = new Array(D.times.length).fill(0);
    for (const [key, col] of layers) {
      cctx.beginPath();
      D.times.forEach((tt, i) => { const v = base[i] + chartCounts[i][key]; i ? cctx.lineTo(X(tt), Y(v)) : cctx.moveTo(X(tt), Y(v)); });
      for (let i = D.times.length - 1; i >= 0; i--) cctx.lineTo(X(D.times[i]), Y(base[i]));
      cctx.closePath();
      cctx.fillStyle = col + 'b0';
      cctx.fill();
      D.times.forEach((_, i) => (base[i] += chartCounts[i][key]));
    }

    cctx.fillStyle = 'rgba(9,10,15,.52)';
    cctx.fillRect(X(t), T, Math.max(0, w - R - X(t)), ph);
    cctx.strokeStyle = '#ffffff'; cctx.lineWidth = 1.75 * dpr;
    cctx.beginPath(); cctx.moveTo(X(t), T); cctx.lineTo(X(t), T + ph); cctx.stroke();

    if (autoScroll && $('chartFollow').checked && cssW > viewW) {
      const curPx = X(t) / dpr;
      const margin = viewW * 0.25;
      if (curPx < chartScroll.scrollLeft + margin || curPx > chartScroll.scrollLeft + viewW - margin) {
        chartScroll.scrollLeft = Math.max(0, curPx - viewW * 0.35);
      }
    }
  }

  let cDrag = null;
  chartScroll.addEventListener('mousedown', (ev) => {
    if (ev.button !== 0) return;
    cDrag = { startX: ev.clientX, startScroll: chartScroll.scrollLeft, moved: false };
    chartScroll.classList.add('dragging');
  });
  window.addEventListener('mousemove', (ev) => {
    if (!cDrag) return;
    const dx = ev.clientX - cDrag.startX;
    if (Math.abs(dx) > 4) cDrag.moved = true;
    if (cDrag.moved) chartScroll.scrollLeft = cDrag.startScroll - dx;
  });
  window.addEventListener('mouseup', (ev) => {
    if (!cDrag) return;
    const wasMoved = cDrag.moved;
    cDrag = null;
    chartScroll.classList.remove('dragging');
    if (!wasMoved && ev.target === chart) {
      const r = chart.getBoundingClientRect();
      const frac = (ev.clientX - r.left - 12) / (r.width - 26);
      seek(Math.max(0, Math.min(1, frac)) * duration());
    }
  });
  chartScroll.addEventListener('wheel', (ev) => {
    if (chartScroll.scrollWidth <= chartScroll.clientWidth) return;
    ev.preventDefault();
    chartScroll.scrollLeft += (Math.abs(ev.deltaX) > Math.abs(ev.deltaY) ? ev.deltaX : ev.deltaY);
  }, { passive: false });

  chart.addEventListener('mousemove', (ev) => {
    if (cDrag && cDrag.moved) { chartTip.style.display = 'none'; return; }
    const r = chart.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (ev.clientX - r.left - 12) / (r.width - 26)));
    const tt = frac * duration();
    const c = chartCounts[idxAt(tt)];
    chartTip.innerHTML =
      `<b class="mono">${clock(tt)}</b> <span class="muted">(${mmss(tt)})</span><br>` +
      `Dolu: <b>${c.DOLU}</b> · Mola: <b>${c.MOLA}</b> · Süre: <b>${c.SURE_DOLDU}</b> · Boş: <b>${c.BOS}</b>`;
    chartTip.style.display = 'block';
    const outer = chartScroll.parentElement.getBoundingClientRect();
    const x = ev.clientX - outer.left + 12;
    const maxL = outer.width - chartTip.offsetWidth - 8;
    chartTip.style.left = `${Math.max(36, Math.min(maxL, x))}px`;
  });
  chart.addEventListener('mouseleave', () => { chartTip.style.display = 'none'; });

  document.querySelectorAll('.zoom-btn').forEach((b) => b.addEventListener('click', () => {
    chartZoom = +b.dataset.zoom;
    document.querySelectorAll('.zoom-btn').forEach((x) => x.classList.toggle('active', x === b));
    drawChart(video.currentTime || 0, true);
  }));

  // ---------- SAĞ İNCELEME ÇEKMECESİ ----------
  function selectDesk(id) {
    selected = (id == null || selected === id) ? null : id;
    detailSig = '';
    $('inspector').classList.toggle('open', selected != null);
    $('btnCloseInspector').style.display = selected == null ? 'none' : 'grid';
    Object.keys(tileCache).forEach((k) => delete tileCache[k]);
    tick(true);
  }
  $('btnCloseInspector').addEventListener('click', () => selectDesk(null));

  function renderDetail(t, infos) {
    const body = $('detailBody');
    if (selected == null) {
      if (detailSig !== 'none') {
        body.className = 'detail-empty';
        body.textContent = 'Kat planından veya kameradan bir masa seçtiğinizde canlı tespit bilgileri burada açılır.';
        detailSig = 'none';
      }
      return;
    }
    const d = deskById[selected];
    const info = infos[selected];
    let timerRow = '';
    if (info.state === 'MOLA') timerRow = `<div class="detail-row"><span>Kalan süre</span><b class="mono" style="color:var(--mola)">${mmss(info.remaining)}</b></div>`;
    if (info.state === 'SURE_DOLDU') timerRow = `<div class="detail-row"><span>Süre aşımı</span><b class="mono" style="color:var(--sure)">+${mmss(info.overdue)}</b></div>`;
    const items = info.items.length ? info.items.map((i) => TR_ITEM[i] || i).join(', ') : 'Tespit yok';
    const canReset = info.state === 'MOLA' || info.state === 'SURE_DOLDU';
    const sig = [selected, info.state, info.person, items, timerRow, Math.floor(t - info.since), info.reset].join('|');
    if (sig !== detailSig) {
      detailSig = sig;
      body.className = '';
      const hist = D.desk_states[selected].state.map((s) => `<i style="background:${STATE[s].color}"></i>`).join('');
      body.innerHTML =
        `<div class="detail-title"><b>${d.name}</b><span class="status-pill" style="background:${STATE[info.state].color}22;color:${STATE[info.state].color}">${STATE[info.state].label}</span></div>` +
        `<div class="detail-row"><span>Kişi</span><b>${info.person ? 'Masada' : 'Yok'}</b></div>` +
        `<div class="detail-row"><span>Eşyalar</span><b>${items}</b></div>` +
        `<div class="detail-row"><span>Mevcut süre</span><b class="mono">${mmss(t - info.since)}</b></div>` +
        timerRow +
        `<div class="history-label">Kayıt boyunca durum şeridi</div>` +
        `<div class="history" id="hist">${hist}<span class="cursor" id="histCursor"></span></div>` +
        `<button class="btn-reset" id="btnReset" ${canReset ? '' : 'disabled'}>Masayı Boşalt (Görevli)</button>`;
      $('btnReset').addEventListener('click', () => resetDesk(selected, video.currentTime));
    }
    const cur = $('histCursor');
    if (cur) cur.style.left = `${(t / duration()) * 100}%`;
  }

  function resetDesk(id, t) {
    const st = D.desk_states[id].state;
    let j = idxAt(t);
    while (j < st.length && (st[j] === 'MOLA' || st[j] === 'SURE_DOLDU')) j++;
    overrides[id] = { t, until: j < st.length ? D.times[j] : Infinity };
    resetEvents.push({ t, desk: id, to: 'RESET' });
    detailSig = '';
    eventSig = '';
    renderEvents(t);
    tick(true);
  }

  // ---------- ANA DÖNGÜ ----------
  function tick(force = false) {
    const t = video.currentTime || 0;
    const infos = {};
    for (const d of D.desks) infos[d.id] = deskInfo(d.id, t);

    for (const d of D.desks) renderPod(d, infos[d.id], t);
    drawOverlay(t, infos);
    renderStats(infos);
    renderDetail(t, infos);

    $('clockTime').textContent = clock(t);
    $('timeLabel').textContent = `${mmss(t)} / ${mmss(duration())}`;
    $('timelineFill').style.width = `${(t / duration()) * 100}%`;
    if (!seeking) $('seek').value = t;

    const idx = idxAt(t);
    if (idx !== lastIdx || force) {
      renderEvents(t);
      drawChart(t, !force);
      lastIdx = idx;
    }
    if (!video.paused && t > lastT && t - lastT < 3) {
      for (const e of D.events) {
        if (e.t > lastT && e.t <= t && (e.to === 'SURE_DOLDU' || e.to === 'MOLA')) toast(e);
      }
    }
    lastT = t;
    document.body.classList.toggle('paused', video.paused);
    $('videoHint').classList.toggle('hidden', !video.paused || t > 0.1);
    $('playIcon').innerHTML = video.paused ? SVG.play : SVG.pause;
  }

  function loop() { tick(); requestAnimationFrame(loop); }

  // ---------- NAVİGASYON & KONTROLLER ----------
  function setView(v) {
    document.body.dataset.view = v;
    $('viewTitle').textContent = VIEW_TITLES[v] || 'Genel Bakış';
    document.querySelectorAll('.nav-item[data-view]').forEach((b) =>
      b.classList.toggle('active', b.dataset.view === v)
    );
    $('shell').classList.remove('mobile-open');
    setTimeout(() => tick(true), 60);
  }

  document.querySelectorAll('.nav-item[data-view]').forEach((b) =>
    b.addEventListener('click', () => setView(b.dataset.view))
  );
  $('btnBackOverview').addEventListener('click', () => setView('overview'));

  $('btnSidebar').addEventListener('click', () => {
    $('shell').classList.toggle('collapsed');
    setTimeout(() => tick(true), 240);
  });
  $('btnMobileMenu').addEventListener('click', () => {
    $('shell').classList.toggle('mobile-open');
  });

  function seek(t) { video.currentTime = t; lastT = t; tick(true); }
  const togglePlay = () => (video.paused ? video.play() : video.pause());

  $('btnPlay').addEventListener('click', togglePlay);
  $('seek').addEventListener('input', (e) => { seeking = true; seek(+e.target.value); });
  $('seek').addEventListener('change', () => { seeking = false; });

  document.querySelectorAll('[data-speed]').forEach((b) => b.addEventListener('click', () => {
    video.playbackRate = +b.dataset.speed;
    document.querySelectorAll('[data-speed]').forEach((x) => x.classList.toggle('active', x === b));
  }));
  document.querySelectorAll('[data-filter]').forEach((b) => b.addEventListener('click', () => {
    filter = b.dataset.filter;
    document.querySelectorAll('[data-filter]').forEach((x) => x.classList.toggle('active', x === b));
    tick(true);
  }));
  ['toggleBoxes', 'toggleZones'].forEach((id) => $(id).addEventListener('change', () => tick(true)));

  $('videoWrap').addEventListener('click', (ev) => {
    const r = overlay.getBoundingClientRect();
    const x = ((ev.clientX - r.left) / r.width) * D.meta.width;
    const y = ((ev.clientY - r.top) / r.height) * D.meta.height;
    const hit = D.desks.find((d) => pointInPoly(x, y, d.polygon));
    if (hit && (!video.paused || video.currentTime > 0)) selectDesk(hit.id);
    else togglePlay();
  });

  document.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' && e.target.type !== 'range' && e.target.type !== 'checkbox') return;
    if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
    if (e.code === 'Escape' && selected != null) selectDesk(null);
    if (e.code === 'ArrowRight') seek(Math.min(duration(), video.currentTime + 10));
    if (e.code === 'ArrowLeft') seek(Math.max(0, video.currentTime - 10));
  });

  video.addEventListener('loadedmetadata', () => { buildMarkers(); tick(true); });
  window.addEventListener('resize', () => tick(true));

  // Kullanıcı assets/ klasörüne görsel koyduysa otomatik yükle
  fetch('/api/assets').then((r) => (r.ok ? r.json() : {})).then((a) => {
    if (a.bg) document.documentElement.style.setProperty('--bg-image', `url("${a.bg}")`);
    if (a.banner) document.documentElement.style.setProperty('--banner-image', `url("${a.banner}")`);
    if (a.logo) $('brandLogo').innerHTML = `<img src="${a.logo}" alt="Logo">`;
  }).catch(() => {});

  buildFloorplan();
  buildMarkers();
  renderEvents(0);
  loop();
})();
