(() => {
  const W = 1920, H = 1080;
  const PALETTE = [
    '#22c55e', '#3b82f6', '#f59e0b', '#ec4899',
    '#06b6d4', '#a855f7', '#84cc16', '#f97316',
    '#14b8a6', '#eab308', '#6366f1', '#f43f5e',
  ];

  const $ = (id) => document.getElementById(id);
  const video = $('video');
  const canvas = $('canvas');
  const ctx = canvas.getContext('2d');
  const box = $('canvasBox');

  let desks = [];
  let selectedId = null;
  let mode = 'edit'; // 'edit' | 'draw'
  let draft = [];    // çizim halindeki poligon noktaları [[x,y], ...]
  let mouse = null;  // [x, y] (1920x1080 koordinatı)
  let drag = null;   // {type:'vertex', deskId, idx} | {type:'poly', deskId, startX, startY, orig}

  const colorOf = (id) => PALETTE[(id - 1) % PALETTE.length];
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, Math.round(v)));
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const pad = (n) => String(n).padStart(2, '0');
  const mmss = (s) => `${pad(Math.floor(s / 60))}:${pad(Math.floor(s % 60))}`;

  function setStatus(kind, text) {
    const el = $('status');
    el.className = `ed-status ${kind}`;
    el.textContent = text;
  }

  function toImg(ev) {
    const r = canvas.getBoundingClientRect();
    return [
      clamp(((ev.clientX - r.left) / r.width) * W, 0, W),
      clamp(((ev.clientY - r.top) / r.height) * H, 0, H),
    ];
  }

  function pointInPoly(pt, poly) {
    const [x, y] = pt;
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j];
      if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }

  function pointSegDist(p, a, b) {
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const l2 = dx * dx + dy * dy;
    if (!l2) return dist(p, a);
    const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2));
    return dist(p, [a[0] + t * dx, a[1] + t * dy]);
  }

  function findVertex(pt, tol = 22) {
    // Önce seçili masanın köşelerine bak
    const ordered = [...desks].sort((a, b) => (b.id === selectedId) - (a.id === selectedId));
    for (const d of ordered) {
      for (let i = 0; i < d.polygon.length; i++) {
        if (dist(pt, d.polygon[i]) <= tol) return { desk: d, idx: i };
      }
    }
    return null;
  }

  function findEdge(pt, tol = 16) {
    const d = desks.find((x) => x.id === selectedId);
    if (!d) return null;
    for (let i = 0; i < d.polygon.length; i++) {
      const a = d.polygon[i], b = d.polygon[(i + 1) % d.polygon.length];
      if (pointSegDist(pt, a, b) <= tol) return { desk: d, insertAt: i + 1 };
    }
    return null;
  }

  function setMode(next) {
    mode = next;
    draft = [];
    box.classList.toggle('drawing', mode === 'draw');
    $('btnModeEdit').classList.toggle('active', mode === 'edit');
    $('btnModeDraw').classList.toggle('active', mode === 'draw');
    updateDrawButtons();
    render();
  }

  function updateDrawButtons() {
    $('btnFinishPoly').style.display = mode === 'draw' ? 'inline-flex' : 'none';
    $('btnCancelPoly').style.display = mode === 'draw' ? 'inline-flex' : 'none';
    $('btnFinishPoly').disabled = draft.length < 3;
  }

  function finishDraft() {
    if (draft.length < 3) return;
    const nextId = desks.length ? Math.max(...desks.map((d) => d.id)) + 1 : 1;
    const cx = draft.reduce((s, p) => s + p[0], 0) / draft.length;
    const cy = draft.reduce((s, p) => s + p[1], 0) / draft.length;
    let col = Math.min(4, Math.floor((cx / W) * 4));
    const row = Math.min(3, Math.floor((cy / H) * 3));
    while (desks.some((d) => d.map.row === row && d.map.col === col)) col++;
    desks.push({
      id: nextId,
      name: `Masa ${nextId}`,
      map: { row, col },
      polygon: draft.map((p) => [p[0], p[1]]),
    });
    selectedId = nextId;
    draft = [];
    updateDrawButtons();
    renderList();
    render();
    setStatus('info', `Masa ${nextId} eklendi. Başka masa çizmeye devam edebilir veya "Kaydet"e basabilirsiniz.`);
  }

  // ---------- ÇİZİM ----------
  function render() {
    const r = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.round(r.width * dpr), ch = Math.round(r.height * dpr);
    if (cw === 0 || ch === 0) return;
    if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
    ctx.clearRect(0, 0, cw, ch);
    const sx = cw / W, sy = ch / H;

    // İsteğe bağlı: o saniyedeki YOLO tespit noktaları (insan oturma noktası + eşya merkezi)
    if ($('toggleYoloDots').checked && window.DEMO_DATA) {
      const D = window.DEMO_DATA;
      const t = video.currentTime || 0;
      const idx = Math.max(0, Math.min(D.times.length - 1, Math.floor(t / D.meta.step + 1e-6)));
      const boxes = D.boxes[idx] || [];
      for (const [cls, , x1, y1, x2, y2] of boxes) {
        const isPerson = cls === 'person';
        const px = ((x1 + x2) / 2) * sx;
        const py = (y1 + (isPerson ? 0.75 : 0.72) * (y2 - y1)) * sy;
        ctx.strokeStyle = isPerson ? 'rgba(167,139,250,.55)' : 'rgba(34,211,238,.5)';
        ctx.lineWidth = 1.5 * dpr;
        ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
        ctx.beginPath();
        ctx.arc(px, py, 5 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = isPerson ? '#a78bfa' : '#22d3ee';
        ctx.fill();
        ctx.strokeStyle = '#0b1020';
        ctx.lineWidth = 1.5 * dpr;
        ctx.stroke();
      }
    }

    // Mevcut masalar
    for (const d of desks) {
      const col = colorOf(d.id);
      const isSel = d.id === selectedId;
      ctx.beginPath();
      d.polygon.forEach(([x, y], i) => (i ? ctx.lineTo(x * sx, y * sy) : ctx.moveTo(x * sx, y * sy)));
      ctx.closePath();
      ctx.fillStyle = col + (isSel ? '44' : '22');
      ctx.fill();
      ctx.lineWidth = (isSel ? 3 : 2) * dpr;
      ctx.strokeStyle = isSel ? '#ffffff' : col;
      ctx.stroke();

      // Köşe tutamaçları
      for (let i = 0; i < d.polygon.length; i++) {
        const [x, y] = d.polygon[i];
        ctx.beginPath();
        ctx.arc(x * sx, y * sy, (isSel ? 6.5 : 4) * dpr, 0, Math.PI * 2);
        ctx.fillStyle = isSel ? '#ffffff' : col;
        ctx.fill();
        ctx.lineWidth = 2 * dpr;
        ctx.strokeStyle = '#0b1020';
        ctx.stroke();
      }

      // Etiket (merkezde)
      const cx = (d.polygon.reduce((s, p) => s + p[0], 0) / d.polygon.length) * sx;
      const cy = (d.polygon.reduce((s, p) => s + p[1], 0) / d.polygon.length) * sy;
      ctx.font = `bold ${12 * dpr}px Segoe UI, sans-serif`;
      const tw = ctx.measureText(d.name).width + 12 * dpr;
      ctx.fillStyle = 'rgba(11,16,32,.82)';
      ctx.fillRect(cx - tw / 2, cy - 10 * dpr, tw, 20 * dpr);
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.5 * dpr;
      ctx.strokeRect(cx - tw / 2, cy - 10 * dpr, tw, 20 * dpr);
      ctx.fillStyle = '#fff';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(d.name, cx, cy);
      ctx.textAlign = 'start';
      ctx.textBaseline = 'alphabetic';
    }

    // Çizilmekte olan taslak poligon
    if (mode === 'draw' && draft.length) {
      ctx.beginPath();
      draft.forEach(([x, y], i) => (i ? ctx.lineTo(x * sx, y * sy) : ctx.moveTo(x * sx, y * sy)));
      if (mouse) ctx.lineTo(mouse[0] * sx, mouse[1] * sy);
      ctx.strokeStyle = '#facc15';
      ctx.lineWidth = 2.5 * dpr;
      ctx.setLineDash([6 * dpr, 4 * dpr]);
      ctx.stroke();
      ctx.setLineDash([]);

      draft.forEach(([x, y], i) => {
        const snap = i === 0 && draft.length >= 3 && mouse && dist(mouse, draft[0]) <= 26;
        ctx.beginPath();
        ctx.arc(x * sx, y * sy, (snap ? 9 : i === 0 ? 7 : 5) * dpr, 0, Math.PI * 2);
        ctx.fillStyle = i === 0 ? '#22c55e' : '#facc15';
        ctx.fill();
        ctx.lineWidth = 2 * dpr;
        ctx.strokeStyle = '#0b1020';
        ctx.stroke();
      });
    }
  }

  // ---------- LİSTE ----------
  function renderList() {
    $('deskCount').textContent = desks.length;
    const list = $('deskList');
    if (!desks.length) {
      list.innerHTML = '<div class="detail-empty">Henüz masa yok.<br>"➕ Yeni Masa Çiz" ile ekleyin.</div>';
      return;
    }
    list.innerHTML = desks.map((d) => `
      <div class="ed-item${d.id === selectedId ? ' selected' : ''}" data-id="${d.id}">
        <div class="ed-item-top">
          <span class="ed-swatch" style="background:${colorOf(d.id)}"></span>
          <input type="text" class="ed-name" value="${d.name.replace(/"/g, '&quot;')}">
          <button class="ed-del" title="Masayı sil">🗑️</button>
        </div>
        <div class="ed-item-row">
          <label>Satır <input type="number" class="ed-row" min="0" max="10" value="${d.map.row}"></label>
          <label>Sütun <input type="number" class="ed-col" min="0" max="10" value="${d.map.col}"></label>
          <span style="margin-left:auto">${d.polygon.length} köşe</span>
        </div>
      </div>
    `).join('');
  }

  $('deskList').addEventListener('click', (ev) => {
    const item = ev.target.closest('.ed-item');
    if (!item) return;
    const id = +item.dataset.id;
    if (ev.target.closest('.ed-del')) {
      desks = desks.filter((d) => d.id !== id);
      if (selectedId === id) selectedId = null;
      renderList();
      render();
      return;
    }
    if (selectedId !== id) {
      selectedId = id;
      renderList();
      render();
    }
  });

  $('deskList').addEventListener('input', (ev) => {
    const item = ev.target.closest('.ed-item');
    if (!item) return;
    const d = desks.find((x) => x.id === +item.dataset.id);
    if (!d) return;
    if (ev.target.classList.contains('ed-name')) { d.name = ev.target.value; render(); }
    if (ev.target.classList.contains('ed-row')) d.map.row = Math.max(0, +ev.target.value || 0);
    if (ev.target.classList.contains('ed-col')) d.map.col = Math.max(0, +ev.target.value || 0);
  });

  // ---------- FARE ETKİLEŞİMLERİ ----------
  canvas.addEventListener('mousedown', (ev) => {
    if (ev.button !== 0) return;
    const pt = toImg(ev);
    if (mode === 'draw') {
      if (draft.length >= 3 && dist(pt, draft[0]) <= 26) {
        finishDraft();
      } else {
        draft.push(pt);
        updateDrawButtons();
        render();
      }
      return;
    }

    // Düzenle modu: önce köşe, sonra poligon içi
    const hitV = findVertex(pt);
    if (hitV) {
      selectedId = hitV.desk.id;
      drag = { type: 'vertex', deskId: hitV.desk.id, idx: hitV.idx };
      renderList();
      render();
      return;
    }
    const ordered = [...desks].sort((a, b) => (b.id === selectedId) - (a.id === selectedId));
    const hitP = ordered.find((d) => pointInPoly(pt, d.polygon));
    if (hitP) {
      selectedId = hitP.id;
      drag = {
        type: 'poly', deskId: hitP.id,
        startX: pt[0], startY: pt[1],
        orig: hitP.polygon.map((p) => [p[0], p[1]]),
      };
      renderList();
      render();
    } else {
      selectedId = null;
      renderList();
      render();
    }
  });

  window.addEventListener('mousemove', (ev) => {
    const r = canvas.getBoundingClientRect();
    const inside = ev.clientX >= r.left && ev.clientX <= r.right && ev.clientY >= r.top && ev.clientY <= r.bottom;
    if (inside || drag) mouse = toImg(ev);
    else mouse = null;

    if (drag) {
      const d = desks.find((x) => x.id === drag.deskId);
      if (!d) return;
      if (drag.type === 'vertex') {
        d.polygon[drag.idx] = [mouse[0], mouse[1]];
      } else if (drag.type === 'poly') {
        const dx = mouse[0] - drag.startX, dy = mouse[1] - drag.startY;
        d.polygon = drag.orig.map(([x, y]) => [clamp(x + dx, 0, W), clamp(y + dy, 0, H)]);
      }
      render();
      return;
    }

    if (mode === 'edit' && mouse) {
      if (findVertex(mouse)) canvas.style.cursor = 'grab';
      else if (desks.some((d) => pointInPoly(mouse, d.polygon))) canvas.style.cursor = 'move';
      else canvas.style.cursor = 'default';
    }
    if (mode === 'draw') render();
  });

  window.addEventListener('mouseup', () => { drag = null; });

  // Kenara çift tıklayınca yeni köşe ekle
  canvas.addEventListener('dblclick', (ev) => {
    if (mode !== 'edit') return;
    const pt = toImg(ev);
    const hitE = findEdge(pt);
    if (!hitE) return;
    hitE.desk.polygon.splice(hitE.insertAt, 0, pt);
    renderList();
    render();
  });

  // Sağ tık: çizimde son noktayı geri al, düzenlemede köşeyi sil (>3 köşe ise)
  canvas.addEventListener('contextmenu', (ev) => {
    ev.preventDefault();
    if (mode === 'draw') {
      draft.pop();
      updateDrawButtons();
      render();
      return;
    }
    const hitV = findVertex(toImg(ev));
    if (hitV && hitV.desk.polygon.length > 3) {
      hitV.desk.polygon.splice(hitV.idx, 1);
      renderList();
      render();
    }
  });

  document.addEventListener('keydown', (ev) => {
    if (ev.target.tagName === 'INPUT') return;
    if (mode === 'draw') {
      if (ev.key === 'Enter' && draft.length >= 3) finishDraft();
      if (ev.key === 'Escape') setMode('edit');
      if ((ev.ctrlKey && ev.key.toLowerCase() === 'z') || ev.key === 'Backspace') {
        ev.preventDefault();
        draft.pop();
        updateDrawButtons();
        render();
      }
    } else if ((ev.key === 'Delete' || ev.key === 'Backspace') && selectedId != null) {
      desks = desks.filter((d) => d.id !== selectedId);
      selectedId = null;
      renderList();
      render();
    }
  });

  // ---------- BUTONLAR & VİDEO ----------
  $('btnModeEdit').addEventListener('click', () => setMode('edit'));
  $('btnModeDraw').addEventListener('click', () => setMode('draw'));
  $('btnFinishPoly').addEventListener('click', finishDraft);
  $('btnCancelPoly').addEventListener('click', () => setMode('edit'));
  $('toggleYoloDots').addEventListener('change', render);

  $('btnClearAll').addEventListener('click', () => {
    if (!desks.length) return;
    desks = [];
    selectedId = null;
    renderList();
    render();
    setMode('draw');
    setStatus('info', 'Tüm masalar temizlendi. Şimdi sıfırdan çizebilirsiniz.');
  });

  function seekFrame(t) {
    video.currentTime = t;
    $('frameSeek').value = t;
    $('frameTime').textContent = mmss(t);
    render();
  }
  $('frameSeek').addEventListener('input', (e) => seekFrame(+e.target.value));
  document.querySelectorAll('.ed-jump').forEach((b) => b.addEventListener('click', () => seekFrame(+b.dataset.t)));
  video.addEventListener('loadedmetadata', () => {
    $('frameSeek').max = Math.floor(video.duration || 760);
    seekFrame(680);
  });
  video.addEventListener('seeked', render);

  // ---------- KAYDET ----------
  $('btnSave').addEventListener('click', async () => {
    if (!desks.length) {
      setStatus('err', 'Kaydetmek için en az 1 masa çizmelisiniz.');
      return;
    }
    const btn = $('btnSave');
    btn.disabled = true;
    setStatus('info', 'Kaydediliyor ve YOLO tespiti yeni masa sınırlarıyla yeniden hesaplanıyor...');
    try {
      const res = await fetch('/api/desks', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ desks, limit: 60 }),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) throw new Error(data.error || 'Kayıt başarısız');
      setStatus('ok', `✓ ${data.count} masa kaydedildi ve panel verisi güncellendi! "← Panele Dön" ile sonucu görebilirsiniz.`);
    } catch (e) {
      setStatus('err', `Hata: ${e.message}. Uygulamayı baslat.bat üzerinden açtığınızdan emin olun.`);
    } finally {
      btn.disabled = false;
    }
  });

  // ---------- BAŞLANGIÇ ----------
  fetch('/api/assets').then((r) => (r.ok ? r.json() : {})).then((a) => {
    if (a.bg) document.documentElement.style.setProperty('--bg-image', `url("${a.bg}")`);
    if (a.logo) {
      const el = document.querySelector('.logo');
      if (el) el.innerHTML = `<img src="${a.logo}" alt="Logo">`;
    }
  }).catch(() => {});

  window.addEventListener('resize', render);
  fetch('/api/desks')
    .then((r) => r.json())
    .then((cfg) => {
      desks = cfg.desks || [];
      if (desks.length) selectedId = desks[0].id;
      renderList();
      render();
    })
    .catch(() => {
      if (window.DEMO_DATA) {
        desks = window.DEMO_DATA.desks.map((d) => ({
          id: d.id, name: d.name, map: { ...d.map }, polygon: d.polygon.map((p) => [...p]),
        }));
        renderList();
        render();
      }
    });
})();
