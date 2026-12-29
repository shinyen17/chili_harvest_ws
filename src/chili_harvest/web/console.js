(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const PHASES = ['scan', 'approach', 'grip', 'cut', 'release', 'return'];
  const PHASE_TEXT = {
    approach: 'Approaching the chili', grip: 'Gripping the chili', cut: 'Cutting the stem',
    release: 'Dropping it in the basket', return: 'Returning to the scan pose', scan: 'Moving to the scan pose',
  };
  const COLORS = { ripe: 'var(--ripe)', semiripe: 'var(--semi)', unripe: 'var(--unripe)' };
  let S = null;            // latest state
  let logTab = 'activity';
  let settingsBusy = false;

  // ---------------------------------------------------------------- api
  async function post(body) {
    try {
      const r = await fetch('/api/action', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
      });
      const j = await r.json();
      toast(j.message, !j.ok);
      poll();
      return j;
    } catch (e) {
      toast('The console server is not answering. Is chili_console still running?', true);
      return { ok: false };
    }
  }

  let toastTimer;
  function toast(msg, isError) {
    if (!msg) return;
    const t = $('#toast');
    t.textContent = msg;
    t.className = 'toast' + (isError ? ' error' : '');
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.hidden = true; }, isError ? 6000 : 3200);
  }

  async function poll() {
    try {
      const r = await fetch('/api/state', { cache: 'no-store' });
      S = await r.json();
      render(S);
    } catch (e) {
      $('#stateBig').textContent = 'Console offline';
      $('#stateSub').textContent = 'Start it again with: ros2 launch chili_harvest chili_console.launch.py';
    }
  }

  // ---------------------------------------------------------------- feed
  const img = $('#feedImg');
  function connectFeed() { img.src = '/stream.mjpg?t=' + Date.now(); }
  img.addEventListener('error', () => setTimeout(connectFeed, 2000));
  window.addEventListener('load', connectFeed);

  function renderFeed(s) {
    const feed = $('#feed');
    feed.dataset.state = s.feed;
    const badge = $('#feedBadge');
    badge.hidden = s.feed === 'none';
    const st = s.stats;
    badge.textContent = s.feed === 'detections'
      ? (st && st.latency_ms != null ? `Live, ${Math.round(st.latency_ms)} ms latency` : 'Live detection')
      : 'Camera only, detection is not running';
    $('#feedMeta').textContent = st
      ? `${st.fps.toFixed(0)} fps, ${st.infer_ms.toFixed(0)} ms inference`
      : s.components.camera.detail;
  }

  // ---------------------------------------------------------------- system
  function renderComponents(s) {
    for (const [k, c] of Object.entries(s.components)) {
      $$(`[data-comp="${k}"]`).forEach((el) => { el.dataset.status = c.status; });
      const step = $(`.steps li[data-comp="${k}"]`);
      step.querySelector('.step-detail').textContent = c.detail;
      const btn = step.querySelector('[data-start]');
      const rb = step.querySelector('[data-restart]');
      const busy = s.setup.busy && (s.setup.task === 'all' || s.setup.task === k);
      rb.hidden = !c.managed;
      rb.disabled = s.setup.busy;
      if (busy && c.status !== 'ok') {
        btn.textContent = 'Starting';
        btn.dataset.mode = 'none';
        btn.disabled = true;
      } else if (c.managed) {
        btn.textContent = 'Stop';
        btn.dataset.mode = 'stop';
        btn.disabled = busy;
        btn.title = '';
      } else if (c.status === 'ok') {
        btn.textContent = 'Running';
        btn.dataset.mode = 'none';
        btn.disabled = true;
        btn.title = 'Started in a terminal; stop it there with Ctrl+C';
      } else {
        btn.textContent = busy ? 'Starting' : (k === 'camera' ? 'Set up' : 'Start');
        btn.dataset.mode = 'start';
        btn.disabled = busy || s.setup.busy;
        btn.title = '';
      }
    }
    const msg = $('#setupMsg');
    if (s.setup.busy || s.setup.message) {
      msg.hidden = false;
      msg.textContent = s.setup.message;
      msg.className = 'setup-msg' + (s.setup.busy ? '' : s.setup.ok ? ' ok' : ' error');
    }
    const all = $('#startAll');
    all.disabled = s.setup.busy;
    all.textContent = s.setup.busy && s.setup.task === 'all' ? 'Working...' : 'Start everything';
    $('#restartAll').disabled = s.setup.busy || !Object.values(s.components).some((c) => c.managed);
    $('#hwSwitch').checked = s.mode.arm_hardware;
    $$('.feed-empty [data-action="camera_setup"]').forEach((b) => {
      b.disabled = s.setup.busy;
      b.textContent = s.setup.busy && s.setup.task !== 'all' ? 'Setting up...' : 'Set up camera';
    });
  }

  // ---------------------------------------------------------------- harvest
  function renderHarvest(s) {
    const c = s.controller;
    const dry = c ? c.dry_run : s.mode.dry_run;
    $$('.mode button').forEach((b) => {
      b.setAttribute('aria-checked', String((b.dataset.mode === 'dry') === dry));
    });
    const big = $('#stateBig'), sub = $('#stateSub'), hb = $('#harvestBtn'), bar = $('#stableBar');
    const rail = $('#rail'), note = $('#railNote');
    rail.className = 'rail' + (dry ? ' dry' : ' live');
    note.className = 'rail-note';
    bar.hidden = true;
    let active = null;

    if (!c) {
      big.textContent = 'Not running';
      sub.textContent = 'Start the system below, then start harvesting.';
      hb.disabled = true; $('#scanBtn').disabled = true;
      note.textContent = 'The arm is not running';
    } else {
      hb.disabled = false;
      hb.textContent = c.enabled ? 'Pause harvesting' : 'Start harvesting';
      hb.dataset.action = c.enabled ? 'pause' : 'enable';
      hb.classList.toggle('is-pause', c.enabled);
      $('#scanBtn').disabled = c.busy;
      if (c.state === 'STOPPED') {
        big.textContent = 'Stopped';
        sub.textContent = 'Start harvesting to return to the scan pose and continue.';
        rail.classList.add('stopped');
        note.textContent = 'Stopped from the console';
        note.classList.add('stopped');
      } else if (c.busy) {
        active = c.phase;
        big.textContent = PHASE_TEXT[c.phase] || c.state.toLowerCase();
        sub.textContent = `Step ${c.step} of ${c.steps}` + (dry ? ', dry run: planning only' : '');
        note.textContent = dry ? 'Dry run: the arm plans each step but does not move'
          : 'Live: the arm is moving';
      } else if (c.enabled) {
        active = 'scan';
        big.textContent = 'Looking for ripe chilies';
        if (c.stable > 0) {
          sub.textContent = `Ripe chili found, checking it holds still (${c.stable} of ${c.stable_needed})`;
          bar.hidden = false;
          bar.firstElementChild.style.width = `${Math.min(100, (100 * c.stable) / c.stable_needed)}%`;
        } else {
          sub.textContent = 'Waiting at the scan pose. Only confirmed ripe chilies are picked.';
        }
        note.textContent = dry ? 'Dry run: the arm plans each step but does not move' : 'Live: harvesting is on';
      } else {
        big.textContent = c.state === 'STARTING' ? 'Starting' : 'Ready';
        sub.textContent = 'Harvesting is paused. Press Start harvesting to begin.';
        note.textContent = 'Paused at the scan pose';
      }
    }
    const ai = PHASES.indexOf(active);
    $$('#rail li').forEach((li, i) => {
      li.classList.toggle('active', i === ai);
      li.classList.toggle('done', ai > 0 && i < ai && i > 0);
    });

    const cy = s.cycles;
    $('#nCycles').textContent = cy.total;
    $('#nOk').textContent = cy.ok;
    $('#rate').textContent = cy.total ? `${Math.round((100 * cy.ok) / cy.total)}%` : '–';
  }

  // ---------------------------------------------------------------- detections
  function renderDetections(s) {
    const st = s.stats || {};
    $$('#tally .tally-item').forEach((el) => {
      el.querySelector('b').textContent = st[el.dataset.k] ?? 0;
    });
    const unit = (v, u) => (v == null ? '–' : `${Math.round(v)}<small>${u}</small>`);
    $('#mLat').innerHTML = unit(st.latency_ms, 'ms');
    $('#mInf').innerHTML = unit(st.infer_ms, 'ms');
    $('#mFps').innerHTML = st.fps == null ? '–' : `${st.fps.toFixed(1)}<small>fps</small>`;
    $('#mMask').textContent = st.masks ?? '–';
    const tgt = st.target;
    const box = $('.target');
    box.classList.toggle('has-target', !!tgt);
    const mm = (v) => (v == null ? '–' : Math.round(v * 1000));
    $('#tx').textContent = mm(tgt && tgt[0]);
    $('#ty').textContent = mm(tgt && tgt[1]);
    $('#tz').textContent = mm(tgt && tgt[2]);
    const ripe = (s.detections || []).find((d) => d.status === 'confirmed' && d.ripe);
    $('#targetNote').textContent = tgt
      ? `Nearest ripe chili, depth from the ${ripe && ripe.depth_source === 'chili' ? 'chili body' : 'stem'}. Millimetres from the arm base.`
      : ripe && ripe.reason ? `Ripe chili found, but no cut point: ${ripe.reason}.`
        : 'Millimetres from the arm base. Appears when a ripe chili and its stem are found.';

    const order = { confirmed: 0, verifying: 1, rejected: 2 };
    const dets = [...(s.detections || [])].sort((a, b) => order[a.status] - order[b.status]).slice(0, 6);
    $('#detList').innerHTML = dets.map((d) => {
      const color = d.status === 'rejected' ? 'var(--off)' : COLORS[d.key] || 'var(--muted)';
      const dash = d.status === 'verifying' ? `border:1.5px dashed ${color};background:none` : `background:${color}`;
      let why = '';
      if (d.status === 'rejected') why = `Not a chili: ${d.reason}`;
      else if (d.status === 'verifying') why = `Checking (seen ${d.seen} times)`;
      else if (d.ripe) why = d.cut_base ? 'Cut point found' : (d.reason || 'Looking for its stem');
      else why = 'Not ripe, will not be picked';
      const name = d.status === 'rejected' ? `Looked like ${d.label}` : d.label;
      const mask = d.status === 'rejected' ? '' : d.mask ? 'Mask' : 'No mask';
      return `<li><span class="swatch" style="${dash}"></span><span>${esc(name)} <span class="why">${esc(why)}</span></span><span class="has-mask">${mask}</span><span class="conf">${Math.round(d.conf * 100)}%</span></li>`;
    }).join('');

    if (st.settings && !settingsBusy) fillSettings(st.settings);
  }

  function fillSettings(v) {
    const f = $('#settings');
    for (const [k, val] of Object.entries(v)) {
      const el = f.elements[k];
      if (!el || document.activeElement === el) continue;
      if (el.type === 'checkbox') el.checked = !!val;
      else el.value = val;
      showOut(k, el.value);
    }
  }
  function showOut(name, value) {
    const o = $(`output[data-for="${name}"]`);
    if (!o) return;
    o.textContent = o.hasAttribute('data-pct') ? `${Math.round(value * 100)}%` : value;
  }

  // ---------------------------------------------------------------- records
  function renderCycles(s) {
    const rows = s.cycles.rows;
    if (!rows.length) {
      $('#cycleRows').innerHTML = '<tr class="empty"><td colspan="4">No harvests yet. Each attempt appears here and in cycles.csv.</td></tr>';
      return;
    }
    $('#cycleRows').innerHTML = rows.map((r) => {
      const ok = r.result === 'success';
      const dry = String(r.dry_run).toLowerCase() === 'true';
      const mm = (v) => Math.round(parseFloat(v) * 1000);
      const t = (r.time || '').split(' ').pop();
      return `<tr title="${esc(r.failed_step || '')}"><td>${esc(t)}</td>
        <td><span class="res${ok ? '' : ' fail'}">${ok ? 'Picked' : 'Failed'}${dry ? ' <span class="tag">dry run</span>' : ''}</span></td>
        <td>${mm(r.x)}, ${mm(r.y)}, ${mm(r.z)}</td><td>${esc(r.cycle_s)} s</td></tr>`;
    }).join('');
  }

  async function renderLog(s) {
    const pre = $('#log');
    const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
    let lines;
    if (logTab === 'activity') {
      lines = [...s.events].reverse().map((e) => `${e.t}  ${e.text}`);
    } else {
      try {
        const r = await fetch(`/api/log?proc=${logTab}`, { cache: 'no-store' });
        lines = (await r.json()).lines;
      } catch (e) { lines = []; }
      if (!lines.length) lines = ['Nothing yet. This log fills when the console starts this program.'];
    }
    pre.textContent = lines.join('\n');
    if (atBottom) pre.scrollTop = pre.scrollHeight;
  }

  function esc(t) {
    return String(t ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  let logTick = 0;
  function render(s) {
    renderFeed(s);
    renderComponents(s);
    renderHarvest(s);
    renderDetections(s);
    renderCycles(s);
    if (logTab === 'activity' || logTick++ % 3 === 0) renderLog(s);
  }

  // ---------------------------------------------------------------- events
  document.addEventListener('click', (e) => {
    const a = e.target.closest('[data-action]');
    if (a && !a.disabled) { post({ action: a.dataset.action }); return; }
    const rs = e.target.closest('[data-restart]');
    if (rs && !rs.disabled) { post({ action: 'restart', proc: rs.dataset.restart }); return; }
    const st = e.target.closest('[data-start]');
    if (st && !st.disabled) {
      post({ action: st.dataset.mode === 'stop' ? 'stop' : 'start', proc: st.dataset.start });
    }
  });

  $('#stopArm').addEventListener('click', () => post({ action: 'stop_arm' }));

  const dlg = $('#liveDialog');
  $$('.mode button').forEach((b) => b.addEventListener('click', () => {
    if (b.getAttribute('aria-checked') === 'true') return;
    if (b.dataset.mode === 'live') dlg.showModal();
    else post({ action: 'set_mode', dry_run: true });
  }));
  $('#liveCancel').addEventListener('click', () => dlg.close());
  $('#liveConfirm').addEventListener('click', () => { dlg.close(); post({ action: 'set_mode', dry_run: false }); });

  $('#hwSwitch').addEventListener('change', (e) => post({ action: 'set_hardware', value: e.target.checked }));

  $('#toggleSettings').addEventListener('click', (e) => {
    const f = $('#settings');
    f.hidden = !f.hidden;
    e.currentTarget.setAttribute('aria-expanded', String(!f.hidden));
  });
  const form = $('#settings');
  form.addEventListener('input', (e) => { settingsBusy = true; showOut(e.target.name, e.target.value); });
  form.addEventListener('change', async (e) => {
    const el = e.target;
    if (!el.name) return;
    const value = el.type === 'checkbox' ? el.checked : parseFloat(el.value);
    await post({ action: 'set_param', name: el.name, value });
    settingsBusy = false;
  });

  $$('.tabs button').forEach((b) => b.addEventListener('click', () => {
    $$('.tabs button').forEach((x) => x.setAttribute('aria-selected', String(x === b)));
    logTab = b.dataset.log;
    if (S) renderLog(S);
  }));

  poll();
  setInterval(poll, 700);
})();
