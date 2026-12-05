/* Moment Finder mobile web page.
 *
 * Three views, chosen by the URL hash:
 *   #/             settings: video, focus, subjects, ranking preference, Advanced, Analyze, Testing
 *   #/job/<id>     analysis progress (polls the server every second)
 *   #/results/<id> the chosen frames, downloads and scores
 * The choices are kept in sessionStorage so going back, or reopening the page after the
 * phone locked, keeps the same video and settings.
 */
(function () {
  'use strict';

  const ALLOWED = ['.mp4', '.mov', '.m4v', '.webm', '.mkv', '.avi', '.mpg', '.mpeg', '.jpg', '.jpeg', '.heic', '.heif'];
  const PRESETS = [
    ['balanced', 'Balanced'],
    ['clear-subject', 'Clear subject'],
    ['subject-fully-shown', 'Subject fully shown'],
    ['best-looking-scene', 'Best-looking scene'],
  ];
  const SHOWN_SUBJECTS = 4;
  const app = document.getElementById('app');

  const icon = {
    camera: '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#0b5e55" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 8h3l1.6-2.4A1 1 0 0 1 9.4 5h5.2a1 1 0 0 1 .8.6L17 8h3a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/><circle cx="12" cy="13" r="3.5"/></svg>',
    upload: '<svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#0b5e55" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>',
    play: '<svg width="20" height="20" viewBox="0 0 24 24" fill="#ffffff" aria-hidden="true"><polygon points="8 5 19 12 8 19 8 5"/></svg>',
    check: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>',
    chevron: '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>',
    arrow: '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="13 6 19 12 13 18"/></svg>',
    back: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="15 18 9 12 15 6"/></svg>',
    download: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>',
  };

  // ------------------------------------------------------------ state

  const state = {
    video: null,           // {id, name, duration, thumb_url, video_url, subjects}
    mode: 'scene',         // 'scene' | 'subjects'
    subjects: null,        // list from the scan
    selected: [],          // chosen subject ids (several = one subject)
    showAll: false,
    preset: 'balanced',
    advanced: { sample_seconds: '0.333', top_k: '5', min_gap: '0.333', max_seconds: '' },
    advOpen: false,
    testOpen: false,
    uploading: null,       // {name, pct}
    scan: null,            // {status, done, total, error}
    playing: false,
    error: '',
    inputs: null,          // files in input/ for the Testing panel
    publicDemo: false,     // true on the Hugging Face Space: no Testing panel
    replaceVideoId: null,  // kept when Choose another video opens an empty upload page
    pendingCleanup: [],   // retired only after another video was successfully registered
  };
  const jobInfo = {};      // job id -> {video, focus, preset} for the progress header
  let cleanupBusy = false;

  function save() {
    try {
      sessionStorage.setItem('mf-state', JSON.stringify({
        video: state.video, mode: state.mode, selected: state.selected, preset: state.preset,
        advanced: state.advanced, jobInfo: jobInfo,
        replaceVideoId: state.replaceVideoId, pendingCleanup: state.pendingCleanup,
      }));
    } catch (e) { /* private mode or storage off: the page still works */ }
  }

  function restore() {
    try {
      const saved = JSON.parse(sessionStorage.getItem('mf-state') || 'null');
      if (!saved) return;
      state.video = saved.video || null;
      state.mode = saved.mode === 'subjects' ? 'subjects' : 'scene';
      state.selected = Array.isArray(saved.selected) ? saved.selected : [];
      state.preset = saved.preset || 'balanced';
      Object.assign(state.advanced, saved.advanced || {});
      Object.assign(jobInfo, saved.jobInfo || {});
      state.subjects = state.video ? state.video.subjects || null : null;
      state.replaceVideoId = saved.replaceVideoId || null;
      state.pendingCleanup = Array.isArray(saved.pendingCleanup) ? saved.pendingCleanup : [];
    } catch (e) { /* ignore a broken saved copy */ }
  }

  // ------------------------------------------------------------ helpers

  const esc = (text) => String(text == null ? '' : text).replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  function clock(seconds) {
    if (seconds == null) return '';
    const m = Math.floor(seconds / 60);
    const s = Math.round(seconds % 60);
    return String(m).padStart(2, '0') + ':' + String(s).padStart(2, '0');
  }

  async function api(path, body) {
    const options = body === undefined ? {} : {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    };
    let response;
    try {
      response = await fetch(path, options);
    } catch (e) {
      throw new Error("Can't reach the computer. Check that the phone is on the same network.");
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const error = new Error(data.error || 'Something went wrong (' + response.status + ').');
      error.status = response.status;
      throw error;
    }
    return data;
  }

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  function subjectName(id) {
    const found = (state.subjects || []).find((s) => s.id === id);
    return found ? found.label : 'ID ' + id;
  }

  function focusLabel() {
    return state.mode === 'scene' ? 'Entire scene' : state.selected.map(subjectName).join(' + ');
  }

  // ------------------------------------------------------------ settings view

  function settingsView() {
    app.innerHTML = `
      <main class="page">
        <header class="brand">${icon.camera}<h1>Moment Finder</h1></header>
        <section class="step" aria-labelledby="s1"><h2 class="step-title" id="s1"><span class="step-num">1</span>Your video</h2><div id="sec-video"></div></section>
        <section class="step" aria-labelledby="s2"><h2 class="step-title" id="s2"><span class="step-num">2</span>Choose your focus</h2><div id="sec-focus" class="step"></div></section>
        <section class="step" aria-labelledby="s3"><h2 class="step-title" id="s3"><span class="step-num">3</span>Ranking preference</h2><div id="sec-pref"></div></section>
        <details class="fold" id="adv" ${state.advOpen ? 'open' : ''}>
          <summary>Advanced ${icon.chevron}</summary>
          <div class="fold-body fields">
            <label class="field">Sample interval (s)<input type="number" inputmode="decimal" step="any" min="0.05" data-field="sample_seconds" value="${esc(state.advanced.sample_seconds)}"></label>
            <label class="field">Top K<input type="number" inputmode="numeric" min="1" step="1" data-field="top_k" value="${esc(state.advanced.top_k)}"></label>
            <label class="field">Minimum gap (s)<input type="number" inputmode="decimal" step="any" min="0" data-field="min_gap" value="${esc(state.advanced.min_gap)}"></label>
            <label class="field">Max seconds<input type="number" inputmode="decimal" step="any" min="0" placeholder="Full video" data-field="max_seconds" value="${esc(state.advanced.max_seconds)}"></label>
          </div>
        </details>
        <div id="sec-analyze" class="step"></div>
        ${state.publicDemo ? '' : `<details class="fold" id="testing" ${state.testOpen ? 'open' : ''}>
          <summary>Testing ${icon.chevron}</summary>
          <div class="fold-body stack" id="sec-testing"></div>
        </details>`}
      </main>`;
    app.querySelector('#adv').addEventListener('toggle', (e) => { state.advOpen = e.target.open; });
    const testing = app.querySelector('#testing');
    if (testing) testing.addEventListener('toggle', (e) => {
      state.testOpen = e.target.open;
      if (state.testOpen && state.inputs === null) loadInputs();
    });
    app.querySelectorAll('[data-field]').forEach((input) => input.addEventListener('input', () => {
      state.advanced[input.dataset.field] = input.value;
      save();
    }));
    renderVideo(); renderFocus(); renderPref(); renderAnalyze(); renderTesting();
    if (state.mode === 'subjects' && state.video && !state.subjects && !state.scan) startScan();
  }

  const fileInput = (label) => `<input type="file" class="sr-only" accept="video/*,.mov,.mp4,.m4v,.jpg,.jpeg,.heic" data-action="file" aria-label="${label}">`;

  function renderVideo() {
    const box = document.getElementById('sec-video');
    if (!box) return;
    if (state.uploading) {
      const pct = state.uploading.pct;
      box.innerHTML = `
        <div class="progress-card">
          <span>Uploading ${esc(state.uploading.name)}… <span class="muted" id="up-pct">${pct}%</span></span>
          <div class="bar"><span id="up-bar" style="width:${pct}%"></span></div>
        </div>`;
      return;
    }
    if (!state.video) {
      box.innerHTML = `
        <label class="upload-drop">
          ${icon.upload}
          <strong>Record or choose a video</strong>
          <span>A video, an iPhone Live Photo saved as video, or an Android motion photo</span>
          ${fileInput('Record or choose a video')}
        </label>`;
      return;
    }
    const v = state.video;
    const media = state.playing
      ? `<video src="${esc(v.video_url)}" controls playsinline autoplay></video>`
      : `<img src="${esc(v.thumb_url)}" alt="First frame of ${esc(v.name)}">
         <button type="button" class="play" data-action="play" aria-label="Play video">${icon.play}</button>`;
    box.innerHTML = `
      <div class="step">
        <div class="video-frame">${media}</div>
        <div class="video-meta">
          <span class="name">${esc(v.name)} ${v.duration != null ? `<span class="muted">· ${clock(v.duration)}</span>` : ''}</span>
          <label class="link-btn">Replace${fileInput('Replace video')}</label>
        </div>
      </div>`;
  }

  function renderFocus() {
    const box = document.getElementById('sec-focus');
    if (!box) return;
    const sub = state.mode === 'subjects';
    let body = '';
    if (sub && !state.video) {
      body = '<p class="note">Add a video first, then the people, animals and vehicles in it appear here.</p>';
    } else if (sub && state.scan && state.scan.error) {
      body = `<p class="error">${esc(state.scan.error)}</p>
              <button type="button" class="outline" data-action="rescan">Try again</button>`;
    } else if (sub && !state.subjects) {
      const s = state.scan || {};
      const pct = s.total ? Math.min(100, Math.round((s.done / s.total) * 100)) : 0;
      const text = s.status === 'queued' ? 'Waiting for the previous job…' : `Finding subjects…${pct ? ' ' + pct + '%' : ''}`;
      body = `<div class="progress-card"><span>${text}</span>
                <div class="bar ${pct ? '' : 'indeterminate'}"><span ${pct ? `style="width:${pct}%"` : ''}></span></div></div>`;
    } else if (sub && state.subjects.length === 0) {
      body = '<p class="note">No people, animals or vehicles were found. Use Entire scene instead.</p>';
    } else if (sub) {
      const all = state.subjects;
      const shown = state.showAll ? all : all.slice(0, SHOWN_SUBJECTS);
      const tiles = shown.map((s) => `
        <button type="button" class="subject" data-action="subject" data-id="${s.id}" aria-pressed="${state.selected.includes(s.id)}">
          <span class="subject-photo">
            ${s.image_url ? `<img src="${esc(s.image_url)}" alt="" loading="lazy">` : ''}
            <span class="check">${icon.check}</span>
          </span>
          <span>${esc(s.label)}</span>
          <small>${s.seconds}s on screen</small>
        </button>`).join('');
      const more = all.length > shown.length
        ? `<button type="button" class="more-btn" data-action="more">Show ${all.length - shown.length} more</button>` : '';
      const label = state.selected.length
        ? esc(state.selected.map(subjectName).join(' + ')) + ' selected' + (state.selected.length > 1 ? ' (counted as one subject)' : '')
        : 'Tap a subject to select it';
      body = `<div class="subjects">${tiles}</div>${more}<span class="selected-label">${label}</span>`;
    }
    box.innerHTML = `
      <div class="segmented" role="group" aria-label="Focus">
        <button type="button" data-action="mode" data-mode="scene" aria-pressed="${!sub}">Entire scene</button>
        <button type="button" data-action="mode" data-mode="subjects" aria-pressed="${sub}">Find subjects</button>
      </div>${body}`;
  }

  function renderPref() {
    const box = document.getElementById('sec-pref');
    if (!box) return;
    if (state.mode === 'scene') {
      box.innerHTML = '<p class="note">Entire scene ranks frames by how good the whole picture looks and how sharp it is.</p>';
      return;
    }
    box.innerHTML = `<div class="radios" role="radiogroup" aria-label="Ranking preference">${PRESETS.map(([value, label]) => `
      <button type="button" class="radio" role="radio" data-action="preset" data-value="${value}" aria-checked="${state.preset === value}">
        <span class="dot"></span>${label}</button>`).join('')}</div>`;
  }

  function analyzeBlocker() {
    if (state.uploading) return 'Wait for the upload to finish.';
    if (!state.video) return 'Add a video first.';
    if (state.mode === 'subjects') {
      if (!state.subjects) return 'Wait until the subjects are found.';
      if (!state.selected.length) return 'Tap a subject, or choose Entire scene.';
    }
    return '';
  }

  function renderAnalyze() {
    const box = document.getElementById('sec-analyze');
    if (!box) return;
    const blocker = analyzeBlocker();
    box.innerHTML = `
      ${state.error ? `<p class="error" role="alert">${esc(state.error)}</p>` : ''}
      <button type="button" class="primary" data-action="analyze" ${blocker ? 'disabled' : ''}>Analyze ${icon.arrow}</button>
      ${blocker ? `<p class="hint">${blocker}</p>` : ''}`;
  }

  function renderTesting() {
    const box = document.getElementById('sec-testing');
    if (!box) return;
    if (state.inputs === null) {
      box.innerHTML = '<p class="note">Loading input/…</p>';
      return;
    }
    const options = state.inputs.map((name) => `<option>${esc(name)}</option>`).join('');
    box.innerHTML = state.inputs.length ? `
      <label class="field">Video from input/<select id="input-pick">${options}</select></label>
      <button type="button" class="outline" data-action="use-input">Use this video</button>
      <button type="button" class="outline" data-action="refresh-inputs">Refresh input folder</button>` : `
      <p class="note">input/ has no videos yet.</p>
      <button type="button" class="outline" data-action="refresh-inputs">Refresh input folder</button>`;
  }

  function rerender() { renderVideo(); renderFocus(); renderPref(); renderAnalyze(); }

  // ------------------------------------------------------------ settings actions

  function setVideo(video) {
    const previousId = state.video ? state.video.id : state.replaceVideoId;
    if (previousId && previousId !== video.id && !state.pendingCleanup.includes(previousId)) {
      state.pendingCleanup.push(previousId);
    }
    state.replaceVideoId = null;
    state.video = video;
    state.subjects = video.subjects || null;
    state.selected = [];
    state.showAll = false;
    state.scan = null;
    state.playing = false;
    state.error = '';
    save();
    rerender();
    flushCleanup();
    if (state.mode === 'subjects' && !state.subjects) startScan();
  }

  async function flushCleanup() {
    if (cleanupBusy || !state.video || !state.pendingCleanup.length) return;
    cleanupBusy = true;
    try {
      while (state.pendingCleanup.length) {
        const videoId = state.pendingCleanup[0];
        if (state.video && videoId === state.video.id) {
          state.pendingCleanup.shift(); save(); continue;
        }
        try {
          let job = await api('/api/videos/' + videoId + '/cleanup', {});
          while (job.status === 'queued' || job.status === 'running') {
            await sleep(1000);
            job = await api('/api/jobs/' + job.id);
          }
          if (job.status !== 'done') throw new Error(job.error || 'Could not remove previous results.');
        } catch (error) {
          // A repeated request after successful cleanup is harmless.
          if (error.status !== 404) throw error;
        }
        state.pendingCleanup.shift();
        for (const id of Object.keys(jobInfo)) {
          if (jobInfo[id].video_id === videoId) delete jobInfo[id];
        }
        save();
      }
    } catch (error) {
      state.error = 'The new video is ready, but previous results could not be removed: ' + error.message;
      renderAnalyze();
      // Keep the pending ID saved, so a later replacement or page reload can retry.
    } finally {
      cleanupBusy = false;
    }
  }

  function upload(file) {
    let name = file.name || 'video';
    let ext = (name.match(/\.[^.]+$/) || [''])[0].toLowerCase();
    if (!ALLOWED.includes(ext) && (file.type || '').startsWith('video/')) {
      ext = file.type === 'video/quicktime' ? '.mov' : '.mp4';
      name += ext;
    }
    // .heic is sent too: a Samsung motion photo is a .heic with its video inside.
    // The server checks every photo and explains when it holds no video.
    if (!ALLOWED.includes(ext)) {
      state.error = 'Upload a video or a motion photo.';
      return renderAnalyze();
    }
    state.error = '';
    state.uploading = { name: name, pct: 0 };
    rerender();
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/upload?name=' + encodeURIComponent(name));
    xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    xhr.setRequestHeader('X-File-Type', file.type || 'unknown');  // logged by the server for diagnosis
    xhr.upload.onprogress = (e) => {
      if (!e.lengthComputable || !state.uploading) return;
      state.uploading.pct = Math.round((e.loaded / e.total) * 100);
      const bar = document.getElementById('up-bar');
      const pct = document.getElementById('up-pct');
      if (bar) bar.style.width = state.uploading.pct + '%';
      if (pct) pct.textContent = state.uploading.pct + '%';
    };
    xhr.onload = () => {
      state.uploading = null;
      let data = {};
      try { data = JSON.parse(xhr.responseText); } catch (e) { /* not JSON */ }
      if (xhr.status === 200) return setVideo(data);
      state.error = data.error || 'Upload failed (' + xhr.status + ').';
      rerender();
    };
    xhr.onerror = () => {
      state.uploading = null;
      state.error = "Upload failed. Check that the phone is on the same network as the computer.";
      rerender();
    };
    xhr.send(file);
  }

  async function startScan() {
    const video = state.video;
    state.scan = { status: 'queued', done: 0, total: 0 };
    renderFocus(); renderAnalyze();
    try {
      const reply = await api('/api/videos/' + video.id + '/scan', {});
      let job = reply.job;
      let subjects = reply.subjects;
      while (!subjects) {
        if (state.video !== video) return;             // a new video replaced this one
        if (job.status === 'error' || job.status === 'cancelled') throw new Error(job.error);
        if (job.status === 'done') { subjects = job.result.subjects; break; }
        state.scan = { status: job.status, done: job.done, total: job.total };
        if (location.hash.replace(/^#/, '') === '/' || location.hash === '') renderFocus();
        await sleep(800);
        job = await api('/api/jobs/' + job.id);
      }
      if (state.video !== video) return;
      state.subjects = subjects;
      state.video.subjects = subjects;
      const first = subjects.find((s) => s.recommended);
      if (first && !state.selected.length) state.selected = [first.id];
      state.scan = null;
      save();
    } catch (error) {
      if (state.video !== video) return;
      if (error.status === 404) return forgetVideo(error.message);
      state.scan = { error: 'Finding subjects failed: ' + error.message };
    }
    renderFocus(); renderAnalyze();
  }

  function forgetVideo(message) {
    state.video = null; state.subjects = null; state.selected = []; state.scan = null;
    state.error = message || '';
    save(); rerender();
  }

  async function analyze() {
    if (analyzeBlocker()) return;
    state.error = '';
    const button = app.querySelector('[data-action="analyze"]');
    if (button) button.disabled = true;
    try {
      const job = await api('/api/videos/' + state.video.id + '/analyze', {
        mode: state.mode, subjects: state.selected, preset: state.preset,
        sample_seconds: state.advanced.sample_seconds, top_k: state.advanced.top_k,
        min_gap: state.advanced.min_gap, max_seconds: state.advanced.max_seconds,
      });
      jobInfo[job.id] = {
        video_id: state.video.id,
        video: state.video.name, focus: focusLabel(),
        preset: state.mode === 'scene' ? null : PRESETS.find((p) => p[0] === state.preset)[1],
        subjects: state.mode === 'subjects',
      };
      save();
      location.hash = '#/job/' + job.id;
    } catch (error) {
      if (error.status === 404) return forgetVideo(error.message);
      state.error = error.message;
      renderAnalyze();
    }
  }

  async function loadInputs() {
    state.inputs = null; renderTesting();
    try {
      state.inputs = (await api('/api/inputs')).files;
    } catch (error) {
      state.inputs = [];
      state.error = error.message; renderAnalyze();
    }
    renderTesting();
  }

  async function useInput() {
    const pick = document.getElementById('input-pick');
    if (!pick) return;
    try {
      setVideo(await api('/api/inputs/use', { name: pick.value }));
      window.scrollTo({ top: 0, behavior: 'smooth' });
    } catch (error) {
      state.error = error.message; renderAnalyze();
    }
  }

  // ------------------------------------------------------------ progress view

  const STAGES = ['Starting', 'Waiting for the previous job', 'Loading the scoring model', 'Reading the video',
    'Scoring frames', 'Checking the subject in each frame', 'Saving the best frames', 'Done'];

  async function jobView(jobId) {
    const info = jobInfo[jobId] || {};
    let failures = 0;
    while (location.hash === '#/job/' + jobId) {
      let job;
      try {
        job = await api('/api/jobs/' + jobId);
        failures = 0;
      } catch (error) {
        if (error.status === 404) return renderJob(info, null, error.message);
        failures += 1;
        renderJob(info, null, null, failures > 2 ? "Can't reach the computer. Retrying…" : null);
        await sleep(1500);
        continue;
      }
      if (job.status === 'done') { location.replace('#/results/' + jobId); return; }
      if (job.status === 'error' || job.status === 'cancelled') return renderJob(info, job, 'Analysis stopped: ' + job.error);
      renderJob(info, job);
      await sleep(1000);
    }
  }

  function renderJob(info, job, error, warning) {
    const stage = job ? job.stage : 'Starting';
    const rank = STAGES.indexOf(stage);
    const steps = [
      { label: 'Video uploaded', from: -1 },
      { label: 'Reading the video', from: STAGES.indexOf('Loading the scoring model') },
      { label: 'Scoring frames', from: STAGES.indexOf('Scoring frames') },
    ];
    if (info.subjects !== false) steps.push({ label: 'Checking the subject in each frame', from: STAGES.indexOf('Checking the subject in each frame') });
    steps.push({ label: 'Picking the best frames', from: STAGES.indexOf('Saving the best frames') });
    const items = steps.map((step, i) => {
      const next = steps[i + 1];
      const done = step.from < 0 || (next ? rank >= next.from : rank >= STAGES.indexOf('Done'));
      const current = !done && rank >= step.from;
      let extra = '';
      if (current && job && job.total) {
        const pct = Math.min(100, Math.round((job.done / job.total) * 100));
        extra = `<div class="bar"><span style="width:${pct}%"></span></div>`;
      } else if (current && !error) {
        extra = '<div class="bar indeterminate"><span></span></div>';
      }
      let count = '';
      if (current && job && job.done) count = job.total ? `${job.done} / ${job.total}` : `${job.done} done`;
      return `<li class="${done ? 'done' : current ? 'current' : 'todo'}">
        <div class="row"><span class="icon">${done ? icon.check : ''}</span>${step.label}<span class="count">${count}</span></div>${extra}</li>`;
    }).join('');
    const subtitle = [info.video, info.focus, info.preset].filter(Boolean).map(esc).join(' · ');
    app.innerHTML = `
      <main class="page">
        <h1 class="page-title">${error ? 'Analysis stopped' : 'Analyzing…'}</h1>
        ${subtitle ? `<p class="note">${subtitle}</p>` : ''}
        ${job && job.status === 'queued' ? '<p class="note">Waiting for the job before this one to finish.</p>' : ''}
        <ol class="steps">${items}</ol>
        ${error ? `<p class="error" role="alert">${esc(error)}</p><a class="outline wide" href="#/">Back to settings</a>`
          : `<p class="note">${warning ? esc(warning) : 'Keep this page open.'}</p>`}
      </main>`;
  }

  // ------------------------------------------------------------ results view

  async function resultsView(jobId) {
    app.innerHTML = '<main class="page"><p class="note">Loading results…</p></main>';
    let job;
    try {
      job = await api('/api/jobs/' + jobId);
    } catch (error) {
      app.innerHTML = `<main class="page"><p class="error">${esc(error.message)}</p><a class="outline wide" href="#/">Back to settings</a></main>`;
      return;
    }
    if (job.status !== 'done') { location.replace('#/job/' + jobId); return; }
    const r = job.result;
    const cards = r.frames.map((f) => `
      <figure class="moment">
        <a class="moment-photo" href="${esc(f.image_url)}" target="_blank" rel="noopener">
          <img src="${esc(f.image_url)}" alt="Moment ${f.rank} at ${esc(f.time_label)}" loading="lazy">
          <span class="badge">${f.rank === 1 ? '#1 · Best moment' : '#' + f.rank}</span>
        </a>
        <figcaption>
          <span class="time">${esc(f.time_label)}</span>
          <a class="outline" href="${esc(f.image_url)}?download=${encodeURIComponent(f.download_name)}" download="${esc(f.download_name)}">${icon.download}Download image</a>
        </figcaption>
      </figure>`).join('');
    const fmt = (v) => (v == null ? '—' : v.toFixed(3));
    const rows = r.frames.map((f) => `<tr><td>${f.rank}</td><td>${esc(f.time_label)}</td><td class="strong">${fmt(f.score)}</td>
      <td>${fmt(f.aesthetic)}</td><td>${fmt(f.sharpness)}</td><td>${fmt(f.visibility)}</td><td>${fmt(f.composition)}</td></tr>`).join('');
    const subtitle = [r.video, r.focus, r.preset].filter(Boolean).map(esc).join(' · ');
    app.innerHTML = `
      <main class="page">
        <a class="back" href="#/">${icon.back}Back to settings</a>
        <div class="stack" style="gap:6px">
          <h1 class="page-title big">Your moments</h1>
          <p class="note">${subtitle}</p>
        </div>
        ${cards || '<p class="note">No frames were picked. Try a shorter sample interval or a smaller minimum gap in Advanced.</p>'}
        <p class="note small">On iPhone, tap a picture to open it, then press and hold it to save it to Photos.</p>
        <details class="fold">
          <summary>Advanced · Scores ${icon.chevron}</summary>
          <div class="fold-body table-box">
            <table class="scores">
              <thead><tr><th>#</th><th>Time</th><th>Final</th><th>Aesthetic</th><th>Sharpness</th><th>Visibility</th><th>Composition</th></tr></thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
        </details>
        <button type="button" class="outline wide" data-action="new-video">Choose another video</button>
      </main>`;
  }

  // ------------------------------------------------------------ events and routing

  app.addEventListener('click', (event) => {
    const target = event.target.closest('[data-action]');
    if (!target) return;
    const action = target.dataset.action;
    if (action === 'mode') {
      state.mode = target.dataset.mode;
      state.error = '';
      save();
      renderFocus(); renderPref(); renderAnalyze();
      if (state.mode === 'subjects' && state.video && !state.subjects && !state.scan) startScan();
    } else if (action === 'subject') {
      const id = Number(target.dataset.id);
      state.selected = state.selected.includes(id) ? state.selected.filter((x) => x !== id) : state.selected.concat(id);
      save(); renderFocus(); renderAnalyze();
    } else if (action === 'more') {
      state.showAll = true; renderFocus();
    } else if (action === 'rescan') {
      startScan();
    } else if (action === 'preset') {
      state.preset = target.dataset.value; save(); renderPref();
    } else if (action === 'play') {
      state.playing = true; renderVideo();
    } else if (action === 'analyze') {
      analyze();
    } else if (action === 'use-input') {
      useInput();
    } else if (action === 'refresh-inputs') {
      loadInputs();
    } else if (action === 'new-video') {
      state.replaceVideoId = state.video ? state.video.id : state.replaceVideoId;
      state.video = null; state.subjects = null; state.selected = []; state.scan = null; state.error = '';
      save();
      location.hash = '#/';
    }
  });

  app.addEventListener('change', (event) => {
    if (event.target.matches('[data-action="file"]') && event.target.files && event.target.files[0]) {
      upload(event.target.files[0]);
    }
  });

  function route() {
    const hash = location.hash.replace(/^#/, '') || '/';
    let match;
    window.scrollTo(0, 0);
    if ((match = hash.match(/^\/job\/([0-9a-f]+)$/))) return jobView(match[1]);
    if ((match = hash.match(/^\/results\/([0-9a-f]+)$/))) return resultsView(match[1]);
    settingsView();
  }

  async function start() {
    restore();
    try {
      state.publicDemo = Boolean((await api('/api/config')).public);
    } catch (error) { /* an older server without /api/config: keep the Testing panel */ }
    if (state.video) {
      try {
        const fresh = await api('/api/videos/' + state.video.id);
        state.video = fresh;
        state.subjects = fresh.subjects || null;
        state.selected = state.selected.filter((id) => (state.subjects || []).some((s) => s.id === id));
      } catch (error) {
        state.video = null; state.subjects = null; state.selected = [];
      }
      save();
    }
    window.addEventListener('hashchange', route);
    route();
    flushCleanup();
  }

  start();
})();
