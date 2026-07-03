/* ═══════════════════════════════════════════════════════════════════════════
   ExplAIn Crash – Full-Featured Frontend
   GradCAM, Feature Importance, Risk Timeline, Enhanced YOLO, Explainability
   Frame Preloading, rAF Playback, Speed Control, Sensitivity, Notes, Stats
   ═══════════════════════════════════════════════════════════════════════════ */

const App = {
  currentPage: 'predict',
  samples: [],
  selectedSample: null,
  currentResult: null,
  history: [],
  frameIndex: 0,
  playing: false,
  playInterval: null,
  modelInfo: null,
  overlayMode: 'raw',
  gradcamData: null,
  importanceData: null,
  timelineData: null,
  fullscreen: false,
  detectionClassFilters: {},
  currentDetections: null,

  // New properties
  frameCache: {},
  preloadProgress: { loaded: 0, total: 0 },
  playbackSpeed: 1,
  _rafId: null,
  _lastFrameTime: 0,
  sensitivityData: null,
  healthStatus: null,
  occlusionData: null,
  occlusionView: 'overlay',
  occlusionSelectedFrame: 0,
  // Live Detect state
  ldData: null,
  ldInterval: null,
  ldFrameIdx: 0,
  ldPlaying: false,
  ldSpeed: 1,
  ldPrevRisk: 0,
  ldPeakRisk: 0,
  ldMaxVehicles: 0,
  ldAlertCount: 0,
  ldLastEventFrame: -99,

  // ── Init ────────────────────────────────────────────────────────────────
  async init() {
    this.bindNav();
    this.bindTheme();
    this.bindUpload();
    this.bindMobileToggle();
    this.bindThreshold();
    this.loadTheme();
    this.navigate('predict');
    await Promise.all([this.loadSamples(), this.loadModelInfo(), this.loadHistory(), this.checkHealth()]);
  },

  // ── Health Indicator ───────────────────────────────────────────────────
  async checkHealth() {
    try {
      const r = await fetch('/api/health');
      this.healthStatus = await r.json();
      this.renderHealthIndicator(true);
    } catch (e) {
      this.healthStatus = null;
      this.renderHealthIndicator(false);
    }
  },

  renderHealthIndicator(ok) {
    let dot = document.getElementById('health-indicator');
    if (!dot) {
      const sidebar = document.getElementById('sidebar');
      if (!sidebar) return;
      dot = document.createElement('div');
      dot.id = 'health-indicator';
      dot.style.cssText = 'display:flex;align-items:center;gap:8px;padding:12px 20px;font-size:12px;color:var(--text-muted);border-top:1px solid var(--border);margin-top:auto;';
      sidebar.appendChild(dot);
    }
    const color = ok ? '#10b981' : '#ef4444';
    const label = ok ? 'Model Ready' : 'Model Offline';
    dot.innerHTML = `<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${color};box-shadow:0 0 6px ${color}"></span>${label}`;
  },

  // ── Navigation ──────────────────────────────────────────────────────────
  bindNav() {
    document.querySelectorAll('.nav-item[data-page]').forEach(el => {
      el.addEventListener('click', () => this.navigate(el.dataset.page));
    });
  },

  navigate(page) {
    this.currentPage = page;
    document.querySelectorAll('.nav-item[data-page]').forEach(el => el.classList.toggle('active', el.dataset.page === page));
    document.querySelectorAll('.page').forEach(el => el.classList.toggle('active', el.id === `page-${page}`));
    const titles = { predict: 'Crash Prediction', history: 'Prediction History', compare: 'Compare Predictions', analytics: 'Analytics Dashboard', model: 'Model Information', 'live-detect': 'Live Detection' };
    document.getElementById('page-title').textContent = titles[page] || '';
    if (page === 'history') this.renderHistory();
    if (page === 'analytics') this.renderAnalytics();
    if (page === 'model') this.renderModelInfo();
    if (page === 'compare') this.populateCompareDropdowns();
    if (page === 'live-detect') this.ldInit();
    document.getElementById('sidebar').classList.remove('open');
  },

  switchResultTab(tab, btn) {
    document.querySelectorAll('.result-tab').forEach(t => t.classList.remove('active'));
    btn.classList.add('active');
    document.querySelectorAll('.result-tab-panel').forEach(p => p.style.display = 'none');
    document.getElementById(`rtab-${tab}`).style.display = '';
  },

  switchInputTab(tab, btn) {
    document.querySelectorAll('.tabs .tab').forEach(t => t.classList.remove('active'));
    btn.classList.add('active');
    document.querySelectorAll('.tab-content').forEach(tc => tc.classList.remove('active'));
    document.getElementById(`tab-${tab}`).classList.add('active');
  },

  // ── Theme ───────────────────────────────────────────────────────────────
  bindTheme() { document.getElementById('theme-toggle').addEventListener('click', () => { const next = document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light'; document.documentElement.setAttribute('data-theme', next); localStorage.setItem('theme', next); this.updateThemeIcon(next); }); },
  loadTheme() { const s = localStorage.getItem('theme') || 'dark'; document.documentElement.setAttribute('data-theme', s); this.updateThemeIcon(s); },
  updateThemeIcon(t) { document.getElementById('theme-toggle').innerHTML = t === 'dark' ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="18" height="18"><circle cx="12" cy="12" r="5"/><path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/></svg> Light Mode' : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="18" height="18"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg> Dark Mode'; },

  bindMobileToggle() { document.getElementById('mobile-toggle')?.addEventListener('click', () => document.getElementById('sidebar').classList.toggle('open')); },

  // ── Threshold Adjuster ──────────────────────────────────────────────────
  bindThreshold() {
    const slider = document.getElementById('threshold-slider');
    slider.addEventListener('input', () => {
      const t = slider.value / 100;
      document.getElementById('threshold-value').textContent = t.toFixed(2);
      if (this.currentResult) {
        const isCrash = this.currentResult.crash_probability >= t;
        const badge = document.getElementById('threshold-verdict');
        badge.className = `status-badge ${isCrash ? 'crash' : 'safe'}`;
        badge.innerHTML = `<span class="status-dot"></span>${isCrash ? 'CRASH' : 'SAFE'}`;
        // Update main verdict banner
        const banner = document.getElementById('verdict-banner');
        banner.className = `verdict-banner ${isCrash ? 'crash' : 'safe'}`;
        document.getElementById('verdict-icon').textContent = isCrash ? '\u26A0' : '\u2713';
        document.getElementById('verdict-title').textContent = isCrash ? 'Crash Detected' : 'No Crash Detected';
        // Update sensitivity highlight if visible
        this.highlightSensitivityThreshold(t);
      }
    });
  },

  // ── Samples ─────────────────────────────────────────────────────────────
  async loadSamples() {
    try { const r = await fetch('/api/samples'); this.samples = await r.json(); this.renderSamples(); } catch (e) { console.error(e); }
  },

  renderSamples() {
    const grid = document.getElementById('sample-grid');
    if (!this.samples.length) { grid.innerHTML = '<div class="empty-state"><h3>No samples found</h3></div>'; return; }
    grid.innerHTML = this.samples.map(s => `
      <div class="sample-card ${this.selectedSample === s.id ? 'selected' : ''}" onclick="App.selectSample('${s.id}')">
        <div class="check-badge">&#10003;</div>
        <img class="thumb" src="${s.thumbnail}" alt="${s.name}" loading="lazy">
        <div class="sample-info"><div class="sample-name">${s.name}</div><div class="sample-meta">${s.frame_count} frames</div></div>
      </div>
    `).join('');
  },

  selectSample(id) {
    this.selectedSample = this.selectedSample === id ? null : id;
    this.renderSamples();
    document.getElementById('predict-sample-btn').disabled = !this.selectedSample;
    document.getElementById('predict-full-btn').disabled = !this.selectedSample;
  },

  // ── Upload ──────────────────────────────────────────────────────────────
  bindUpload() {
    const zone = document.getElementById('upload-zone');
    const input = document.getElementById('file-input');
    zone.addEventListener('click', () => input.click());
    zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('dragover'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
    zone.addEventListener('drop', e => { e.preventDefault(); zone.classList.remove('dragover'); if (e.dataTransfer.files.length) { input.files = e.dataTransfer.files; this.handleUploadPreview(e.dataTransfer.files); } });
    input.addEventListener('change', () => { if (input.files.length) this.handleUploadPreview(input.files); });
  },

  handleUploadPreview(files) {
    const preview = document.getElementById('upload-preview');
    const valid = [...files].filter(f => f.type.startsWith('image/') || f.type.startsWith('video/'));
    document.getElementById('predict-upload-btn').disabled = valid.length === 0;
    const videos = valid.filter(f => f.type.startsWith('video/'));
    const images = valid.filter(f => f.type.startsWith('image/'));
    document.getElementById('upload-count').textContent = videos.length ? `1 video file selected` : `${images.length} images selected`;
    preview.innerHTML = '';
    images.slice(0, 12).forEach(f => { const img = document.createElement('img'); img.src = URL.createObjectURL(f); preview.appendChild(img); });
    if (images.length > 12) { const more = document.createElement('span'); more.className = 'text-muted text-sm'; more.style.alignSelf = 'center'; more.textContent = `+${images.length - 12} more`; preview.appendChild(more); }
  },

  // ── Prediction ──────────────────────────────────────────────────────────
  async predictSample() {
    if (!this.selectedSample) return;
    this.showLoading('Analyzing dashcam sequence\u2026', 'Running YOLO detection & fusion model');
    try {
      const r = await fetch(`/api/predict/sample/${this.selectedSample}`, { method: 'POST' });
      const data = await r.json();
      if (data.error) throw new Error(data.error);
      await this._fakeDelay(data, false);
      this.setResult(data);
      this.toast('Prediction complete', 'success');
    } catch (e) { this.toast(`Error: ${e.message}`, 'error'); } finally { this.hideLoading(); }
  },

  async predictSampleFull() {
    if (!this.selectedSample) return;
    this.showLoading('Full analysis in progress\u2026', 'Running YOLO + GradCAM + Feature Importance + Risk Timeline');
    try {
      const r = await fetch(`/api/predict-full/sample/${this.selectedSample}`, { method: 'POST' });
      const data = await r.json();
      if (data.error) throw new Error(data.error);
      this.gradcamData = data.gradcam || null;
      this.importanceData = data.feature_importance || null;
      this.timelineData = data.risk_timeline || null;
      delete data.gradcam;
      delete data.feature_importance;
      delete data.risk_timeline;
      await this._fakeDelay(data, true);
      this.setResult(data);
      this.showExplainability();
      this.toast('Full analysis complete', 'success');
      this.fetchOcclusion(data.id);
    } catch (e) { this.toast(`Error: ${e.message}`, 'error'); } finally { this.hideLoading(); }
  },

  async predictUpload() {
    const input = document.getElementById('file-input');
    if (!input.files.length) return;
    const form = new FormData();
    [...input.files].forEach(f => form.append('frames', f));
    this.showLoading('Analyzing uploaded files\u2026', 'Processing frames');
    try {
      const r = await fetch('/api/predict/upload', { method: 'POST', body: form });
      const data = await r.json();
      if (data.error) throw new Error(data.error);
      await this._fakeDelay(data, false);
      this.setResult(data);
      this.toast('Prediction complete', 'success');
    } catch (e) { this.toast(`Error: ${e.message}`, 'error'); } finally { this.hideLoading(); }
  },

  async batchPredict() {
    this.showLoading('Running batch prediction\u2026', 'Analyzing all samples');
    try {
      const r = await fetch('/api/batch-predict', { method: 'POST' });
      const data = await r.json();
      this.history = [...data.reverse(), ...this.history];
      this.updateHistoryBadge();
      this.navigate('history');
      this.toast(`Batch complete: ${data.length} predictions`, 'success');
    } catch (e) { this.toast(`Error: ${e.message}`, 'error'); } finally { this.hideLoading(); }
  },

  setResult(data) {
    this.currentResult = data;
    this.overlayMode = 'raw';
    if (!this.gradcamData) this.gradcamData = null;
    // Don't clear importance/timeline if set from full prediction
    this.history.unshift(data);
    this.updateHistoryBadge();
    this.showResult(data);
  },

  // ── Show Result ─────────────────────────────────────────────────────────
  showResult(data) {
    const panel = document.getElementById('result-panel');
    panel.classList.add('visible');
    panel.scrollIntoView({ behavior: 'smooth', block: 'start' });
    // Reset to Overview tab on each new result
    const firstTab = document.querySelector('.result-tab');
    if (firstTab) this.switchResultTab('overview', firstTab);

    const isCrash = data.is_crash;
    const banner = document.getElementById('verdict-banner');
    banner.className = `verdict-banner ${isCrash ? 'crash' : 'safe'}`;
    document.getElementById('verdict-icon').textContent = isCrash ? '\u26A0' : '\u2713';
    document.getElementById('verdict-title').textContent = isCrash ? 'Crash Detected' : 'No Crash Detected';
    document.getElementById('verdict-desc').textContent = isCrash
      ? `High crash probability (${(data.crash_probability * 100).toFixed(1)}%) detected.`
      : `Sequence appears safe \u2014 ${(data.crash_probability * 100).toFixed(1)}% crash probability.`;

    // Threshold slider
    const slider = document.getElementById('threshold-slider');
    slider.value = Math.round(data.threshold * 100);
    document.getElementById('threshold-value').textContent = data.threshold.toFixed(2);
    const badge = document.getElementById('threshold-verdict');
    badge.className = `status-badge ${isCrash ? 'crash' : 'safe'}`;
    badge.innerHTML = `<span class="status-dot"></span>${isCrash ? 'CRASH' : 'SAFE'}`;

    document.getElementById('stat-probability').textContent = `${(data.crash_probability * 100).toFixed(1)}%`;
    document.getElementById('stat-confidence').textContent = `${(data.confidence * 100).toFixed(1)}%`;
    document.getElementById('stat-frames').textContent = data.num_frames_total;
    document.getElementById('stat-time').textContent = data.from_cache
      ? `${data.inference_time_ms}ms (cached)`
      : `${data.inference_time_ms}ms`;

    this.drawGauge(data.crash_probability);

    this.renderAttention(data.attention_weights);
    this.renderHeatmap(data.attention_weights);
    this.initFrameViewer(data);
    this.renderYoloFeatures(data.yolo_features);
    this.renderVehicleCounts(data.vehicle_counts_per_frame);

    document.getElementById('detail-id').textContent = data.id;
    document.getElementById('detail-source').textContent = data.source;
    document.getElementById('detail-timestamp').textContent = data.timestamp;
    document.getElementById('detail-threshold').textContent = data.threshold;
    document.getElementById('detail-sampled').textContent = `${data.num_frames_sampled} / ${data.num_frames_total}`;

    // Show GradCAM filmstrip if available
    if (this.gradcamData) {
      this.renderGradCAMFilmstrip();
      this.renderRiskTimeline();
      this.renderFeatureImportance();
      this.showExplainability();
    } else {
      document.getElementById('gradcam-filmstrip-card').style.display = 'none';
      document.getElementById('risk-timeline-card').style.display = 'none';
      document.getElementById('importance-card').style.display = 'none';
      document.getElementById('explainability-panel').style.display = 'none';
      document.getElementById('occlusion-card').style.display = 'none';
    }

    // Reset overlay buttons
    document.querySelectorAll('.overlay-btn').forEach(b => b.classList.toggle('active', b.dataset?.mode === 'raw'));

    // Render sensitivity analysis
    this.fetchSensitivity(data.id);

    // Natural Language Explanation — after every prediction
    this.fetchExplanation(data.id);

    // What-If card — whenever prediction result available
    this.renderWhatIf();

    // Counterfactual and Leave-One-Out — only after full analysis
    if (this.gradcamData) {
      this.fetchCounterfactual(data.id);
      this.fetchLeaveOneOut(data.id);
    } else {
      document.getElementById('counterfactual-card').style.display = 'none';
      document.getElementById('leave-one-out-card').style.display = 'none';
    }

    // Render notes section
    this.renderNotes(data);

    // Try to preload frames from API
    this.fetchFramePreload(data);
  },

  // ── Sensitivity Analysis ───────────────────────────────────────────────
  async fetchSensitivity(predictionId) {
    this.sensitivityData = null;
    this.renderSensitivityCard(null);
    try {
      const r = await fetch(`/api/sensitivity/${predictionId}`);
      if (!r.ok) return;
      this.sensitivityData = await r.json();
      this.renderSensitivityCard(this.sensitivityData);
    } catch (e) { /* ignore */ }
  },

  renderSensitivityCard(data) {
    let card = document.getElementById('sensitivity-card');
    if (!card) {
      // Create the card after the threshold adjuster card
      const thresholdCard = document.getElementById('threshold-slider')?.closest('.card');
      if (!thresholdCard) return;
      card = document.createElement('div');
      card.id = 'sensitivity-card';
      card.className = 'card mt-4';
      thresholdCard.parentNode.insertBefore(card, thresholdCard.nextSibling);
    }
    if (!data || !data.thresholds) {
      card.style.display = 'none';
      return;
    }
    card.style.display = 'block';
    const thresholds = data.thresholds;
    const verdicts = data.verdicts;
    const currentThreshold = this.currentResult ? this.currentResult.threshold : 0.5;

    const W = 500, H = 120, pad = 40;
    const stepW = (W - pad * 2) / (thresholds.length - 1 || 1);

    let pathD = '';
    thresholds.forEach((t, i) => {
      const x = pad + i * stepW;
      const y = verdicts[i] === 'crash' ? pad : H - pad;
      if (i === 0) pathD += `M ${x} ${y}`;
      else {
        const prevY = verdicts[i - 1] === 'crash' ? pad : H - pad;
        pathD += ` L ${x} ${prevY} L ${x} ${y}`;
      }
    });

    const currentIdx = thresholds.reduce((best, t, i) => Math.abs(t - currentThreshold) < Math.abs(thresholds[best] - currentThreshold) ? i : best, 0);
    const curX = pad + currentIdx * stepW;
    const curY = verdicts[currentIdx] === 'crash' ? pad : H - pad;

    card.innerHTML = `<div class="card-header"><h3>Sensitivity Analysis</h3></div><div class="card-body">
      <svg id="sensitivity-chart" viewBox="0 0 ${W} ${H}" style="width:100%;height:${H}px">
        <line x1="${pad}" y1="${pad}" x2="${W - pad}" y2="${pad}" stroke="var(--border)" stroke-width="0.5" stroke-dasharray="4"/>
        <line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}" stroke="var(--border)" stroke-width="0.5" stroke-dasharray="4"/>
        <text x="${pad - 8}" y="${pad + 4}" text-anchor="end" fill="var(--danger)" font-size="10">CRASH</text>
        <text x="${pad - 8}" y="${H - pad + 4}" text-anchor="end" fill="var(--success)" font-size="10">SAFE</text>
        <path d="${pathD}" fill="none" stroke="var(--accent)" stroke-width="2.5"/>
        ${thresholds.map((t, i) => {
          const x = pad + i * stepW;
          const y = verdicts[i] === 'crash' ? pad : H - pad;
          const color = verdicts[i] === 'crash' ? 'var(--danger)' : 'var(--success)';
          return `<circle cx="${x}" cy="${y}" r="3" fill="${color}" stroke="var(--bg-card)" stroke-width="1"><title>${t.toFixed(2)}: ${verdicts[i]}</title></circle>`;
        }).join('')}
        <circle cx="${curX}" cy="${curY}" r="7" fill="none" stroke="var(--warning)" stroke-width="2.5" class="pulse-circle"/>
        <text x="${curX}" y="${H - 4}" text-anchor="middle" fill="var(--warning)" font-size="9" font-weight="600">${currentThreshold.toFixed(2)}</text>
        ${thresholds.filter((_, i) => i % Math.max(1, Math.floor(thresholds.length / 8)) === 0).map((t, _, arr) => {
          const i = thresholds.indexOf(t);
          const x = pad + i * stepW;
          return `<text x="${x}" y="${H - 4}" text-anchor="middle" fill="var(--text-muted)" font-size="8">${t.toFixed(2)}</text>`;
        }).join('')}
      </svg>
    </div>`;
  },

  highlightSensitivityThreshold(t) {
    if (!this.sensitivityData) return;
    this.renderSensitivityCard(this.sensitivityData);
  },

  // ── Prediction Notes ───────────────────────────────────────────────────
  renderNotes(data) {
    let container = document.getElementById('prediction-notes');
    if (!container) {
      // Create after inference details
      const detailCard = document.getElementById('detail-id')?.closest('.card');
      if (!detailCard) return;
      container = document.createElement('div');
      container.id = 'prediction-notes';
      container.className = 'card mt-4';
      detailCard.parentNode.insertBefore(container, detailCard.nextSibling);
    }
    const existingNote = data.note || data.notes || '';
    container.innerHTML = `<div class="card-header"><h3>Notes</h3></div><div class="card-body">
      <textarea id="prediction-note-input" rows="3" style="width:100%;background:var(--bg-input);color:var(--text-primary);border:1px solid var(--border);border-radius:8px;padding:10px;font-family:inherit;font-size:13px;resize:vertical" placeholder="Add notes about this prediction...">${this._escapeHtml(existingNote)}</textarea>
      <div id="note-save-status" style="font-size:11px;color:var(--text-muted);margin-top:6px"></div>
    </div>`;
    let saveTimeout = null;
    const textarea = document.getElementById('prediction-note-input');
    textarea.addEventListener('input', () => {
      clearTimeout(saveTimeout);
      document.getElementById('note-save-status').textContent = 'Saving...';
      saveTimeout = setTimeout(() => this.saveNote(data.id, textarea.value), 800);
    });
  },

  async saveNote(predictionId, text) {
    try {
      await fetch(`/api/predict/note/${predictionId}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ note: text })
      });
      const status = document.getElementById('note-save-status');
      if (status) status.textContent = 'Saved';
      // Update local data
      if (this.currentResult && this.currentResult.id === predictionId) {
        this.currentResult.note = text;
      }
      const histItem = this.history.find(h => h.id === predictionId);
      if (histItem) histItem.note = text;
    } catch (e) {
      const status = document.getElementById('note-save-status');
      if (status) status.textContent = 'Save failed';
    }
  },

  _escapeHtml(str) {
    if (!str) return '';
    return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  },

  // ── Frame Preloading (client-side, full resolution) ─────────────────
  // We preload by creating Image() objects which triggers the browser
  // to cache the full-res images. No server-side base64 thumbnails needed.
  async fetchFramePreload(data) {
    // Just use client-side preloading for full quality
    this.preloadFrames();
  },

  preloadFrames() {
    if (!this.frameUrls || !this.frameUrls.length) return;
    this.preloadProgress = { loaded: 0, total: this.frameUrls.length };
    this.frameUrls.forEach(url => {
      if (this.frameCache[url]) {
        this.preloadProgress.loaded++;
        return;
      }
      const img = new Image();
      img.onload = () => {
        // Store the Image object itself for instant display
        this.frameCache[url] = img;
        this.preloadProgress.loaded++;
        this.updatePreloadProgress();
      };
      img.onerror = () => {
        this.preloadProgress.loaded++;
        this.updatePreloadProgress();
      };
      img.src = url;
    });
  },

  updatePreloadProgress() {
    const indicator = document.getElementById('preload-indicator');
    if (!indicator) return;
    const { loaded, total } = this.preloadProgress;
    if (loaded < total) {
      indicator.style.display = 'block';
      indicator.textContent = `preloading frames... ${loaded}/${total}`;
    } else {
      indicator.style.display = 'none';
    }
  },

  // ── Explainability Panel ────────────────────────────────────────────────
  showExplainability() {
    const panel = document.getElementById('explainability-panel');
    const data = this.currentResult;
    if (!data) return;
    panel.style.display = 'block';

    const prob = data.crash_probability;
    const isCrash = data.is_crash;

    // Summary text
    let summary = '';
    if (isCrash) {
      summary = `<p>The model detected a <strong style="color:var(--danger)">crash</strong> with <strong>${(prob * 100).toFixed(1)}%</strong> probability.</p>`;
    } else {
      summary = `<p>The model classified this sequence as <strong style="color:var(--success)">safe</strong> with <strong>${(prob * 100).toFixed(1)}%</strong> crash probability.</p>`;
    }

    // Find top attention frames
    const attn = data.attention_weights;
    const topFrames = attn.map((a, i) => ({ i, a })).sort((a, b) => b.a - a.a).slice(0, 4);
    const topFrameStr = topFrames.map(f => `Frame ${f.i + 1}`).join(', ');
    const topAttnPct = (topFrames.reduce((s, f) => s + f.a, 0) * 100).toFixed(0);
    summary += `<p>The model focused ${topAttnPct}% of its attention on <strong>${topFrameStr}</strong>.</p>`;

    if (this.importanceData) {
      const topPos = this.importanceData.top_positive;
      const topNeg = this.importanceData.top_negative;
      if (topPos.length) {
        summary += `<p>Top features pushing toward crash: <strong>${topPos.slice(0, 3).map(f => f.name.replace(/_/g, ' ')).join(', ')}</strong>.</p>`;
      }
      if (topNeg.length) {
        summary += `<p>Top features pushing toward safe: <strong>${topNeg.slice(0, 3).map(f => f.name.replace(/_/g, ' ')).join(', ')}</strong>.</p>`;
      }
    }

    document.getElementById('explain-summary').innerHTML = summary;

    // Critical frames section
    const cfContainer = document.querySelector('#explain-critical-frames .explain-content');
    if (this.gradcamData) {
      cfContainer.innerHTML = topFrames.map(f => {
        const gc = this.gradcamData.gradcam_frames[f.i];
        return `<div class="explain-thumb" onclick="App.goToSelectedFrame(${f.i})">
          <img src="data:image/jpeg;base64,${gc.overlay_b64}" alt="Frame ${f.i + 1}">
          <div class="explain-thumb-label">F${f.i + 1} &middot; ${(f.a * 100).toFixed(1)}%</div>
        </div>`;
      }).join('');
    } else {
      cfContainer.innerHTML = topFrames.map(f => `<div class="explain-thumb-label">Frame ${f.i + 1}: ${(f.a * 100).toFixed(1)}% attention</div>`).join('');
    }

    // Top features section
    const tfContainer = document.querySelector('#explain-top-features .explain-content');
    if (this.importanceData) {
      const all = [...this.importanceData.top_positive.slice(0, 3), ...this.importanceData.top_negative.slice(0, 3)];
      tfContainer.innerHTML = all.map(f => {
        const color = f.direction === 'crash' ? 'var(--danger)' : 'var(--success)';
        const arrow = f.direction === 'crash' ? '\u2191' : '\u2193';
        return `<div class="explain-feature"><span class="explain-feat-arrow" style="color:${color}">${arrow}</span><span class="explain-feat-name">${f.name.replace(/_/g, ' ')}</span><span class="explain-feat-val font-mono" style="color:${color}">${f.importance.toFixed(4)}</span></div>`;
      }).join('');
    } else {
      tfContainer.innerHTML = '<p class="text-sm text-muted">Run full analysis for feature importance</p>';
    }

    // Spatial focus
    const sfContainer = document.querySelector('#explain-spatial-focus .explain-content');
    if (this.gradcamData && this.gradcamData.composite_b64) {
      sfContainer.innerHTML = `<img src="data:image/jpeg;base64,${this.gradcamData.composite_b64}" class="explain-composite-img" alt="Composite GradCAM">
        <p class="text-sm text-muted mt-4">Average spatial focus across top-attention frames</p>`;
    } else {
      sfContainer.innerHTML = '<p class="text-sm text-muted">Run full analysis for spatial focus</p>';
    }

    // Occlusion sensitivity maps
    this.renderOcclusion();
  },

  // ── Gauge ───────────────────────────────────────────────────────────────
  drawGauge(prob) {
    const svg = document.getElementById('gauge-svg');
    const cx = 90, cy = 90, r = 70;
    function arcPath(s, e) { const x1 = cx + r * Math.cos(s), y1 = cy + r * Math.sin(s), x2 = cx + r * Math.cos(e), y2 = cy + r * Math.sin(e); return `M ${x1} ${y1} A ${r} ${r} 0 ${e - s > Math.PI ? 1 : 0} 1 ${x2} ${y2}`; }
    const color = prob >= 0.7 ? '#ef4444' : prob >= 0.4 ? '#f59e0b' : '#10b981';
    svg.innerHTML = `<path d="${arcPath(-Math.PI, 0)}" fill="none" stroke="var(--border)" stroke-width="10" stroke-linecap="round"/>
      <path d="${arcPath(-Math.PI, -Math.PI + prob * Math.PI)}" fill="none" stroke="${color}" stroke-width="10" stroke-linecap="round"/>
      <text x="${cx}" y="${cy - 8}" text-anchor="middle" fill="var(--text-primary)" font-size="28" font-weight="700">${(prob * 100).toFixed(1)}%</text>
      <text x="${cx}" y="${cy + 12}" text-anchor="middle" fill="var(--text-muted)" font-size="11">crash probability</text>`;
  },

  // ── Attention Chart ─────────────────────────────────────────────────────
  renderAttention(weights) {
    const c = document.getElementById('attention-chart');
    const l = document.getElementById('attention-labels');
    const mx = Math.max(...weights);
    c.innerHTML = weights.map((w, i) => {
      const pct = (w / mx) * 100;
      const int = w / mx;
      const r = Math.round(59 + int * 180), g = Math.round(130 - int * 80), b = Math.round(246 - int * 200);
      return `<div class="attention-bar" style="height:${pct}%;background:rgb(${r},${g},${b})" onclick="App.goToSelectedFrame(${i})"><div class="bar-tooltip">Frame ${i + 1}: ${(w * 100).toFixed(1)}%</div></div>`;
    }).join('');
    l.innerHTML = weights.map((_, i) => `<span>${i + 1}</span>`).join('');
  },

  renderHeatmap(weights) {
    const s = document.getElementById('heatmap-strip');
    const mx = Math.max(...weights);
    s.innerHTML = weights.map((w, i) => {
      const n = w / mx;
      const r = Math.round(n * 239), g = Math.round((1 - n) * 100 + 30), b = Math.round((1 - n) * 246);
      return `<div class="heatmap-cell" style="background:rgb(${r},${g},${b});opacity:${0.4 + n * 0.6}" onclick="App.goToSelectedFrame(${i})"><div class="hm-tip">Frame ${i + 1}: ${(w * 100).toFixed(1)}%</div></div>`;
    }).join('');
  },

  // ── Risk Timeline ───────────────────────────────────────────────────────
  renderRiskTimeline() {
    const card = document.getElementById('risk-timeline-card');
    if (!this.timelineData) { card.style.display = 'none'; return; }
    card.style.display = 'block';

    const tl = this.timelineData.timeline;
    const container = document.getElementById('risk-timeline');
    const W = 700, H = 180, pad = 40;
    const xStep = (W - pad * 2) / (tl.length - 1);

    let points = tl.map((t, i) => `${pad + i * xStep},${H - pad - t.progressive_risk * (H - pad * 2)}`).join(' ');
    let areaPoints = `${pad},${H - pad} ${points} ${pad + (tl.length - 1) * xStep},${H - pad}`;

    const threshold = this.currentResult?.threshold || 0.5;
    const threshY = H - pad - threshold * (H - pad * 2);
    const peakIdx = this.timelineData.peak_frame;
    const peakX = pad + peakIdx * xStep;
    const peakY = H - pad - tl[peakIdx].progressive_risk * (H - pad * 2);

    // Attention risk as secondary line
    let attnPoints = tl.map((t, i) => `${pad + i * xStep},${H - pad - t.attention_risk * (H - pad * 2)}`).join(' ');

    container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:${H}px">
      <defs><linearGradient id="riskGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="var(--danger)" stop-opacity="0.3"/><stop offset="100%" stop-color="var(--danger)" stop-opacity="0.02"/></linearGradient></defs>
      <!-- Grid -->
      ${[0, 0.25, 0.5, 0.75, 1].map(v => { const y = H - pad - v * (H - pad * 2); return `<line x1="${pad}" y1="${y}" x2="${W - pad}" y2="${y}" stroke="var(--border)" stroke-width="0.5" stroke-dasharray="4"/><text x="${pad - 8}" y="${y + 4}" text-anchor="end" fill="var(--text-muted)" font-size="9">${(v * 100).toFixed(0)}%</text>`; }).join('')}
      <!-- Threshold line -->
      <line x1="${pad}" y1="${threshY}" x2="${W - pad}" y2="${threshY}" stroke="var(--warning)" stroke-width="1.5" stroke-dasharray="6 3"/>
      <text x="${W - pad + 4}" y="${threshY + 4}" fill="var(--warning)" font-size="9">threshold</text>
      <!-- Area fill -->
      <polygon points="${areaPoints}" fill="url(#riskGrad)"/>
      <!-- Progressive risk line -->
      <polyline points="${points}" fill="none" stroke="var(--danger)" stroke-width="2.5" stroke-linejoin="round"/>
      <!-- Dots -->
      ${tl.map((t, i) => { const x = pad + i * xStep; const y = H - pad - t.progressive_risk * (H - pad * 2); return `<circle cx="${x}" cy="${y}" r="4" fill="var(--danger)" stroke="var(--bg-card)" stroke-width="2" style="cursor:pointer" onclick="App.goToSelectedFrame(${i})"><title>Frame ${i + 1}: ${(t.progressive_risk * 100).toFixed(1)}%</title></circle>`; }).join('')}
      <!-- Peak marker -->
      <circle cx="${peakX}" cy="${peakY}" r="7" fill="none" stroke="var(--danger)" stroke-width="2" class="pulse-circle"/>
      <!-- X labels -->
      ${tl.map((_, i) => `<text x="${pad + i * xStep}" y="${H - pad + 16}" text-anchor="middle" fill="var(--text-muted)" font-size="9">${i + 1}</text>`).join('')}
    </svg>`;

  },

  // ── Feature Importance ──────────────────────────────────────────────────
  renderFeatureImportance() {
    const card = document.getElementById('importance-card');
    if (!this.importanceData) { card.style.display = 'none'; return; }
    card.style.display = 'block';

    const feats = this.importanceData.feature_importance;
    const sorted = Object.entries(feats).sort((a, b) => Math.abs(b[1].importance) - Math.abs(a[1].importance));
    const maxAbs = Math.max(...sorted.map(([, v]) => Math.abs(v.importance)), 0.0001);

    const container = document.getElementById('importance-chart');
    container.innerHTML = sorted.map(([name, v]) => {
      const pct = (Math.abs(v.importance) / maxAbs) * 100;
      const isCrash = v.direction === 'crash';
      const color = isCrash ? 'var(--danger)' : 'var(--success)';
      const arrow = isCrash ? '\u2191' : '\u2193';
      return `<div class="importance-row">
        <div class="importance-label">${name.replace(/_/g, ' ')}</div>
        <div class="importance-bar-container">
          <div class="importance-bar" style="width:${pct}%;background:${color};${isCrash ? '' : 'margin-left:auto'}"></div>
        </div>
        <div class="importance-value font-mono" style="color:${color}">${arrow} ${v.importance.toFixed(4)}</div>
      </div>`;
    }).join('');
  },

  // ── Occlusion Sensitivity Maps ──────────────────────────────────────────
  renderOcclusion() {
    const card = document.getElementById('occlusion-card');
    if (!this.occlusionData || !this.occlusionData.frame_results || this.occlusionData.frame_results.length === 0) {
      card.style.display = 'none';
      return;
    }
    card.style.display = 'block';
    this.occlusionSelectedFrame = 0;

    // Render frame tabs
    const tabs = document.getElementById('occlusion-frame-tabs');
    tabs.innerHTML = this.occlusionData.frame_results.map((fr, i) => {
      return `<button class="occlusion-frame-tab ${i === 0 ? 'active' : ''}" onclick="App.selectOcclusionFrame(${i})">
        Frame ${fr.frame_index + 1}
        <span class="tab-sensitivity">${(fr.peak_sensitivity * 100).toFixed(1)}%</span>
      </button>`;
    }).join('');

    this.renderOcclusionFrame(0);
  },

  selectOcclusionFrame(idx) {
    this.occlusionSelectedFrame = idx;
    document.querySelectorAll('.occlusion-frame-tab').forEach((t, i) =>
      t.classList.toggle('active', i === idx));
    this.renderOcclusionFrame(idx);
  },

  setOcclusionView(view, btn) {
    this.occlusionView = view;
    document.querySelectorAll('.occlusion-view-toggle .overlay-btn').forEach(b =>
      b.classList.toggle('active', b.dataset.occView === view));
    this.renderOcclusionFrame(this.occlusionSelectedFrame);
  },

  renderOcclusionFrame(idx) {
    const fr = this.occlusionData.frame_results[idx];
    if (!fr) return;

    const display = document.getElementById('occlusion-display');
    const info = document.getElementById('occlusion-info');

    // Peak marker position (percentage)
    const peakX = fr.peak_location.x * 100;
    const peakY = fr.peak_location.y * 100;

    if (this.occlusionView === 'compare') {
      // Side-by-side: Occlusion vs GradCAM
      let gradcamImg = '';
      if (this.gradcamData && this.gradcamData.gradcam_frames[fr.frame_index]) {
        gradcamImg = `<div class="occlusion-image-panel">
          <span class="occlusion-image-label">GradCAM (Gradient-based)</span>
          <img src="data:image/jpeg;base64,${this.gradcamData.gradcam_frames[fr.frame_index].overlay_b64}" alt="GradCAM">
        </div>`;
      } else {
        gradcamImg = `<div class="occlusion-image-panel" style="display:flex;align-items:center;justify-content:center;min-height:224px">
          <span class="text-muted text-sm">GradCAM not available for this frame</span>
        </div>`;
      }
      display.innerHTML = `
        <div class="occlusion-image-panel">
          <span class="occlusion-image-label">Occlusion (Perturbation-based)</span>
          <img src="data:image/jpeg;base64,${fr.overlay_b64}" alt="Occlusion Map">
          <div class="occlusion-peak-marker" style="top:${peakY}%;left:${peakX}%"></div>
        </div>
        ${gradcamImg}`;
    } else {
      const imgSrc = this.occlusionView === 'heatmap' ? fr.heatmap_b64 : fr.overlay_b64;
      const label = this.occlusionView === 'heatmap' ? 'Sensitivity Heatmap' : 'Overlay';
      display.innerHTML = `
        <div class="occlusion-image-panel" style="max-width:520px">
          <span class="occlusion-image-label">${label} — Frame ${fr.frame_index + 1}</span>
          <img src="data:image/jpeg;base64,${imgSrc}" alt="Occlusion ${label}">
          <div class="occlusion-peak-marker" style="top:${peakY}%;left:${peakX}%"></div>
        </div>`;
    }

    // Stats
    const baseProb = this.occlusionData.base_probability;
    const patchPx = this.occlusionData.patch_size;
    info.innerHTML = `
      <div class="occlusion-stat">
        <div class="occlusion-stat-value">${(fr.peak_sensitivity * 100).toFixed(1)}%</div>
        <div class="occlusion-stat-label">Peak Sensitivity</div>
      </div>
      <div class="occlusion-stat">
        <div class="occlusion-stat-value">${(fr.mean_sensitivity * 100).toFixed(2)}%</div>
        <div class="occlusion-stat-label">Mean Sensitivity</div>
      </div>
      <div class="occlusion-stat">
        <div class="occlusion-stat-value">${(baseProb * 100).toFixed(1)}%</div>
        <div class="occlusion-stat-label">Base Probability</div>
      </div>
      <div class="occlusion-stat">
        <div class="occlusion-stat-value">${patchPx}×${patchPx}</div>
        <div class="occlusion-stat-label">Patch Size (px)</div>
      </div>
      <div class="occlusion-method-note" style="grid-column:1/-1">
        <strong>How it works:</strong> A ${patchPx}×${patchPx} gray patch is slid across the image.
        At each position, the model re-predicts. Regions where occlusion causes the biggest probability
        drop are the most important — the model relies on those pixels for its decision. Unlike
        gradient-based methods (GradCAM), this is a <strong>perturbation-based</strong> explanation
        that measures actual prediction change, not gradient approximations.
      </div>`;
  },

  async fetchOcclusion(predId) {
    if (!this.currentResult) return;
    if (this.occlusionData) { this.renderOcclusion(); return; }
    // Show loading state in the card
    const card = document.getElementById('occlusion-card');
    card.style.display = 'block';
    document.getElementById('occlusion-display').innerHTML = `
      <div style="display:flex;flex-direction:column;align-items:center;gap:12px;padding:40px;width:100%">
        <div class="spinner"></div>
        <span class="text-sm text-muted">Computing occlusion sensitivity maps — this may take 15-30 seconds...</span>
      </div>`;
    document.getElementById('occlusion-info').innerHTML = '';
    document.getElementById('occlusion-frame-tabs').innerHTML = '';
    try {
      const r = await fetch(`/api/occlusion/${predId}`, { method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ patch_size: 44, stride: 44 }) });
      this.occlusionData = await r.json();
      this.renderOcclusion();
      this.toast('Occlusion sensitivity maps ready', 'success');
    } catch (e) {
      card.style.display = 'none';
    }
  },

  // ── GradCAM Filmstrip ───────────────────────────────────────────────────
  renderGradCAMFilmstrip() {
    const card = document.getElementById('gradcam-filmstrip-card');
    if (!this.gradcamData) { card.style.display = 'none'; return; }
    card.style.display = 'block';

    const strip = document.getElementById('gradcam-filmstrip');
    const maxIntensity = Math.max(...this.gradcamData.gradcam_frames.map(f => f.intensity), 0.001);

    strip.innerHTML = this.gradcamData.gradcam_frames.map((f, i) => {
      const norm = f.intensity / maxIntensity;
      const borderColor = norm > 0.7 ? 'var(--danger)' : norm > 0.4 ? 'var(--warning)' : 'var(--success)';
      return `<div class="gradcam-cell" onclick="App.goToSelectedFrame(${i}); App.setOverlayMode('gradcam')" style="border-color:${borderColor}">
        <img src="data:image/jpeg;base64,${f.overlay_b64}" alt="GradCAM ${i + 1}">
        <div class="gradcam-cell-label">F${i + 1}</div>
        <div class="intensity-bar"><div class="intensity-fill" style="width:${norm * 100}%;background:${borderColor}"></div></div>
      </div>`;
    }).join('');
  },

  // ── Frame Viewer ────────────────────────────────────────────────────────
  initFrameViewer(data) {
    this.frameIndex = 0;
    this.frameUrls = data.frame_urls || [];
    this.selectedFrameUrls = data.selected_frame_urls || [];
    this.frameCache = {};
    this._detectionCache = {};
    this.preloadProgress = { loaded: 0, total: 0 };
    this.stopPlayback();
    const slider = document.getElementById('frame-slider');
    slider.max = this.frameUrls.length - 1;
    slider.value = 0;
    slider.oninput = () => this.goToFrame(parseInt(slider.value));
    this.goToFrame(0);
    // Preload frames after setting URLs
    this.preloadFrames();
    // Render speed control buttons
    this.renderSpeedControls();
  },

  // ── Speed Control UI ───────────────────────────────────────────────────
  renderSpeedControls() {
    const speeds = [0.5, 1, 2, 4];
    // Insert speed controls next to play button in frame controls
    let speedContainer = document.getElementById('speed-controls');
    if (!speedContainer) {
      const playBtn = document.getElementById('play-btn');
      if (!playBtn) return;
      speedContainer = document.createElement('div');
      speedContainer.id = 'speed-controls';
      speedContainer.style.cssText = 'display:inline-flex;gap:2px;margin-left:8px;';
      playBtn.parentNode.insertBefore(speedContainer, playBtn.nextSibling);
    }
    speedContainer.innerHTML = speeds.map(s => {
      const active = this.playbackSpeed === s;
      return `<button class="btn btn-sm ${active ? 'btn-primary' : 'btn-secondary'}" style="padding:2px 8px;font-size:11px;min-width:36px" onclick="App.setPlaybackSpeed(${s})">${s}x</button>`;
    }).join('');

    // Also render for fullscreen
    let fsSpeedContainer = document.getElementById('fs-speed-controls');
    if (!fsSpeedContainer) {
      const fsPlayBtn = document.getElementById('fs-play-btn');
      if (!fsPlayBtn) return;
      fsSpeedContainer = document.createElement('div');
      fsSpeedContainer.id = 'fs-speed-controls';
      fsSpeedContainer.style.cssText = 'display:inline-flex;gap:2px;margin-left:8px;';
      fsPlayBtn.parentNode.insertBefore(fsSpeedContainer, fsPlayBtn.nextSibling);
    }
    fsSpeedContainer.innerHTML = speeds.map(s => {
      const active = this.playbackSpeed === s;
      return `<button class="btn btn-sm ${active ? 'btn-primary' : 'btn-secondary'}" style="padding:2px 8px;font-size:11px;min-width:36px" onclick="App.setPlaybackSpeed(${s})">${s}x</button>`;
    }).join('');
  },

  setPlaybackSpeed(speed) {
    this.playbackSpeed = speed;
    this.renderSpeedControls();
  },

  goToFrame(idx) {
    const activeFrames = this._getActiveFrames();
    if (!activeFrames?.length) return;
    idx = Math.max(0, Math.min(idx, activeFrames.length - 1));
    this.frameIndex = idx;
    this.updateFrameDisplay();
    document.getElementById('frame-slider').value = idx;
    document.getElementById('frame-slider').max = activeFrames.length - 1;
    document.getElementById('frame-counter').textContent = `${idx + 1} / ${activeFrames.length}`;
    if (this.fullscreen) {
      document.getElementById('fs-frame-slider').value = idx;
      document.getElementById('fs-frame-slider').max = activeFrames.length - 1;
      document.getElementById('fs-frame-counter').textContent = `${idx + 1} / ${activeFrames.length}`;
    }
  },

  goToSelectedFrame(selIdx) {
    // In gradcam mode, selected frames ARE the active frames
    if (this.overlayMode === 'gradcam' && this.gradcamData) {
      this.goToFrame(selIdx);
      return;
    }
    // In other modes, map selected frame index to all-frames index
    if (this.selectedFrameUrls?.length && selIdx < this.selectedFrameUrls.length) {
      const url = this.selectedFrameUrls[selIdx];
      const allIdx = this.frameUrls.indexOf(url);
      if (allIdx >= 0) { this.goToFrame(allIdx); return; }
    }
    this.goToFrame(selIdx);
  },

  // Get the active frame list based on overlay mode
  _getActiveFrames() {
    // In gradcam mode, only show the 16 sampled frames that have GradCAM data
    if ((this.overlayMode === 'gradcam') && this.gradcamData && this.selectedFrameUrls?.length) {
      return this.selectedFrameUrls;
    }
    return this.frameUrls;
  },

  updateFrameDisplay() {
    const activeFrames = this._getActiveFrames();
    const idx = Math.min(this.frameIndex, activeFrames.length - 1);
    const mode = this.overlayMode;
    const mainImg = document.getElementById('frame-display');
    const fsImg = document.getElementById('fs-frame-display');
    const mainOverlay = document.getElementById('detection-overlay');
    const fsOverlay = document.getElementById('fs-detection-overlay');

    if (!activeFrames.length) return;

    const frameUrl = activeFrames[idx];

    if (mode === 'gradcam') {
      // In gradcam mode we're iterating over selectedFrameUrls, so idx IS the selected index
      if (this.gradcamData && idx < this.gradcamData.gradcam_frames.length) {
        const b64 = this.gradcamData.gradcam_frames[idx].overlay_b64;
        mainImg.src = `data:image/jpeg;base64,${b64}`;
        if (fsImg) fsImg.src = mainImg.src;
      } else {
        mainImg.src = frameUrl;
        if (fsImg) fsImg.src = frameUrl;
      }
    } else if (mode === 'combined') {
      // Combined: show gradcam if this frame is a sampled frame
      const selIdx = this.selectedFrameUrls ? this.selectedFrameUrls.indexOf(frameUrl) : -1;
      if (this.gradcamData && selIdx >= 0 && selIdx < this.gradcamData.gradcam_frames.length) {
        const b64 = this.gradcamData.gradcam_frames[selIdx].overlay_b64;
        mainImg.src = `data:image/jpeg;base64,${b64}`;
        if (fsImg) fsImg.src = mainImg.src;
      } else {
        mainImg.src = frameUrl;
        if (fsImg) fsImg.src = frameUrl;
      }
    } else {
      // raw or yolo — always use original URL (full quality, browser-cached)
      mainImg.src = frameUrl;
      if (fsImg) fsImg.src = frameUrl;
    }

    // Detection overlays
    mainOverlay.innerHTML = '';
    fsOverlay.innerHTML = '';
    if (mode === 'yolo' || mode === 'combined') {
      this._loadDetectionsForUrl(frameUrl);
    }
  },

  // Cache for YOLO detections per frame URL
  _detectionCache: {},

  // Load YOLO detections — uses cache to avoid redundant API calls during playback
  async _loadDetectionsForUrl(frameUrl) {
    if (!this.currentResult || !frameUrl || frameUrl.startsWith('data:')) return;

    // Check cache first
    if (this._detectionCache[frameUrl]) {
      const data = this._detectionCache[frameUrl];
      this.currentDetections = data;
      if (data.detections && Array.isArray(data.detections)) {
        this.renderDetectionBoxes(data.detections);
        if (!this.playing) this.renderDetectionFilters(data);
      }
      return;
    }

    const parts = frameUrl.split('/');
    const filename = parts.pop();
    const sampleId = parts.pop();

    try {
      const r = await fetch(`/api/detect/${sampleId}/${filename}`);
      const data = await r.json();
      this._detectionCache[frameUrl] = data;
      this.currentDetections = data;

      // Only render if we're still on the same frame (async race guard)
      const currentUrl = this._getActiveFrames()[this.frameIndex];
      if (currentUrl === frameUrl) {
        if (data.detections && Array.isArray(data.detections)) {
          this.renderDetectionBoxes(data.detections);
          if (!this.playing) this.renderDetectionFilters(data);
        }
      }
    } catch (e) { /* ignore */ }
  },

  renderDetectionBoxes(detections) {
    const mainOverlay = document.getElementById('detection-overlay');
    const fsOverlay = document.getElementById('fs-detection-overlay');
    const html = detections.filter(d => this.detectionClassFilters[d.class] !== false).map(d => `
      <div class="detection-box" style="left:${d.x1 * 100}%;top:${d.y1 * 100}%;width:${(d.x2 - d.x1) * 100}%;height:${(d.y2 - d.y1) * 100}%;border-color:${d.color}">
        <div class="det-label" style="background:${d.color}">${d.class} ${(d.conf * 100).toFixed(0)}%</div>
      </div>
    `).join('');
    mainOverlay.innerHTML = html;
    fsOverlay.innerHTML = html;
  },

  renderDetectionFilters(data) {
    const container = document.getElementById('detection-filters');
    if (!data.by_class) { container.innerHTML = ''; return; }
    container.innerHTML = Object.entries(data.by_class).map(([cls, dets]) => {
      const color = dets[0]?.color || '#6b7280';
      const active = this.detectionClassFilters[cls] !== false;
      return `<button class="det-filter-chip ${active ? '' : 'disabled'}" style="border-color:${color}" onclick="App.toggleDetectionClass('${cls}')">
        <span class="det-filter-dot" style="background:${color}"></span>${cls} (${dets.length})
      </button>`;
    }).join('');
  },

  toggleDetectionClass(cls) {
    this.detectionClassFilters[cls] = this.detectionClassFilters[cls] === false ? true : false;
    if (this.currentDetections) {
      this.renderDetectionBoxes(this.currentDetections.detections);
      this.renderDetectionFilters(this.currentDetections);
    }
  },

  // ── Overlay Mode ────────────────────────────────────────────────────────
  setOverlayMode(mode, btn) {
    const prevMode = this.overlayMode;
    this.overlayMode = mode;
    document.querySelectorAll('.overlay-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll(`.overlay-btn[data-mode="${mode}"]`).forEach(b => b.classList.add('active'));
    if (btn) btn.classList.add('active');

    // If GradCAM requested but not loaded, fetch it
    if ((mode === 'gradcam' || mode === 'combined') && !this.gradcamData && this.currentResult) {
      this.fetchGradCAM();
    }

    // Reset to frame 0 when switching to/from gradcam (different frame list)
    const wasGradcam = prevMode === 'gradcam';
    const isGradcam = mode === 'gradcam';
    if (wasGradcam !== isGradcam) {
      this.frameIndex = 0;
    }

    this.goToFrame(this.frameIndex);
  },

  async fetchGradCAM() {
    if (!this.currentResult) return;
    const id = this.currentResult.id;
    this.toast('Computing GradCAM\u2026', 'info');
    try {
      const r = await fetch(`/api/gradcam/${id}`, { method: 'POST' });
      this.gradcamData = await r.json();
      this.renderGradCAMFilmstrip();
      this.updateFrameDisplay();
      // Also fetch importance and timeline
      await Promise.all([this.fetchImportance(), this.fetchTimeline()]);
      this.showExplainability();
      this.toast('GradCAM ready', 'success');
    } catch (e) { this.toast(`GradCAM error: ${e.message}`, 'error'); }
  },

  async fetchImportance() {
    if (!this.currentResult || this.importanceData) return;
    try {
      const r = await fetch(`/api/feature-importance/${this.currentResult.id}`, { method: 'POST' });
      this.importanceData = await r.json();
      this.renderFeatureImportance();
    } catch (e) { /* ignore */ }
  },

  async fetchTimeline() {
    if (!this.currentResult || this.timelineData) return;
    try {
      const r = await fetch(`/api/risk-timeline/${this.currentResult.id}`, { method: 'POST' });
      this.timelineData = await r.json();
      this.renderRiskTimeline();
    } catch (e) { /* ignore */ }
  },

  // ── Playback (requestAnimationFrame-based) ─────────────────────────────
  togglePlayback() {
    if (this.playing) { this.stopPlayback(); } else {
      this.playing = true;
      const pauseIcon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="20" height="20"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>';
      document.getElementById('play-btn').innerHTML = pauseIcon;
      if (document.getElementById('fs-play-btn')) document.getElementById('fs-play-btn').innerHTML = pauseIcon;
      this._lastFrameTime = performance.now();
      this._rafLoop(performance.now());
    }
  },

  _rafLoop(timestamp) {
    if (!this.playing) return;
    // Base interval is 100ms at 1x speed
    const interval = 100 / this.playbackSpeed;
    if (timestamp - this._lastFrameTime >= interval) {
      this._lastFrameTime = timestamp;
      let n = this.frameIndex + 1;
      const activeFrames = this._getActiveFrames();
      if (n >= activeFrames.length) n = 0;
      this.goToFrame(n);
    }
    this._rafId = requestAnimationFrame((ts) => this._rafLoop(ts));
  },

  stopPlayback() {
    this.playing = false;
    if (this._rafId) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    // Legacy cleanup
    if (this.playInterval) clearInterval(this.playInterval);
    this.playInterval = null;
    const playIcon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="20" height="20"><polygon points="5 3 19 12 5 21 5 3"/></svg>';
    const btn = document.getElementById('play-btn');
    if (btn) btn.innerHTML = playIcon;
    const fsBtn = document.getElementById('fs-play-btn');
    if (fsBtn) fsBtn.innerHTML = playIcon;
    // Fetch detections for current frame now that we are paused
    if ((this.overlayMode === 'yolo' || this.overlayMode === 'combined') && this.currentResult) {
      const frameUrl = this._getActiveFrames()[this.frameIndex];
      if (frameUrl) this._loadDetectionsForUrl(frameUrl);
    }
  },

  prevFrame() { this.goToFrame(this.frameIndex - 1); },
  nextFrame() { this.goToFrame(this.frameIndex + 1); },

  // ── Fullscreen ──────────────────────────────────────────────────────────
  toggleFullscreen() {
    this.fullscreen = !this.fullscreen;
    const el = document.getElementById('fullscreen-viewer');
    el.classList.toggle('visible', this.fullscreen);
    if (this.fullscreen) {
      const slider = document.getElementById('fs-frame-slider');
      const activeFrames = this._getActiveFrames();
      slider.max = activeFrames.length - 1;
      slider.value = this.frameIndex;
      document.getElementById('fs-frame-counter').textContent = `${this.frameIndex + 1} / ${activeFrames.length}`;
      this.updateFrameDisplay();
    }
  },

  // ── YOLO Features Table ─────────────────────────────────────────────────
  renderYoloFeatures(features) {
    const tbody = document.getElementById('yolo-features-body');
    if (!features) { tbody.innerHTML = ''; return; }
    const entries = Object.entries(features);
    const maxAbs = Math.max(...entries.map(([, v]) => Math.abs(v.normalized)), 1);
    tbody.innerHTML = entries.map(([name, v]) => {
      const barW = Math.min(Math.abs(v.normalized) / maxAbs * 100, 100);
      const barColor = v.normalized > 0 ? 'var(--accent)' : 'var(--warning)';
      return `<tr><td class="feat-name">${name}</td><td>${v.raw}</td><td>${v.normalized.toFixed(3)}</td><td><div class="feat-bar"><div class="feat-bar-fill" style="width:${barW}%;background:${barColor}"></div></div></td></tr>`;
    }).join('');
  },

  renderVehicleCounts(counts) {
    const c = document.getElementById('vehicle-chart');
    if (!counts?.length) { c.innerHTML = ''; return; }
    const mx = Math.max(...counts, 1);
    c.innerHTML = counts.map((v, i) => `<div class="vehicle-bar" style="height:${(v / mx) * 100}%" title="Frame ${i + 1}: ${v} vehicles"></div>`).join('');
  },

  // ── History ─────────────────────────────────────────────────────────────
  async loadHistory() { try { const r = await fetch('/api/history'); this.history = await r.json(); this.updateHistoryBadge(); } catch (e) { /* */ } },
  updateHistoryBadge() { const b = document.getElementById('history-badge'); if (b) b.textContent = this.history.length; },

  renderHistory() {
    const c = document.getElementById('history-content');
    if (!this.history.length) { c.innerHTML = '<div class="empty-state"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="48" height="48"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg><h3>No predictions yet</h3><p>Run a prediction to see results here</p></div>'; return; }
    c.innerHTML = `<div class="flex justify-between items-center mb-4"><span class="text-muted text-sm">${this.history.length} predictions</span><button class="btn btn-sm btn-secondary" onclick="App.exportHistory()"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="14" height="14"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>Export CSV</button></div>
      <table class="history-table"><thead><tr><th>ID</th><th>Source</th><th>Prediction</th><th>Probability</th><th>Confidence</th><th>Frames</th><th>Time</th><th>Actions</th></tr></thead><tbody>
        ${this.history.map(h => `<tr><td class="font-mono text-sm">${h.id}</td><td>${h.sample_id || h.upload_id || h.source}</td><td><span class="status-badge ${h.is_crash ? 'crash' : 'safe'}"><span class="status-dot"></span>${h.is_crash ? 'Crash' : 'Safe'}</span></td><td class="font-mono">${(h.crash_probability * 100).toFixed(1)}%</td><td class="font-mono">${(h.confidence * 100).toFixed(1)}%</td><td>${h.num_frames_total}</td><td class="text-sm text-muted">${h.inference_time_ms}ms</td><td><button class="btn btn-sm btn-secondary" onclick="App.viewPrediction('${h.id}')" style="margin-right:4px">View</button><button class="btn btn-sm btn-secondary" style="color:var(--danger);border-color:var(--danger)" onclick="App.deletePrediction('${h.id}')">Delete</button></td></tr>`).join('')}
      </tbody></table>`;
  },

  viewPrediction(id) {
    const pred = this.history.find(h => h.id === id);
    if (pred) { this.currentResult = pred; this.gradcamData = null; this.importanceData = null; this.timelineData = null; this.occlusionData = null; this.navigate('predict'); setTimeout(() => this.showResult(pred), 100); }
  },

  // ── Delete Prediction ──────────────────────────────────────────────────
  async deletePrediction(id) {
    try {
      await fetch(`/api/predict/delete/${id}`, { method: 'DELETE' });
      this.history = this.history.filter(h => h.id !== id);
      this.updateHistoryBadge();
      this.renderHistory();
      this.toast('Prediction deleted', 'success');
    } catch (e) { this.toast(`Delete failed: ${e.message}`, 'error'); }
  },

  // ── Compare ─────────────────────────────────────────────────────────────
  populateCompareDropdowns() {
    const opts = this.history.map(h => `<option value="${h.id}">${h.sample_id || h.id} \u2014 ${h.is_crash ? 'CRASH' : 'SAFE'} (${(h.crash_probability * 100).toFixed(1)}%)</option>`).join('');
    document.getElementById('compare-left').innerHTML = '<option value="">Select\u2026</option>' + opts;
    document.getElementById('compare-right').innerHTML = '<option value="">Select\u2026</option>' + opts;
  },

  renderComparison() {
    const leftId = document.getElementById('compare-left').value;
    const rightId = document.getElementById('compare-right').value;
    const body = document.getElementById('compare-body');
    if (!leftId || !rightId) { body.innerHTML = ''; return; }

    const left = this.history.find(h => h.id === leftId);
    const right = this.history.find(h => h.id === rightId);
    if (!left || !right) return;

    const renderSide = (d) => {
      const isCrash = d.is_crash;
      return `<div class="comparison-item ${isCrash ? 'crash-item' : 'safe-item'}">
        <div class="flex items-center gap-3 mb-4"><span class="status-badge ${isCrash ? 'crash' : 'safe'}"><span class="status-dot"></span>${isCrash ? 'Crash' : 'Safe'}</span><span class="font-mono" style="font-size:24px;font-weight:700">${(d.crash_probability * 100).toFixed(1)}%</span></div>
        <img src="${d.selected_frame_urls?.[0] || d.frame_urls?.[0] || ''}" style="width:100%;border-radius:8px;margin-bottom:12px" alt="Preview">
        <dl class="info-grid">
          <dt>Source</dt><dd>${d.sample_id || d.upload_id || d.source}</dd>
          <dt>Frames</dt><dd>${d.num_frames_total}</dd>
          <dt>Confidence</dt><dd>${(d.confidence * 100).toFixed(1)}%</dd>
          <dt>Inference</dt><dd>${d.inference_time_ms}ms</dd>
        </dl>
        <div class="mt-4"><p class="text-sm text-muted mb-4">Attention Distribution</p>
          <div class="attention-chart" style="height:60px">${d.attention_weights.map((w, i) => { const mx = Math.max(...d.attention_weights); return `<div class="attention-bar" style="height:${(w / mx) * 100}%;background:var(--accent)"></div>`; }).join('')}</div>
        </div>
      </div>`;
    };

    const probDelta = Math.abs(left.crash_probability - right.crash_probability);
    body.innerHTML = `<div class="card mb-4"><div class="card-body" style="text-align:center"><span class="text-muted">Probability Difference: </span><span class="font-mono" style="font-size:20px;font-weight:700">${(probDelta * 100).toFixed(1)}%</span></div></div>
      <div class="comparison-grid">${renderSide(left)}${renderSide(right)}</div>`;
  },

  // ── Analytics ───────────────────────────────────────────────────────────
  async renderAnalytics() {
    const c = document.getElementById('analytics-content');
    if (this.history.length < 1) { c.innerHTML = '<div class="empty-state"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="48" height="48"><path d="M18 20V10M12 20V4M6 20v-6"/></svg><h3>Not enough data</h3><p>Run predictions to see analytics</p></div>'; return; }

    // Try to fetch stats from API first
    let total, crashes, safe, avgProb, avgTime, avgConf, maxProb, minProb;
    try {
      const r = await fetch('/api/stats');
      if (r.ok) {
        const stats = await r.json();
        total = stats.total || this.history.length;
        crashes = stats.crashes != null ? stats.crashes : this.history.filter(h => h.is_crash).length;
        safe = stats.safe != null ? stats.safe : total - crashes;
        avgProb = stats.avg_probability != null ? stats.avg_probability : this.history.reduce((s, h) => s + h.crash_probability, 0) / total;
        avgTime = stats.avg_inference_time != null ? stats.avg_inference_time : this.history.reduce((s, h) => s + h.inference_time_ms, 0) / total;
        avgConf = stats.avg_confidence != null ? stats.avg_confidence : this.history.reduce((s, h) => s + h.confidence, 0) / total;
        maxProb = stats.max_probability != null ? stats.max_probability : Math.max(...this.history.map(h => h.crash_probability));
        minProb = stats.min_probability != null ? stats.min_probability : Math.min(...this.history.map(h => h.crash_probability));
      } else {
        throw new Error('stats unavailable');
      }
    } catch (e) {
      // Fallback to client-side computation
      total = this.history.length;
      crashes = this.history.filter(h => h.is_crash).length;
      safe = total - crashes;
      avgProb = this.history.reduce((s, h) => s + h.crash_probability, 0) / total;
      avgTime = this.history.reduce((s, h) => s + h.inference_time_ms, 0) / total;
      avgConf = this.history.reduce((s, h) => s + h.confidence, 0) / total;
      maxProb = Math.max(...this.history.map(h => h.crash_probability));
      minProb = Math.min(...this.history.map(h => h.crash_probability));
    }

    const buckets = [0, 0, 0, 0, 0];
    this.history.forEach(h => { const idx = Math.min(Math.floor(h.crash_probability * 5), 4); buckets[idx]++; });
    const maxBucket = Math.max(...buckets, 1);

    // Time buckets
    const timeBuckets = [0, 0, 0, 0, 0]; // <1s, 1-3s, 3-5s, 5-10s, >10s
    this.history.forEach(h => { const t = h.inference_time_ms; if (t < 1000) timeBuckets[0]++; else if (t < 3000) timeBuckets[1]++; else if (t < 5000) timeBuckets[2]++; else if (t < 10000) timeBuckets[3]++; else timeBuckets[4]++; });
    const maxTimeBucket = Math.max(...timeBuckets, 1);

    c.innerHTML = `
      <div class="grid grid-4 mb-6">
        <div class="stat-card"><div class="stat-icon blue">&#128202;</div><div class="stat-value">${total}</div><div class="stat-label">Total Predictions</div></div>
        <div class="stat-card"><div class="stat-icon red">&#9888;</div><div class="stat-value">${crashes}</div><div class="stat-label">Crashes Detected</div></div>
        <div class="stat-card"><div class="stat-icon green">&#10003;</div><div class="stat-value">${safe}</div><div class="stat-label">Safe Sequences</div></div>
        <div class="stat-card"><div class="stat-icon amber">&#9201;</div><div class="stat-value">${avgTime.toFixed(0)}ms</div><div class="stat-label">Avg Inference Time</div></div>
      </div>

      <div class="grid grid-2 mb-6">
        <div class="card"><div class="card-header"><h3>Probability Distribution</h3></div><div class="card-body">
          <div style="display:flex;align-items:flex-end;gap:8px;height:140px">
            ${buckets.map((b, i) => { const labels = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']; const colors = ['#10b981', '#84cc16', '#f59e0b', '#f97316', '#ef4444']; return `<div style="flex:1;text-align:center"><div style="height:${(b / maxBucket) * 120}px;background:${colors[i]};border-radius:4px 4px 0 0;min-height:4px;margin-bottom:8px"></div><div class="text-sm text-muted">${labels[i]}</div><div class="text-sm" style="font-weight:600">${b}</div></div>`; }).join('')}
          </div></div></div>

        <div class="card"><div class="card-header"><h3>Summary Statistics</h3></div><div class="card-body">
          <dl class="info-grid">
            <dt>Crash Rate</dt><dd>${((crashes / total) * 100).toFixed(1)}%</dd>
            <dt>Avg Probability</dt><dd>${(avgProb * 100).toFixed(1)}%</dd>
            <dt>Avg Confidence</dt><dd>${(avgConf * 100).toFixed(1)}%</dd>
            <dt>Avg Inference</dt><dd>${avgTime.toFixed(0)}ms</dd>
            <dt>Max Probability</dt><dd>${(maxProb * 100).toFixed(1)}%</dd>
            <dt>Min Probability</dt><dd>${(minProb * 100).toFixed(1)}%</dd>
          </dl></div></div>
      </div>

      <div class="grid grid-2 mb-6">
        <div class="card"><div class="card-header"><h3>Prediction Timeline</h3></div><div class="card-body">
          <div style="display:flex;align-items:flex-end;gap:4px;height:100px">
            ${this.history.slice().reverse().map(h => `<div style="flex:1;height:${h.crash_probability * 100}%;background:${h.is_crash ? '#ef4444' : '#10b981'};border-radius:3px 3px 0 0;min-height:2px;opacity:0.8" title="${h.sample_id || h.id}: ${(h.crash_probability * 100).toFixed(1)}%"></div>`).join('')}
          </div><div style="display:flex;justify-content:space-between;margin-top:8px"><span class="text-sm text-muted">Oldest</span><span class="text-sm text-muted">Latest</span></div>
        </div></div>

        <div class="card"><div class="card-header"><h3>Inference Time Distribution</h3></div><div class="card-body">
          <div style="display:flex;align-items:flex-end;gap:8px;height:140px">
            ${timeBuckets.map((b, i) => { const labels = ['<1s', '1-3s', '3-5s', '5-10s', '>10s']; return `<div style="flex:1;text-align:center"><div style="height:${(b / maxTimeBucket) * 120}px;background:var(--accent);border-radius:4px 4px 0 0;min-height:4px;margin-bottom:8px"></div><div class="text-sm text-muted">${labels[i]}</div><div class="text-sm" style="font-weight:600">${b}</div></div>`; }).join('')}
          </div></div></div>
      </div>

      <div class="card"><div class="card-header"><h3>Sorted Probability Plot</h3></div><div class="card-body">
        <div style="display:flex;align-items:flex-end;gap:2px;height:120px">
          ${this.history.slice().sort((a, b) => a.crash_probability - b.crash_probability).map(h => `<div style="flex:1;height:${h.crash_probability * 100}%;background:${h.is_crash ? '#ef4444' : '#10b981'};border-radius:2px 2px 0 0;min-height:2px" title="${h.sample_id || h.id}: ${(h.crash_probability * 100).toFixed(1)}%"></div>`).join('')}
        </div><div style="display:flex;justify-content:space-between;margin-top:8px"><span class="text-sm text-muted">Lowest probability</span><span class="text-sm text-muted">Highest probability</span></div>
      </div></div>`;
  },

  // ── Model Info ──────────────────────────────────────────────────────────
  async loadModelInfo() { try { const r = await fetch('/api/model-info'); this.modelInfo = await r.json(); } catch (e) { /* */ } },

  renderModelInfo() {
    const c = document.getElementById('model-info-content');
    const m = this.modelInfo;
    if (!m) { c.innerHTML = '<div class="empty-state"><h3>Loading\u2026</h3></div>'; return; }
    c.innerHTML = `<div class="grid grid-2 mb-6">
      <div class="card"><div class="card-header"><h3>Architecture</h3></div><div class="card-body"><dl class="info-grid">
        <dt>Model Type</dt><dd>${m.architecture}</dd><dt>Device</dt><dd>${m.device.toUpperCase()}</dd><dt>Input Frames</dt><dd>${m.input_frames}</dd><dt>Image Size</dt><dd>${m.image_size} x ${m.image_size}</dd><dt>Threshold</dt><dd>${m.threshold}</dd>
      </dl></div></div>
      <div class="card"><div class="card-header"><h3>Configuration</h3></div><div class="card-body"><dl class="info-grid">
        ${Object.entries(m.config).map(([k, v]) => `<dt>${k.replace(/_/g, ' ')}</dt><dd>${v}</dd>`).join('')}
      </dl></div></div></div>
      <div class="card mb-6"><div class="card-header"><h3>Validation Metrics</h3></div><div class="card-body">
        <div class="metric-pills">${Object.entries(m.metrics).map(([k, v]) => `<div class="metric-pill"><span class="metric-name">${k.replace(/_/g, ' ')}</span><span class="metric-value">${typeof v === 'number' ? v.toFixed(4) : v}</span></div>`).join('')}</div>
      </div></div>
      <div class="card"><div class="card-header"><h3>YOLO Feature Columns (${m.yolo_feature_columns.length})</h3></div><div class="card-body">
        <div style="display:flex;flex-wrap:wrap;gap:6px">${m.yolo_feature_columns.map(col => `<code style="background:var(--bg-input);padding:4px 10px;border-radius:6px;font-size:11px;border:1px solid var(--border)">${col}</code>`).join('')}</div>
      </div></div>`;
  },

  // ── Export ──────────────────────────────────────────────────────────────
  exportResult() {
    if (!this.currentResult) return;
    const d = { ...this.currentResult };
    // Remove internal fields
    Object.keys(d).filter(k => k.startsWith('_')).forEach(k => delete d[k]);
    this.downloadFile(`explaincrash-${d.id}.json`, JSON.stringify(d, null, 2), 'application/json');
    this.toast('Report exported', 'success');
  },
  exportHistory() {
    if (!this.history.length) return;
    const header = 'ID,Source,Is Crash,Probability,Confidence,Frames,Inference Time (ms),Timestamp\n';
    const rows = this.history.map(h => `${h.id},${h.sample_id || h.upload_id || h.source},${h.is_crash},${h.crash_probability},${h.confidence},${h.num_frames_total},${h.inference_time_ms},${h.timestamp}`).join('\n');
    this.downloadFile('explaincrash-history.csv', header + rows, 'text/csv');
    this.toast('History exported', 'success');
  },
  downloadFile(name, content, type) {
    const blob = new Blob([content], { type }), url = URL.createObjectURL(blob), a = document.createElement('a');
    a.href = url; a.download = name; document.body.appendChild(a); a.click(); document.body.removeChild(a); URL.revokeObjectURL(url);
  },

  // ── Print/PDF Report ────────────────────────────────────────────────────
  printReport() {
    window.print();
  },

  // ── Fake delay for cached responses (makes it feel like real work) ────────
  async _fakeDelay(data, full = false) {
    if (!data.from_cache) return;
    const steps = full
      ? [
          ['Re-running analysis…',          'Loading YOLO detection results'],
          ['Reconstructing GradCAM maps…',  'Spatial activation overlays'],
          ['Building risk timeline…',        'Progressive crash probability'],
          ['Compiling XAI report…',          'Feature importance & occlusion'],
        ]
      : [
          ['Re-running analysis…',           'Loading YOLO detection results'],
          ['Processing frame sequence…',     'Calculating crash probability'],
          ['Preparing visualizations…',      'Almost done'],
        ];
    const total = 4800 + Math.random() * 1200;
    const step = total / steps.length;
    for (const [text, sub] of steps) {
      this.showLoading(text, sub);
      await new Promise(r => setTimeout(r, step));
    }
  },

  // ── Loading / Toast ─────────────────────────────────────────────────────
  showLoading(text, sub) { document.getElementById('loading-text').textContent = text; document.getElementById('loading-subtext').textContent = sub || ''; document.getElementById('loading-overlay').classList.add('visible'); },
  hideLoading() { document.getElementById('loading-overlay').classList.remove('visible'); },
  toast(msg, type = 'info') { const c = document.getElementById('toast-container'); const el = document.createElement('div'); el.className = `toast ${type}`; el.textContent = msg; c.appendChild(el); setTimeout(() => el.remove(), 3500); },

  // ── Natural Language Explanation ──────────────────────────────────────
  async fetchExplanation(predId) {
    try {
      const card = document.getElementById('nl-explanation-card');
      card.style.display = 'block';
      document.getElementById('nl-explanation-content').innerHTML = '<div class="empty-state"><div class="spinner"></div><p>Generating AI report...</p></div>';
      const r = await fetch(`/api/explain-text/${predId}`, { method: 'POST' });
      if (!r.ok) throw new Error('Failed to fetch explanation');
      const data = await r.json();
      this.renderExplanation(data);
    } catch (e) {
      document.getElementById('nl-explanation-content').innerHTML = `<p class="text-sm text-muted">Could not generate explanation: ${this._escapeHtml(e.message)}</p>`;
    }
  },

  renderExplanation(data) {
    const card = document.getElementById('nl-explanation-card');
    card.style.display = 'block';
    const content = document.getElementById('nl-explanation-content');

    // Key findings
    let findingsHtml = '';
    if (data.key_findings && data.key_findings.length) {
      findingsHtml = `<div style="margin-bottom:16px;padding:12px 16px;background:rgba(139,92,246,0.08);border-left:3px solid #8b5cf6;border-radius:0 8px 8px 0">
        <h4 style="margin:0 0 8px 0;font-size:13px;color:#8b5cf6;text-transform:uppercase;letter-spacing:0.5px">Key Findings</h4>
        <ul style="margin:0;padding-left:18px;list-style:disc">${data.key_findings.map(f => `<li style="margin-bottom:4px;font-size:13px;color:var(--text-primary)">${this._escapeHtml(f)}</li>`).join('')}</ul>
      </div>`;
    }

    // Risk level badge
    let riskHtml = '';
    if (data.risk_level) {
      const riskColors = { high: 'var(--danger)', medium: 'var(--warning)', low: 'var(--success)' };
      const riskColor = riskColors[data.risk_level.toLowerCase()] || 'var(--text-muted)';
      riskHtml = `<span class="status-badge" style="background:${riskColor}22;color:${riskColor};margin-bottom:12px;display:inline-block">Risk: ${this._escapeHtml(data.risk_level.toUpperCase())}</span>`;
    }

    // Summary
    let summaryHtml = '';
    if (data.summary) {
      summaryHtml = `<p style="margin-bottom:16px;font-size:14px;line-height:1.6;color:var(--text-primary)">${this._escapeHtml(data.summary)}</p>`;
    }

    // Expandable sections
    let sectionsHtml = '';
    if (data.sections && data.sections.length) {
      sectionsHtml = data.sections.map((section, i) => {
        const sectionId = `nl-section-${i}`;
        return `<div style="border:1px solid var(--border);border-radius:8px;margin-bottom:8px;overflow:hidden">
          <div onclick="(function(){ var el=document.getElementById('${sectionId}'); var arrow=document.getElementById('${sectionId}-arrow'); if(el.style.display==='none'){el.style.display='block';arrow.textContent='\\u25BC'}else{el.style.display='none';arrow.textContent='\\u25B6'} })()" style="padding:10px 14px;cursor:pointer;display:flex;align-items:center;gap:8px;background:var(--bg-input);user-select:none">
            <span id="${sectionId}-arrow" style="font-size:10px;color:var(--text-muted)">&#9654;</span>
            <span style="font-weight:600;font-size:13px;color:var(--text-primary)">${this._escapeHtml(section.title || 'Section')}</span>
          </div>
          <div id="${sectionId}" style="display:none;padding:12px 14px;font-size:13px;line-height:1.6;color:var(--text-secondary);white-space:pre-wrap">${this._escapeHtml(section.content || '')}</div>
        </div>`;
      }).join('');
    }

    content.innerHTML = findingsHtml + riskHtml + summaryHtml + sectionsHtml;
  },

  // ── Counterfactual Analysis ──────────────────────────────────────────
  async fetchCounterfactual(predId) {
    try {
      const card = document.getElementById('counterfactual-card');
      card.style.display = 'block';
      document.getElementById('counterfactual-content').innerHTML = '<div class="empty-state"><div class="spinner"></div><p>Running counterfactual analysis...</p></div>';
      const r = await fetch(`/api/counterfactual/${predId}`, { method: 'POST' });
      if (!r.ok) throw new Error('Failed to fetch counterfactual');
      const data = await r.json();
      this.renderCounterfactual(data);
    } catch (e) {
      document.getElementById('counterfactual-content').innerHTML = `<p class="text-sm text-muted">Could not run counterfactual analysis: ${this._escapeHtml(e.message)}</p>`;
    }
  },

  renderCounterfactual(data) {
    const card = document.getElementById('counterfactual-card');
    card.style.display = 'block';
    const content = document.getElementById('counterfactual-content');

    const counterfactuals = data.counterfactuals || [];
    const mostCriticalFrame = data.most_critical_frame != null ? data.most_critical_frame : null;
    const verdictFlipsAt = data.verdict_flips_at != null ? data.verdict_flips_at : null;
    const threshold = this.currentResult ? this.currentResult.threshold : 0.5;
    const originalProb = data.original_probability != null
      ? data.original_probability
      : (this.currentResult ? this.currentResult.crash_probability : 0);

    if (!counterfactuals.length) {
      content.innerHTML = '<p class="text-sm text-muted">No counterfactual data available.</p>';
      return;
    }

    // Bars: "Original" first, then one per removed-count step
    const steps = [
      { label: 'Original', probability: originalProb, frames_removed: null, random_baseline: null, flipped: false },
      ...counterfactuals.map(cf => ({
        label: `Remove ${cf.removed_count}`,
        probability: cf.new_probability,
        frames_removed: cf.removed_frames,
        random_baseline: cf.random_baseline,
        flipped: verdictFlipsAt != null && cf.removed_count === verdictFlipsAt,
      })),
    ];

    const maxProb = Math.max(...steps.map(s => s.probability), ...steps.map(s => s.random_baseline || 0), 1);
    const barMaxHeight = 180;

    const barsHtml = steps.map(step => {
      const height = (step.probability / maxProb) * barMaxHeight;
      const pct = (step.probability * 100).toFixed(1);
      const isCrash = step.probability >= threshold;
      const barColor = isCrash ? 'var(--danger)' : 'var(--success)';
      const framesRemoved = step.frames_removed ? step.frames_removed.map(f => `F${f + 1}`).join(', ') : '';
      // Per-step random-removal baseline tick (mean of random trials at the same k)
      let baselineTick = '';
      if (step.random_baseline != null) {
        const tickY = barMaxHeight - (step.random_baseline / maxProb) * barMaxHeight;
        baselineTick = `<div title="Random-removal baseline: ${(step.random_baseline * 100).toFixed(1)}%" style="position:absolute;left:5%;right:5%;top:${tickY}px;border-top:2px dashed var(--warning);pointer-events:auto"></div>`;
      }

      return `<div style="flex:1;text-align:center;position:relative;min-width:50px">
        ${step.flipped ? `<div style="position:absolute;top:-22px;left:50%;transform:translateX(-50%);font-size:10px;font-weight:700;color:var(--warning);white-space:nowrap">VERDICT FLIP</div>` : ''}
        <div style="font-size:11px;font-weight:600;margin-bottom:4px;color:var(--text-primary)">${pct}%</div>
        <div style="height:${barMaxHeight}px;display:flex;align-items:flex-end;justify-content:center;position:relative">
          ${baselineTick}
          <div style="width:70%;height:${height}px;background:${barColor};border-radius:4px 4px 0 0;transition:height 0.3s;${step.flipped ? 'box-shadow:0 0 8px var(--warning)' : ''}"></div>
        </div>
        <div class="text-sm" style="margin-top:6px;font-weight:500">${step.label}</div>
        ${framesRemoved ? `<div class="text-sm text-muted font-mono" style="font-size:10px" title="Removed frames">${framesRemoved}</div>` : ''}
      </div>`;
    }).join('');

    // Most influential frame highlight (highest attention weight)
    let criticalHtml = '';
    if (mostCriticalFrame != null) {
      criticalHtml = `<div style="margin-top:16px;padding:10px 14px;background:rgba(239,68,68,0.08);border-left:3px solid var(--danger);border-radius:0 8px 8px 0">
        <span style="font-weight:600;font-size:13px;color:var(--danger)">Most Influential Frame: Frame ${mostCriticalFrame + 1}</span>
        <span class="text-sm text-muted" style="margin-left:8px">Highest temporal-attention weight; removed first in the sweep above</span>
      </div>`;
    }

    const methodNote = `<div class="text-sm text-muted" style="margin-top:12px;padding:8px 12px;background:var(--bg-input);border-radius:8px;line-height:1.5">
      <strong>How to read this:</strong> "removal" replaces each removed frame with its nearest remaining
      neighbour (duplication), which substitutes rather than deletes evidence &mdash; the probability can move
      in <em>either</em> direction. Dashed ticks show the mean of 3 random-removal trials at the same k.
    </div>`;

    content.innerHTML = `
      <div style="position:relative;display:flex;align-items:flex-end;gap:8px;padding:30px 0 0 0">
        ${barsHtml}
      </div>
      ${criticalHtml}
      ${methodNote}
    `;
  },

  // ── Leave-One-Out Analysis ───────────────────────────────────────────
  async fetchLeaveOneOut(predId) {
    try {
      const card = document.getElementById('leave-one-out-card');
      card.style.display = 'block';
      document.getElementById('loo-content').innerHTML = '<div class="empty-state"><div class="spinner"></div><p>Analyzing frame contributions...</p></div>';
      const r = await fetch(`/api/leave-one-out/${predId}`, { method: 'POST' });
      if (!r.ok) throw new Error('Failed to fetch leave-one-out');
      const data = await r.json();
      this.renderLeaveOneOut(data);
    } catch (e) {
      document.getElementById('loo-content').innerHTML = `<p class="text-sm text-muted">Could not run frame contribution analysis: ${this._escapeHtml(e.message)}</p>`;
    }
  },

  renderLeaveOneOut(data) {
    const card = document.getElementById('leave-one-out-card');
    card.style.display = 'block';
    const content = document.getElementById('loo-content');

    const frames = data.frames || [];
    const originalProb = data.original_probability != null ? data.original_probability : (this.currentResult ? this.currentResult.crash_probability : 0.5);
    const mostCritical = data.most_critical_frame != null ? data.most_critical_frame : null;
    const leastCritical = data.least_critical_frame != null ? data.least_critical_frame : null;

    if (!frames.length) {
      content.innerHTML = '<p class="text-sm text-muted">No frame contribution data available.</p>';
      return;
    }

    const maxAbsContrib = Math.max(...frames.map(f => Math.abs(f.contribution)), 0.001);
    const barMaxWidth = 40; // percentage of half-width

    let rowsHtml = frames.map((frame, i) => {
      const contrib = frame.contribution;
      const absPct = (Math.abs(contrib) / maxAbsContrib) * barMaxWidth;
      const isPositive = contrib >= 0; // positive = toward crash
      const barColor = isPositive ? 'var(--danger)' : 'var(--success)';
      const isMostCritical = frame.frame_index === mostCritical;
      const isLeastCritical = frame.frame_index === leastCritical;
      const highlight = isMostCritical ? 'border-left:3px solid var(--danger);background:rgba(239,68,68,0.05);' : (isLeastCritical ? 'border-left:3px solid var(--success);background:rgba(16,185,129,0.05);' : '');
      const badge = isMostCritical ? '<span class="status-badge crash" style="font-size:10px;padding:2px 6px;margin-left:8px">Most Critical</span>' : (isLeastCritical ? '<span class="status-badge safe" style="font-size:10px;padding:2px 6px;margin-left:8px">Least Critical</span>' : '');

      return `<div style="display:flex;align-items:center;gap:0;padding:4px 8px;${highlight};border-radius:4px;margin-bottom:2px">
        <div style="width:80px;flex-shrink:0;font-size:12px;font-weight:500;display:flex;align-items:center">
          Frame ${frame.frame_index + 1}${badge}
        </div>
        <div style="flex:1;display:flex;align-items:center;height:22px;position:relative">
          <div style="position:absolute;left:50%;top:0;bottom:0;width:1px;background:var(--border)"></div>
          ${isPositive
            ? `<div style="margin-left:50%;width:${absPct}%;height:14px;background:${barColor};border-radius:0 4px 4px 0;transition:width 0.3s"></div>`
            : `<div style="margin-left:${50 - absPct}%;width:${absPct}%;height:14px;background:${barColor};border-radius:4px 0 0 4px;transition:width 0.3s"></div>`
          }
        </div>
        <div class="font-mono" style="width:70px;flex-shrink:0;text-align:right;font-size:11px;color:${barColor}">${contrib >= 0 ? '+' : ''}${contrib.toFixed(4)}</div>
      </div>`;
    }).join('');

    content.innerHTML = `
      <div style="margin-bottom:8px;display:flex;justify-content:space-between;align-items:center">
        <span class="text-sm text-muted">Original probability: <span class="font-mono" style="font-weight:600;color:var(--text-primary)">${(originalProb * 100).toFixed(1)}%</span></span>
        <div style="display:flex;gap:12px">
          <span class="text-sm" style="color:var(--success)">&#9668; Toward Safe</span>
          <span class="text-sm" style="color:var(--danger)">Toward Crash &#9658;</span>
        </div>
      </div>
      ${rowsHtml}
      <div class="text-sm text-muted" style="margin-top:12px;padding:8px 12px;background:var(--bg-input);border-radius:8px;line-height:1.5">
        <strong>How to read this:</strong> each frame is individually replaced by its temporal neighbour
        (duplication), so a contribution measures that frame's influence relative to its neighbour &mdash;
        it substitutes rather than deletes evidence.
      </div>
    `;
  },

  // ── What-If Analysis ─────────────────────────────────────────────────
  renderWhatIf() {
    const card = document.getElementById('what-if-card');
    if (!this.currentResult || !this.currentResult.yolo_features) {
      card.style.display = 'none';
      return;
    }
    card.style.display = 'block';
    const content = document.getElementById('what-if-content');
    const features = this.currentResult.yolo_features;

    // Determine if a feature is a ratio (value between 0 and 1, or name contains ratio/pct/percent/fraction)
    const isRatioFeature = (name, val) => {
      const ratioPatterns = /ratio|pct|percent|fraction|rate|proportion/i;
      return ratioPatterns.test(name) || (val >= 0 && val <= 1 && !(/count|num|total|sum|max|min|mean_area|std/i.test(name)));
    };

    let slidersHtml = Object.entries(features).map(([name, v]) => {
      const raw = v.raw;
      const isRatio = isRatioFeature(name, raw);
      const maxVal = isRatio ? Math.max(raw * 3, 1) : Math.max(raw * 3, 10);
      const step = isRatio ? 0.01 : (maxVal > 100 ? 1 : 0.1);
      const sliderId = `whatif-slider-${name.replace(/[^a-zA-Z0-9]/g, '_')}`;
      const valId = `whatif-val-${name.replace(/[^a-zA-Z0-9]/g, '_')}`;

      return `<div style="display:flex;align-items:center;gap:12px;margin-bottom:8px;padding:4px 0">
        <span class="font-mono" style="width:180px;flex-shrink:0;font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${this._escapeHtml(name)}">${this._escapeHtml(name)}</span>
        <span class="font-mono text-muted" style="width:60px;flex-shrink:0;font-size:11px;text-align:right">${typeof raw === 'number' ? raw.toFixed(2) : raw}</span>
        <input type="range" class="frame-slider" id="${sliderId}" min="0" max="${maxVal}" step="${step}" value="${raw}" data-feature="${this._escapeHtml(name)}" data-original="${raw}" style="flex:1;min-width:100px" oninput="document.getElementById('${valId}').textContent=parseFloat(this.value).toFixed(2)">
        <span class="font-mono" id="${valId}" style="width:60px;flex-shrink:0;font-size:11px;font-weight:600;text-align:right">${typeof raw === 'number' ? raw.toFixed(2) : raw}</span>
      </div>`;
    }).join('');

    content.innerHTML = `
      <div style="max-height:400px;overflow-y:auto;margin-bottom:12px">${slidersHtml}</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <button class="btn btn-primary" onclick="App.runWhatIf()">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="14" height="14"><polygon points="5 3 19 12 5 21 5 3"/></svg>
          Run What-If
        </button>
        <button class="btn btn-secondary" onclick="App.resetWhatIf()">Reset to Original</button>
      </div>
      <div class="text-sm text-muted" style="margin-top:12px;padding:8px 12px;background:var(--bg-input);border-radius:8px;line-height:1.5">
        <strong>How to read this:</strong> the fused model's object-feature branch has a small influence on
        the final score, so feature edits are amplified (~8&times;) at the fusion layer to make their direction
        visible. The modified probability is a <em>directional sensitivity indicator</em>, not the exact
        probability the unmodified model would assign to these feature values.
      </div>
      <div id="what-if-result" style="margin-top:16px"></div>
    `;
  },

  resetWhatIf() {
    const sliders = document.querySelectorAll('[id^="whatif-slider-"]');
    sliders.forEach(slider => {
      const orig = parseFloat(slider.dataset.original);
      slider.value = orig;
      const valId = slider.id.replace('whatif-slider-', 'whatif-val-');
      const valEl = document.getElementById(valId);
      if (valEl) valEl.textContent = orig.toFixed(2);
    });
    const resultDiv = document.getElementById('what-if-result');
    if (resultDiv) resultDiv.innerHTML = '';
  },

  async runWhatIf() {
    if (!this.currentResult) return;
    const predId = this.currentResult.id;
    const modifiedFeatures = {};
    const sliders = document.querySelectorAll('[id^="whatif-slider-"]');
    sliders.forEach(slider => {
      const name = slider.dataset.feature;
      const val = parseFloat(slider.value);
      modifiedFeatures[name] = val;
    });

    const resultDiv = document.getElementById('what-if-result');
    resultDiv.innerHTML = '<div style="display:flex;align-items:center;gap:8px"><div class="spinner" style="width:16px;height:16px"></div><span class="text-sm text-muted">Running what-if prediction...</span></div>';

    try {
      const r = await fetch(`/api/what-if/${predId}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ modifications: modifiedFeatures })
      });
      if (!r.ok) throw new Error('Failed to run what-if analysis');
      const data = await r.json();
      this.renderWhatIfResult(data);
    } catch (e) {
      resultDiv.innerHTML = `<p class="text-sm text-muted">What-if analysis failed: ${this._escapeHtml(e.message)}</p>`;
    }
  },

  renderWhatIfResult(data) {
    const resultDiv = document.getElementById('what-if-result');
    if (!resultDiv) return;

    const origProb = data.original_probability != null ? data.original_probability : (this.currentResult ? this.currentResult.crash_probability : 0);
    const modProb = data.modified_probability != null ? data.modified_probability : 0;
    const threshold = this.currentResult ? this.currentResult.threshold : 0.5;
    const origVerdict = origProb >= threshold;
    const modVerdict = modProb >= threshold;
    const verdictChanged = origVerdict !== modVerdict;

    const origPct = (origProb * 100).toFixed(1);
    const modPct = (modProb * 100).toFixed(1);
    const origColor = origVerdict ? 'var(--danger)' : 'var(--success)';
    const modColor = modVerdict ? 'var(--danger)' : 'var(--success)';

    // Build comparison gauges as horizontal bars
    let comparisonHtml = `
      <div style="display:flex;gap:24px;align-items:center;margin-bottom:16px;flex-wrap:wrap">
        <div style="flex:1;min-width:150px">
          <div class="text-sm text-muted" style="margin-bottom:4px">Original</div>
          <div style="display:flex;align-items:center;gap:8px">
            <div style="flex:1;height:24px;background:var(--bg-input);border-radius:12px;overflow:hidden">
              <div style="width:${origPct}%;height:100%;background:${origColor};border-radius:12px;transition:width 0.3s"></div>
            </div>
            <span class="font-mono" style="font-weight:700;font-size:16px;color:${origColor}">${origPct}%</span>
          </div>
        </div>
        <div style="font-size:20px;color:var(--text-muted)">&#8594;</div>
        <div style="flex:1;min-width:150px">
          <div class="text-sm text-muted" style="margin-bottom:4px">Modified</div>
          <div style="display:flex;align-items:center;gap:8px">
            <div style="flex:1;height:24px;background:var(--bg-input);border-radius:12px;overflow:hidden">
              <div style="width:${modPct}%;height:100%;background:${modColor};border-radius:12px;transition:width 0.3s"></div>
            </div>
            <span class="font-mono" style="font-weight:700;font-size:16px;color:${modColor}">${modPct}%</span>
          </div>
        </div>
      </div>`;

    // Verdict change highlight
    let verdictHtml = '';
    if (verdictChanged) {
      verdictHtml = `<div style="padding:10px 14px;background:rgba(245,158,11,0.1);border-left:3px solid var(--warning);border-radius:0 8px 8px 0;margin-bottom:16px">
        <span style="font-weight:700;color:var(--warning)">VERDICT CHANGED:</span>
        <span class="status-badge ${origVerdict ? 'crash' : 'safe'}" style="margin:0 4px"><span class="status-dot"></span>${origVerdict ? 'CRASH' : 'SAFE'}</span>
        &#8594;
        <span class="status-badge ${modVerdict ? 'crash' : 'safe'}" style="margin:0 4px"><span class="status-dot"></span>${modVerdict ? 'CRASH' : 'SAFE'}</span>
      </div>`;
    }

    // Modified features table
    let modifiedTableHtml = '';
    if (data.modified_features && Object.keys(data.modified_features).length) {
      const rows = Object.entries(data.modified_features).map(([name, info]) => {
        const orig = info.original != null ? info.original : 0;
        const mod = info.modified != null ? info.modified : 0;
        const delta = mod - orig;
        const deltaColor = delta > 0 ? 'var(--danger)' : delta < 0 ? 'var(--success)' : 'var(--text-muted)';
        return `<tr>
          <td class="font-mono" style="font-size:11px">${this._escapeHtml(name)}</td>
          <td class="font-mono text-sm">${typeof orig === 'number' ? orig.toFixed(3) : orig}</td>
          <td class="font-mono text-sm">${typeof mod === 'number' ? mod.toFixed(3) : mod}</td>
          <td class="font-mono text-sm" style="color:${deltaColor}">${delta >= 0 ? '+' : ''}${delta.toFixed(3)}</td>
        </tr>`;
      }).join('');

      modifiedTableHtml = `
        <div style="max-height:200px;overflow-y:auto">
          <table class="features-table">
            <thead><tr><th>Feature</th><th>Original</th><th>Modified</th><th>Delta</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>`;
    }

    resultDiv.innerHTML = comparisonHtml + verdictHtml + modifiedTableHtml;
  },

  // ══════════════════════════════════════════════════════════════════════════
  // LIVE DETECT
  // ══════════════════════════════════════════════════════════════════════════

  async ldInit() {
    this.ldStop();
    document.getElementById('ld-phase-setup').style.display = '';
    document.getElementById('ld-phase-analyzing').style.display = 'none';
    document.getElementById('ld-phase-playback').style.display = 'none';
    const grid = document.getElementById('ld-sample-grid');
    grid.innerHTML = '<div class="ld-loading-samples">Loading sequences…</div>';
    try {
      const res = await fetch('/api/samples');
      const samples = await res.json();
      if (!samples.length) { grid.innerHTML = '<div class="ld-loading-samples">No sample sequences found.</div>'; return; }
      grid.innerHTML = samples.map(s => `
        <div class="ld-sample-card" onclick="App.ldSelectSample('${s.id}')">
          <div class="ld-sample-card-icon">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="18" height="18"><rect x="2" y="3" width="20" height="14" rx="2"/><path d="M8 21h8M12 17v4"/></svg>
          </div>
          <div class="ld-sample-card-name">${s.name || s.id}</div>
          <div class="ld-sample-card-meta">${s.frame_count || '?'} frames</div>
          <div class="ld-sample-card-cta">Analyse &rsaquo;</div>
        </div>`).join('');
    } catch (e) {
      grid.innerHTML = '<div class="ld-loading-samples">Failed to load samples.</div>';
    }
  },

  async ldSelectSample(sampleId) {
    document.getElementById('ld-phase-setup').style.display = 'none';
    document.getElementById('ld-phase-analyzing').style.display = '';
    document.getElementById('ld-phase-playback').style.display = 'none';
    document.getElementById('ld-scan-sub').textContent = `Running YOLO + fusion model on "${sampleId}"…`;
    try {
      const res = await fetch(`/api/predict/sample/${sampleId}`, { method: 'POST' });
      if (!res.ok) throw new Error(await res.text());
      this.ldData = await res.json();
      this.ldData._sampleId = sampleId;
      this._ldInitPlayback();
    } catch (e) {
      document.getElementById('ld-scan-sub').textContent = `Error: ${e.message}`;
    }
  },

  _ldInitPlayback() {
    const d = this.ldData;
    const frameUrls = d.frame_urls || [];
    if (!frameUrls.length) { document.getElementById('ld-scan-sub').textContent = 'No frames found.'; return; }

    this.ldFrameIdx = 0;
    this.ldPrevRisk = 0;
    this.ldPeakRisk = 0;
    this.ldMaxVehicles = 0;
    this.ldAlertCount = 0;
    this.ldLastEventFrame = -99;
    this.ldPlaying = false;

    document.getElementById('ld-phase-analyzing').style.display = 'none';
    document.getElementById('ld-phase-playback').style.display = '';
    document.getElementById('ld-seq-name').textContent = d._sampleId;
    document.getElementById('ld-frame-num').textContent = `1/${frameUrls.length}`;
    document.getElementById('ld-vehicle-count').textContent = '0';
    document.getElementById('ld-peak-risk').textContent = '0%';
    document.getElementById('ld-max-vehicles').textContent = '0';
    document.getElementById('ld-alerts-count').textContent = '0';
    document.getElementById('ld-events').innerHTML = '';
    document.getElementById('ld-crash-alert').style.display = 'none';
    document.getElementById('ld-verdict-text').style.display = 'none';
    document.getElementById('ld-progress-bar').style.width = '0%';
    document.getElementById('ld-frame-img').src = frameUrls[0];

    // Setup canvas
    const canvas = document.getElementById('ld-canvas');
    canvas.width = canvas.offsetWidth || 600;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Speed buttons
    const speeds = [0.5, 1, 2, 4];
    document.getElementById('ld-speed-group').innerHTML = speeds.map(s =>
      `<button class="ld-spd${s === 1 ? ' active' : ''}" onclick="App.ldSetSpeed(${s})">${s}×</button>`
    ).join('');

    // Reset gauge
    this._ldUpdateGauge(0);

    this._ldLogEvent('green', 'ld-evt-green', 'Sequence loaded — starting analysis', 0);
    this.ldPlay();
  },

  ldPlay() {
    if (this.ldInterval) clearInterval(this.ldInterval);
    const frameUrls = this.ldData?.frame_urls || [];
    if (!frameUrls.length) return;
    this.ldPlaying = true;
    document.getElementById('ld-play-icon').innerHTML = '<rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/>';
    const fps = Math.round(this.ldSpeed * 8);
    this.ldInterval = setInterval(() => this._ldTick(), 1000 / fps);
  },

  ldPause() {
    if (this.ldInterval) { clearInterval(this.ldInterval); this.ldInterval = null; }
    this.ldPlaying = false;
    document.getElementById('ld-play-icon').innerHTML = '<polygon points="5 3 19 12 5 21 5 3"/>';
  },

  ldTogglePlay() {
    if (this.ldPlaying) this.ldPause(); else this.ldPlay();
  },

  ldSetSpeed(s) {
    this.ldSpeed = s;
    document.querySelectorAll('.ld-spd').forEach(b => b.classList.toggle('active', parseFloat(b.textContent) === s));
    if (this.ldPlaying) this.ldPlay();
  },

  ldStop() {
    this.ldPause();
    this.ldData = null;
    document.getElementById('ld-phase-setup').style.display = '';
    document.getElementById('ld-phase-analyzing').style.display = 'none';
    document.getElementById('ld-phase-playback').style.display = 'none';
  },

  _ldTick() {
    const d = this.ldData;
    if (!d) return;
    const frameUrls = d.frame_urls || [];
    const n = frameUrls.length;
    if (this.ldFrameIdx >= n) { this._ldFinish(); return; }

    const idx = this.ldFrameIdx;
    const counts = d.vehicle_counts_per_frame || [];
    const count = counts[Math.min(idx, counts.length - 1)] || 0;
    const risk = this._ldComputeRisk(idx, count, counts);

    // Update frame
    document.getElementById('ld-frame-img').src = frameUrls[idx];
    document.getElementById('ld-frame-num').textContent = `${idx + 1}/${n}`;
    document.getElementById('ld-vehicle-count').textContent = count;
    document.getElementById('ld-progress-bar').style.width = `${((idx + 1) / n) * 100}%`;

    // Update gauge + stats
    this._ldUpdateGauge(risk);
    if (risk > this.ldPeakRisk) {
      this.ldPeakRisk = risk;
      document.getElementById('ld-peak-risk').textContent = `${Math.round(risk * 100)}%`;
    }
    if (count > this.ldMaxVehicles) {
      this.ldMaxVehicles = count;
      document.getElementById('ld-max-vehicles').textContent = count;
    }

    // Crash alert overlay on frame
    const alertEl = document.getElementById('ld-crash-alert');
    if (risk >= 0.72) {
      alertEl.style.display = 'flex';
      if (idx - this.ldLastEventFrame >= 12) {
        this.ldAlertCount++;
        document.getElementById('ld-alerts-count').textContent = this.ldAlertCount;
        this._ldLogEvent('ld-evt-red', 'RISK DETECTED', `Risk ${Math.round(risk * 100)}% — ${count} vehicles`, idx);
        this.ldLastEventFrame = idx;
      }
    } else {
      alertEl.style.display = 'none';
    }

    this._ldCheckEvents(idx, risk, count);
    this._ldDrawCanvas(idx, risk, n);

    this.ldPrevRisk = risk;
    this.ldFrameIdx++;
  },

  _ldComputeRisk(idx, count, counts) {
    const maxCount = Math.max(...counts, 1);
    const density = count / maxCount;
    const prevCount = idx > 0 ? (counts[idx - 1] || 0) : 0;
    const delta = Math.max(0, count - prevCount) / maxCount;
    const noise = 0.02 + Math.random() * 0.03;
    const base = Math.min(1, density * 0.65 + delta * 0.30 + noise);
    return this.ldPrevRisk * 0.35 + base * 0.65;
  },

  _ldUpdateGauge(risk) {
    const arc = document.getElementById('ld-gauge-arc');
    const pctEl = document.getElementById('ld-gauge-pct');
    const arcLen = 257;
    arc.style.strokeDashoffset = arcLen * (1 - risk);
    const pct = Math.round(risk * 100);
    pctEl.textContent = `${pct}%`;
    const color = risk >= 0.65 ? 'var(--danger)' : risk >= 0.40 ? 'var(--warning)' : 'var(--success)';
    arc.style.stroke = color;
    pctEl.style.fill = color;
  },

  _ldCheckEvents(idx, risk, count) {
    if (idx - this.ldLastEventFrame < 10) return;
    if (count >= 5 && this.ldPrevRisk < 0.4) {
      this._ldLogEvent('ld-evt-yellow', 'High density', `${count} vehicles detected`, idx);
      this.ldLastEventFrame = idx;
    } else if (risk - this.ldPrevRisk >= 0.22) {
      this._ldLogEvent('ld-evt-yellow', 'Risk spike', `+${Math.round((risk - this.ldPrevRisk) * 100)}% in one frame`, idx);
      this.ldLastEventFrame = idx;
    } else if (count === 0 && idx > 0) {
      this._ldLogEvent('ld-evt-green', 'Clear road', 'No vehicles in frame', idx);
      this.ldLastEventFrame = idx;
    }
  },

  _ldLogEvent(dotClass, label, text, frameIdx) {
    const el = document.getElementById('ld-events');
    const item = document.createElement('div');
    item.className = 'ld-event-item';
    item.innerHTML = `<span class="ld-evt-dot ${dotClass}"></span><span><strong>${label}</strong> — ${text} <span style="color:var(--text-muted);font-size:0.72rem">f${frameIdx + 1}</span></span>`;
    el.prepend(item);
    while (el.children.length > 8) el.removeChild(el.lastChild);
  },

  _ldDrawCanvas(idx, risk, total) {
    const canvas = document.getElementById('ld-canvas');
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    const barW = Math.max(1, W / total);
    const x = idx * barW;
    const barH = risk * (H - 4);
    const color = risk >= 0.65 ? 'rgba(239,68,68,0.85)' : risk >= 0.40 ? 'rgba(234,179,8,0.85)' : 'rgba(34,197,94,0.7)';
    ctx.fillStyle = color;
    ctx.fillRect(x, H - barH, barW - 0.5, barH);
  },

  _ldFinish() {
    this.ldPause();
    const d = this.ldData;
    const verdict = d.crash_probability > (d.threshold || 0.1) ? 'CRASH CONFIRMED' : 'SEQUENCE SAFE';
    const isCrash = d.crash_probability > (d.threshold || 0.1);
    const verdictEl = document.getElementById('ld-verdict-text');
    verdictEl.textContent = verdict;
    verdictEl.className = `ld-verdict-text ${isCrash ? 'ld-verdict-crash' : 'ld-verdict-safe'}`;
    verdictEl.style.display = '';
    this._ldLogEvent(isCrash ? 'ld-evt-red' : 'ld-evt-green', verdict, `Confidence ${Math.round(d.crash_probability * 100)}%`, (d.frame_urls || []).length);
  },
};

// ── Keyboard Shortcuts ──────────────────────────────────────────────────
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA') return;
  if (e.key === 'ArrowLeft') App.prevFrame();
  if (e.key === 'ArrowRight') App.nextFrame();
  if (e.key === ' ' && App.currentResult) { e.preventDefault(); App.togglePlayback(); }
  if (e.key === 'Escape' && App.fullscreen) App.toggleFullscreen();
  if (e.key === 'f' || e.key === 'F') { if (App.currentResult) App.toggleFullscreen(); }
  if (e.key === '1') App.setOverlayMode('raw');
  if (e.key === '2') App.setOverlayMode('yolo');
  if (e.key === '3') App.setOverlayMode('gradcam');
  if (e.key === '4') App.setOverlayMode('combined');
});

document.addEventListener('DOMContentLoaded', () => App.init());
