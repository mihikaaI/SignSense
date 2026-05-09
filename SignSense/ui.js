const UI = (() => {

  const els = {
    statusPill:       () => document.getElementById('statusPill'),
    statusText:       () => document.getElementById('statusText'),
    handBadge:        () => document.getElementById('handBadge'),
    badgeRight:       () => document.getElementById('badgeRight'),
    badgeLeft:        () => document.getElementById('badgeLeft'),
    badgeFace:        () => document.getElementById('badgeFace'),
    fpsBadge:         () => document.getElementById('fpsBadge'),
    noHandOverlay:    () => document.getElementById('noHandOverlay'),
    predLabel:        () => document.getElementById('predLabel'),
    predConf:         () => document.getElementById('predConf'),
    confFill:         () => document.getElementById('confFill'),
    holdFill:         () => document.getElementById('holdFill'),
    wordBuffer:       () => document.getElementById('wordBuffer'),
    wordCount:        () => document.getElementById('wordCount'),
    sentenceText:     () => document.getElementById('sentenceText'),
    historyList:      () => document.getElementById('historyList'),
    nlpModeBadge:     () => document.getElementById('nlpModeBadge'),
    toastContainer:   () => document.getElementById('toastContainer'),
    trainingOverlay:  () => document.getElementById('trainingOverlay'),
    settingsOverlay:  () => document.getElementById('settingsOverlay'),
    signLabel:        () => document.getElementById('signLabel'),
    sampleCount:      () => document.getElementById('sampleCount'),
    sampleStatus:     () => document.getElementById('sampleStatus'),
    sampleFill:       () => document.getElementById('sampleFill'),
    captureBtn:       () => document.getElementById('captureBtn'),
    saveSignBtn:      () => document.getElementById('saveSignBtn'),
    trainedList:      () => document.getElementById('trainedList'),
    trainedCount:     () => document.getElementById('trainedCount'),
    trainCountdown:   () => document.getElementById('trainCountdown'),
    confThreshold:    () => document.getElementById('confThreshold'),
    confThresholdVal: () => document.getElementById('confThresholdVal'),
    holdDuration:     () => document.getElementById('holdDuration'),
    holdDurationVal:  () => document.getElementById('holdDurationVal'),
    sentencePause:    () => document.getElementById('sentencePause'),
    sentencePauseVal: () => document.getElementById('sentencePauseVal'),
    geminiKey:        () => document.getElementById('geminiKey'),
  };

  let wordTiles = [];

  function setStatus(state, text) {
    const pill = els.statusPill();
    pill.className = 'status-pill status-' + state;
    els.statusText().textContent = text;
  }

  function setDetectionState({ right = false, left = false, face = false }) {
    const setB = (el, on, label) => {
      if (!el) return;
      el.textContent = label;
      el.className   = 'badge ' + (on ? 'badge-on' : 'badge-off');
    };
    setB(els.badgeRight(), right, '✋ Right');
    setB(els.badgeLeft(),  left,  '🤚 Left');
    setB(els.badgeFace(),  face,  '😐 Face');
    const anyHand = right || left;
    const overlay = els.noHandOverlay();
    if (overlay) {
      if (anyHand) overlay.classList.add('hidden');
      else         overlay.classList.remove('hidden');
    }
  }

  function setFps(fps) {
    els.fpsBadge().textContent = fps + ' FPS';
  }

  function setPrediction(label, confidence) {
    els.predLabel().textContent = label || '—';
    const pct = Math.round((confidence || 0) * 100);
    els.predConf().textContent = pct + '%';
    const fill = els.confFill();
    fill.style.width = pct + '%';

    if (pct >= 70) fill.style.background = 'linear-gradient(90deg,#00f2fe,#4facfe)';
    else if (pct >= 45) fill.style.background = 'linear-gradient(90deg,#f59e0b,#fcd34d)';
    else fill.style.background = 'linear-gradient(90deg,#ef4444,#f87171)';
  }

  function setHoldProgress(fraction, isStable) {
    els.holdFill().style.width = Math.min(1, fraction) * 100 + '%';

    els.holdFill().style.background = isStable
      ? 'var(--neon-green)'
      : 'linear-gradient(90deg,#f59e0b,#fbbf24)';
    const lbl = document.getElementById('stabilityLabel');
    if (lbl) lbl.textContent = isStable ? 'Committing:' : 'Stability:';
  }

  const EMOTION_IDS = ['happiness','surprise','fear','anger','disgust','sad','neutral','contempt'];

  
  function _scoreEmotions(f) {
    const c = v => Math.max(0, Math.min(1, v));

    const earAvg     = (f[0] + f[1]) / 2;
    const browAvg    = (f[4] + f[5]) / 2;
    const browDist   = f[6];
    const cornerAvg  = (f[7] + f[8]) / 2;
    const cornerAsym = Math.abs(f[7] - f[8]);
    const browAsym   = Math.abs(f[4] - f[5]);

    const s = {

      happiness: c(
        (cornerAvg > 0 ? cornerAvg / 0.08 : 0) * 0.65 +
        Math.max(0, (earAvg - 0.18) / 0.2) * 0.2 +
        Math.max(0, browAvg / 0.1) * 0.15
      ),

      surprise: c(
        Math.max(0, browAvg / 0.12) * 0.38 +
        Math.max(0, (earAvg - 0.22) / 0.18) * 0.32 +
        Math.min(1, f[2] / 0.35) * 0.3
      ),

      fear: c(
        Math.max(0, browAvg / 0.10) * 0.25 +
        Math.max(0, (0.48 - browDist) / 0.25) * 0.25 +
        Math.max(0, (earAvg - 0.22) / 0.15) * 0.25 +
        Math.min(1, f[2] / 0.28) * 0.25
      ),

      anger: c(
        Math.max(0, (0.48 - browDist) / 0.30) * 0.42 +
        Math.max(0, (0.26 - earAvg) / 0.12) * 0.33 +
        Math.max(0, (0.06 - f[2]) / 0.08) * 0.25
      ),

      disgust: c(
        Math.max(0, (0.46 - browDist) / 0.28) * 0.32 +
        (cornerAsym / 0.07) * 0.38 +
        Math.max(0, (0.07 - f[2]) / 0.09) * 0.3
      ),

      sad: c(
        (cornerAvg < 0 ? (-cornerAvg) / 0.07 : 0) * 0.50 +
        Math.max(0, (0.26 - earAvg) / 0.10) * 0.30 +
        Math.max(0, browAvg / 0.10) * 0.20
      ),

      contempt: c(
        (cornerAsym / 0.055) * 0.65 +
        (browAsym / 0.055) * 0.35
      ),
    };

    const maxOther = Math.max(...Object.values(s));
    s.neutral = c(1 - maxOther * 1.8);

    return s;
  }

  function setExpressionState(faceFeats) {
    const reset = () => EMOTION_IDS.forEach(id => {
      const bar = document.getElementById('emo-' + id);
      const pct = document.getElementById('emo-' + id + '-pct');
      const row = bar && bar.closest('.emo-row');
      if (bar) bar.style.width = '0%';
      if (pct) pct.textContent = '—';
      if (row) { row.classList.remove('dominant','dim'); }
    });

    if (!faceFeats) { reset(); return; }

    const scores  = _scoreEmotions(faceFeats);
    let domEmo    = 'neutral';
    let domScore  = 0;
    for (const [id, sc] of Object.entries(scores)) {
      if (sc > domScore) { domScore = sc; domEmo = id; }
    }

    for (const [id, sc] of Object.entries(scores)) {
      const pct = Math.round(sc * 100);
      const bar = document.getElementById('emo-' + id);
      const lbl = document.getElementById('emo-' + id + '-pct');
      const row = bar && bar.closest('.emo-row');
      if (bar) bar.style.width = pct + '%';
      if (lbl) lbl.textContent = pct + '%';
      if (row) {
        row.classList.toggle('dominant', id === domEmo);
        row.classList.toggle('dim', id !== domEmo);
      }
    }
  }

  function _ensureBufferReal() {
    const buf = els.wordBuffer();
    const ph = buf.querySelector('.buffer-placeholder');
    if (ph) ph.remove();
  }

  function addWordTile(word) {
    _ensureBufferReal();
    const buf = els.wordBuffer();
    const tile = document.createElement('div');
    tile.className = 'word-tile';
    tile.textContent = word;
    tile.title = 'Click to remove';
    buf.appendChild(tile);
    wordTiles.push({ word, el: tile });

    els.wordCount().textContent = wordTiles.length + ' word' + (wordTiles.length !== 1 ? 's' : '');
    return tile;
  }

  function removeLastWordTile() {
    if (wordTiles.length === 0) return false;
    const last = wordTiles.pop();
    last.el.classList.add('deleting');
    setTimeout(() => last.el.remove(), 200);
    els.wordCount().textContent = wordTiles.length + ' word' + (wordTiles.length !== 1 ? 's' : '');
    return last.word;
  }

  function clearWordBuffer() {
    const buf = els.wordBuffer();
    wordTiles.forEach(({ el }) => el.remove());
    wordTiles = [];
    els.wordCount().textContent = '0 words';
    buf.innerHTML = `<div class="buffer-placeholder">
      <span class="placeholder-icon">👋</span>
      <p>Recognized signs will appear here as you sign…</p>
    </div>`;
  }

  function getWords() {
    return wordTiles.map(t => t.word);
  }

  function onTileClick(callback) {
    els.wordBuffer().addEventListener('click', (e) => {
      const tile = e.target.closest('.word-tile');
      if (!tile) return;
      const idx = wordTiles.findIndex(t => t.el === tile);
      if (idx === -1) return;
      tile.classList.add('deleting');
      setTimeout(() => {
        tile.remove();
        wordTiles.splice(idx, 1);
        els.wordCount().textContent = wordTiles.length + ' word' + (wordTiles.length !== 1 ? 's' : '');
        callback(wordTiles.map(t => t.word));
      }, 200);
    });
  }

  function setSentence(text, source) {
    const el = els.sentenceText();
    el.classList.remove('placeholder-text');
    el.textContent = '';

    let i = 0;
    const interval = setInterval(() => {
      el.textContent += text[i];
      i++;
      if (i >= text.length) clearInterval(interval);
    }, 28);

    const badge = els.nlpModeBadge();
    if (source === 'gemini') {
      badge.textContent = '✨ Gemini';
      badge.className   = 'badge badge-neon';
    } else if (source === 'ai') {
      badge.textContent = '🤖 AI';
      badge.className   = 'badge badge-neon';
    } else {
      badge.textContent = '📝 Offline';
      badge.className   = 'badge badge-dim';
    }

    _addToHistory(text);
  }

  function clearSentence() {
    const el = els.sentenceText();
    el.className = 'sentence-text placeholder-text';
    el.textContent = 'Your sentence will appear here after you sign a sequence of words…';
  }

  function getCurrentSentence() {
    const el = els.sentenceText();
    if (el.classList.contains('placeholder-text')) return '';
    return el.textContent;
  }

  function _addToHistory(text) {
    const list = els.historyList();
    const empty = list.querySelector('.history-empty');
    if (empty) empty.remove();

    const li = document.createElement('li');
    li.className = 'history-item';
    li.textContent = text;
    li.title = 'Click to restore';
    li.addEventListener('click', () => {
      const el = els.sentenceText();
      el.classList.remove('placeholder-text');
      el.textContent = text;
    });
    list.prepend(li);

    const items = list.querySelectorAll('.history-item');
    if (items.length > 8) items[items.length - 1].remove();
  }

  function showToast(message, type = 'info', duration = 3000) {
    const container = els.toastContainer();
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
      toast.style.animation = 'toast-out 0.3s ease forwards';
      setTimeout(() => toast.remove(), 300);
    }, duration);
  }

  function openTraining() {
    els.trainingOverlay().classList.remove('hidden');
  }
  function closeTraining() {
    els.trainingOverlay().classList.add('hidden');
  }

  function setSampleProgress(current, total) {
    const pct = Math.min(1, current / total);
    els.sampleCount().textContent = `${current} / ${total} samples`;
    els.sampleFill().style.width = (pct * 100) + '%';
    if (pct >= 1) {
      els.sampleStatus().textContent = '✓ Ready to save';
      els.saveSignBtn().disabled = false;
    } else {
      els.sampleStatus().textContent = 'Hold & capture…';
      els.saveSignBtn().disabled = true;
    }
  }

  function resetSampleProgress() {
    els.sampleCount().textContent = '0 / 30 samples';
    els.sampleFill().style.width = '0%';
    els.sampleStatus().textContent = 'Ready';
    els.saveSignBtn().disabled = true;
  }

  function setCaptureEnabled(enabled) {
    els.captureBtn().disabled = !enabled;
  }

  function showCountdown(n) {
    const cd = els.trainCountdown();
    if (n === null) {
      cd.classList.add('hidden');
      return;
    }
    cd.classList.remove('hidden');
    cd.textContent = n;
  }

  function updateTrainedList(labelCounts, onDelete, isDynamicFn) {
    const list = els.trainedList();
    const count = Object.keys(labelCounts).length;
    els.trainedCount().textContent = count;

    if (count === 0) {
      list.innerHTML = '<p class="trained-empty">No signs trained yet. Add your first one above!</p>';
      return;
    }

    list.innerHTML = '';
    for (const [label, n] of Object.entries(labelCounts)) {
      const isDyn = isDynamicFn && isDynamicFn(label);
      const chip = document.createElement('div');
      chip.className = 'trained-chip';
      chip.innerHTML =
        `${isDyn ? '🏃 ' : ''}${label} <span style="opacity:0.5;font-size:0.7em">(${n})</span> ` +
        `<span class="trained-chip-del" data-label="${label}" title="Delete">✕</span>`;
      chip.querySelector('.trained-chip-del').addEventListener('click', (e) => {
        e.stopPropagation();
        onDelete(label);
      });
      list.appendChild(chip);
    }
  }

  function openSettings() {
    els.settingsOverlay().classList.remove('hidden');
  }
  function closeSettings() {
    els.settingsOverlay().classList.add('hidden');
  }

  function getSettings() {
    return {
      confThreshold:  parseFloat(els.confThreshold().value),
      holdDuration:   parseFloat(els.holdDuration().value),
      sentencePause:  parseFloat(els.sentencePause().value),
      geminiKey:      els.geminiKey().value.trim(),
    };
  }

  function loadSettings(settings) {
    if (!settings) return;
    if (settings.confThreshold !== undefined) {
      els.confThreshold().value = settings.confThreshold;
      els.confThresholdVal().textContent = Math.round(settings.confThreshold * 100) + '%';
    }
    if (settings.holdDuration !== undefined) {
      els.holdDuration().value = settings.holdDuration;
      els.holdDurationVal().textContent = settings.holdDuration.toFixed(1) + 's';
    }
    if (settings.sentencePause !== undefined) {
      els.sentencePause().value = settings.sentencePause;
      els.sentencePauseVal().textContent = settings.sentencePause.toFixed(1) + 's';
    }
    if (settings.geminiKey) {
      els.geminiKey().value = settings.geminiKey;
    }
  }

  function bindSliders() {
    els.confThreshold().addEventListener('input', () => {
      els.confThresholdVal().textContent = Math.round(parseFloat(els.confThreshold().value) * 100) + '%';
    });
    els.holdDuration().addEventListener('input', () => {
      els.holdDurationVal().textContent = parseFloat(els.holdDuration().value).toFixed(1) + 's';
    });
    els.sentencePause().addEventListener('input', () => {
      els.sentencePauseVal().textContent = parseFloat(els.sentencePause().value).toFixed(1) + 's';
    });
  }

  function toggleTheme() {
    const html = document.documentElement;
    const isLight = html.getAttribute('data-theme') === 'light';
    if (isLight) {
      html.removeAttribute('data-theme');
      localStorage.setItem('signsense-theme', 'dark');
    } else {
      html.setAttribute('data-theme', 'light');
      localStorage.setItem('signsense-theme', 'light');
    }
  }

  function bindThemeToggle() {
    const btn = document.getElementById('themeToggleBtn');
    if (btn) btn.addEventListener('click', toggleTheme);
  }

  return {
    setStatus, setDetectionState, setFps,
    setPrediction, setHoldProgress, setExpressionState,
    addWordTile, removeLastWordTile, clearWordBuffer, getWords, onTileClick,
    setSentence, clearSentence, getCurrentSentence,
    showToast,
    openTraining, closeTraining,
    setSampleProgress, resetSampleProgress, setCaptureEnabled, showCountdown, updateTrainedList,
    openSettings, closeSettings, getSettings, loadSettings, bindSliders,
    toggleTheme, bindThemeToggle,
  };
})();
