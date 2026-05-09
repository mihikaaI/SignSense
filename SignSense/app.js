(() => {

  const SETTINGS_KEY = 'signsense_settings';

  let settings = {
    confThreshold: 0.70,
    holdDuration:  1.5,
    sentencePause: 3.0,
    geminiKey:     '',
  };

  let trainingMode      = false;
  let trainSamples      = 0;
  const TRAIN_TARGET    = 30;
  let isCapturing       = false;
  let captureInterval   = null;
  let trainLandmarks    = null;

  let lastCommitTime    = Date.now();
  let sentenceTimer     = null;
  let modelReady        = false;

  const VOTE_WINDOW    = 20;
  const VOTE_THRESHOLD = 0.65;
  let voteBuffer = [];

  async function boot() {
    UI.setStatus('loading', 'Loading AI…');

    try {
      const saved = localStorage.getItem(SETTINGS_KEY);
      if (saved) { Object.assign(settings, JSON.parse(saved)); }
    } catch(e) {}
    UI.loadSettings(settings);
    UI.bindSliders();
    UI.bindThemeToggle();

    try {
      const labels = await SignClassifier.init();
      const counts = SignClassifier.getExampleCounts();
      UI.updateTrainedList(counts, deleteSign);
      if (labels.length > 0) {
        UI.showToast(`✅ Loaded ${labels.length} trained sign${labels.length > 1 ? 's' : ''} from memory.`, 'success');
      }
    } catch(e) {
      UI.showToast('⚠️ Could not load TensorFlow.js. Check your internet connection.', 'error', 6000);
      UI.setStatus('error', 'TF.js failed');
      return;
    }

    const video  = document.getElementById('webcam');
    const canvas = document.getElementById('overlay');
    try {
      HandTracker.init(video, canvas, onMainFrame);
      modelReady = true;
      UI.setStatus('ready', 'Ready');
      UI.showToast('🤟 SignSense ready! Train signs or start signing.', 'info');
    } catch(e) {
      UI.setStatus('error', 'Camera error');
      UI.showToast('Camera could not start: ' + e.message, 'error', 6000);
    }

    bindButtons();
  }

  const STABILITY_WINDOW    = 10;
  const STABILITY_THRESHOLD = 0.06;
  let recentHandVecs = [];
  let stableLabel    = null;
  let stableStart    = null;

  
  function computeStability() {
    if (recentHandVecs.length < 2) return Infinity;
    let total = 0;
    for (let i = 1; i < recentHandVecs.length; i++) {
      const a = recentHandVecs[i - 1];
      const b = recentHandVecs[i];
      for (let j = 0; j < a.length; j++) total += Math.abs(a[j] - b[j]);
    }
    return total / ((recentHandVecs.length - 1) * recentHandVecs[0].length);
  }

  async function onMainFrame({ landmarks, fps, rightHand, leftHand, face }) {
    UI.setFps(fps);
    UI.setDetectionState({ right: rightHand, left: leftHand, face });

    const faceFeats = landmarks ? landmarks.slice(126, 136) : null;
    UI.setExpressionState(face ? faceFeats : null);

    if (!landmarks || !modelReady || trainingMode) {
      UI.setPrediction(null, 0);
      UI.setHoldProgress(0, false);
      recentHandVecs = [];
      stableLabel    = null;
      stableStart    = null;
      return;
    }

    recentHandVecs.push(landmarks.slice(0, 126));
    if (recentHandVecs.length > STABILITY_WINDOW) recentHandVecs.shift();

    const result = await SignClassifier.predict(landmarks, settings.confThreshold);

    if (!result) {
      UI.setPrediction('—', 0);
      UI.setHoldProgress(0, false);
      stableLabel = null;
      stableStart = null;
      return;
    }

    UI.setPrediction(result.label, result.confidence);

    const now = Date.now();

    if (SignClassifier.isDynamic(result.label)) {

      voteBuffer.push(result.label);
      if (voteBuffer.length > VOTE_WINDOW) voteBuffer.shift();

      const votes = {};
      for (const v of voteBuffer) votes[v] = (votes[v] || 0) + 1;
      const [topLabel, topCount] = Object.entries(votes).sort((a,b) => b[1]-a[1])[0];
      const fraction = topCount / voteBuffer.length;

      UI.setHoldProgress(fraction / VOTE_THRESHOLD, fraction >= VOTE_THRESHOLD);

      if (voteBuffer.length >= VOTE_WINDOW && fraction >= VOTE_THRESHOLD && topLabel === result.label) {
        const words = UI.getWords();
        const last  = words[words.length - 1];
        if (last !== topLabel || (now - lastCommitTime) > 1500) {
          UI.addWordTile(topLabel);
          lastCommitTime = now;
          voteBuffer = [];
          recentHandVecs = [];
          UI.setHoldProgress(0, false);
          scheduleSentenceBuild();
        } else {
          voteBuffer = [];
        }
      }
    } else {

      voteBuffer = [];
      const stability = computeStability();
      const isStable  = stability < STABILITY_THRESHOLD;

      if (result.label !== stableLabel) {
        stableLabel = result.label;
        stableStart = null;
      }

      if (isStable && stableLabel) {
        if (!stableStart) stableStart = now;
        const heldMs     = now - stableStart;
        const holdTarget = settings.holdDuration * 1000;
        UI.setHoldProgress(heldMs / holdTarget, true);

        if (heldMs >= holdTarget) {
          const words = UI.getWords();
          const last  = words[words.length - 1];
          if (last !== result.label || (now - lastCommitTime) > holdTarget * 2) {
            UI.addWordTile(result.label);
            lastCommitTime = now;
            scheduleSentenceBuild();
          }
          stableLabel = null;
          stableStart = null;
          recentHandVecs = [];
          UI.setHoldProgress(0, false);
        }
      } else {
        const stabilityScore = Math.max(0, 1 - stability / STABILITY_THRESHOLD);
        UI.setHoldProgress(stabilityScore * 0.5, false);
        if (!isStable) stableStart = null;
      }
    }
  }

  function scheduleSentenceBuild() {
    if (sentenceTimer) clearTimeout(sentenceTimer);
    sentenceTimer = setTimeout(() => {
      const words = UI.getWords();
      if (words.length > 0) buildSentenceNow(words);
    }, settings.sentencePause * 1000);
  }

  async function buildSentenceNow(words) {
    if (!words || words.length === 0) {
      UI.showToast('Add some signs first!', 'info');
      return;
    }
    UI.setStatus('loading', 'Building…');
    try {
      const { sentence, source } = await NLPEngine.buildSentence(words, settings.geminiKey);
      UI.setSentence(sentence, source);
      UI.setStatus('ready', 'Ready');
    } catch(e) {
      UI.showToast('NLP error: ' + e.message, 'error');
      UI.setStatus('ready', 'Ready');
    }
  }

  let trainCamera = null;

  async function openTraining() {
    trainingMode = true;
    UI.openTraining();
    UI.resetSampleProgress();
    trainSamples = 0;

    const video  = document.getElementById('trainWebcam');
    const canvas = document.getElementById('trainOverlay');
    const ctx    = canvas.getContext('2d');

    let trainFaceFeatures = new Float32Array(10);
    window._trainFaceMesh = new FaceMesh({
      locateFile: (f) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${f}`,
    });
    window._trainFaceMesh.setOptions({
      maxNumFaces: 1, refineLandmarks: false,
      minDetectionConfidence: 0.5, minTrackingConfidence: 0.5,
    });
    window._trainFaceMesh.onResults((results) => {
      if (results.multiFaceLandmarks?.length > 0)
        trainFaceFeatures = HandTracker.computeFaceFeatures(results.multiFaceLandmarks[0]);
      else
        trainFaceFeatures = new Float32Array(10);
    });

    window._trainHands = new Hands({
      locateFile: (f) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${f}`,
    });
    window._trainHands.setOptions({
      maxNumHands: 2, modelComplexity: 1,
      minDetectionConfidence: 0.6, minTrackingConfidence: 0.5,
    });

    window._trainHands.onResults((results) => {
      const W = canvas.width  = video.videoWidth  || 640;
      const H = canvas.height = video.videoHeight || 480;
      ctx.clearRect(0, 0, W, H);

      let leftLm  = null;
      let rightLm = null;

      if (results.multiHandLandmarks?.length > 0) {
        results.multiHandLandmarks.forEach((lm, i) => {
          const label = results.multiHandedness?.[i]?.label ?? 'Left';

          const ptColor = label === 'Left' ? '#00f2fe' : '#a855f7';
          const cnColor = label === 'Left' ? 'rgba(0,242,254,0.4)' : 'rgba(168,85,247,0.4)';
          if (window.HAND_CONNECTIONS) {
            ctx.strokeStyle = cnColor; ctx.lineWidth = 2;
            for (const [a, b] of HAND_CONNECTIONS) {
              ctx.beginPath();
              ctx.moveTo(lm[a].x * W, lm[a].y * H);
              ctx.lineTo(lm[b].x * W, lm[b].y * H);
              ctx.stroke();
            }
          }
          for (const pt of lm) {
            ctx.beginPath();
            ctx.arc(pt.x * W, pt.y * H, 4, 0, Math.PI * 2);
            ctx.fillStyle = ptColor; ctx.shadowColor = ptColor; ctx.shadowBlur = 8;
            ctx.fill(); ctx.shadowBlur = 0;
          }
          if (label === 'Left')  leftLm  = lm;
          else                   rightLm = lm;
        });

        trainLandmarks = HandTracker.combineFeatures(leftLm, rightLm, trainFaceFeatures);
        UI.setCaptureEnabled(!!document.getElementById('signLabel').value.trim());
      } else {
        trainLandmarks = null;
        UI.setCaptureEnabled(false);
      }
    });

    trainCamera = new Camera(video, {
      onFrame: async () => {
        if (window._trainHands)    await window._trainHands.send({ image: video });
        if (window._trainFaceMesh) await window._trainFaceMesh.send({ image: video });
      },
      width: 640, height: 480,
    });
    trainCamera.start();

    document.getElementById('signLabel').addEventListener('input', () => {
      const hasLabel = document.getElementById('signLabel').value.trim().length > 0;
      UI.setCaptureEnabled(hasLabel && !!trainLandmarks);
    });
  }

  function closeTraining() {
    trainingMode = false;
    if (trainCamera) { trainCamera.stop(); trainCamera = null; }
    if (window._trainFaceMesh) { window._trainFaceMesh = null; }
    if (captureInterval) { clearInterval(captureInterval); captureInterval = null; }
    isCapturing = false;
    _setCaptureBtn(false);
    trainSamples = 0;
    UI.closeTraining();
    document.getElementById('signLabel').value = '';
    if (document.getElementById('dynamicToggle')) document.getElementById('dynamicToggle').checked = false;
    UI.resetSampleProgress();
    UI.updateTrainedList(SignClassifier.getExampleCounts(), deleteSign, SignClassifier.isDynamic);
  }

  function _setCaptureBtn(active) {
    const btn = document.getElementById('captureBtn');
    if (!btn) return;
    btn.textContent = active ? '⏹ Stop Capture' : '▶ Start Capture';
    btn.className   = active ? 'btn btn-danger' : 'btn btn-primary';
  }

  function toggleCapture() {
    if (isCapturing) stopCapture();
    else startCapture();
  }

  function startCapture() {
    if (isCapturing) return;
    const label = document.getElementById('signLabel').value.trim().toUpperCase();
    if (!label) { UI.showToast('Please enter a sign label first!', 'error'); return; }

    isCapturing = true;
    _setCaptureBtn(true);
    captureInterval = setInterval(() => {
      if (!trainLandmarks) return;
      SignClassifier.addExample(trainLandmarks, label);
      trainSamples++;
      UI.setSampleProgress(trainSamples, TRAIN_TARGET);
      if (trainSamples >= TRAIN_TARGET) {
        stopCapture();
        UI.showToast('✅ 30 samples captured! Click Save Sign.', 'success');
      }
    }, 80);
  }

  function stopCapture() {
    if (!isCapturing) return;
    isCapturing = false;
    _setCaptureBtn(false);
    if (captureInterval) { clearInterval(captureInterval); captureInterval = null; }
  }

  async function saveCurrentSign() {
    const ok = await SignClassifier.save();
    if (ok === 'quota') {
      UI.showToast('⚠️ Storage full! Export your model and clear old data.', 'error', 5000);
      return;
    }
    if (ok) {
      const label   = document.getElementById('signLabel').value.trim().toUpperCase();
      const isDyn   = document.getElementById('dynamicToggle')?.checked ?? false;
      if (label) SignClassifier.markDynamic(label, isDyn);
      UI.showToast(`💾 Sign saved${isDyn ? ' (Dynamic 🏃)' : ''}!`, 'success');
      UI.updateTrainedList(SignClassifier.getExampleCounts(), deleteSign, SignClassifier.isDynamic);
      trainSamples = 0;
      UI.resetSampleProgress();
      document.getElementById('signLabel').value = '';
      if (document.getElementById('dynamicToggle')) document.getElementById('dynamicToggle').checked = false;
    } else {
      UI.showToast('Nothing to save yet.', 'error');
    }
  }

  async function deleteSign(label) {
    await SignClassifier.removeClass(label);
    UI.updateTrainedList(SignClassifier.getExampleCounts(), deleteSign);
    UI.showToast(`Deleted sign: ${label}`, 'info');
  }

  function saveSettings() {
    const s = UI.getSettings();
    Object.assign(settings, s);
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
    UI.closeSettings();
    UI.showToast('Settings saved!', 'success');
  }

  function bindButtons() {

    UI.onTileClick(() => {});

    document.getElementById('settingsBtn').addEventListener('click', UI.openSettings);
    document.getElementById('closeSettingsBtn').addEventListener('click', UI.closeSettings);
    document.getElementById('saveSettingsBtn').addEventListener('click', saveSettings);
    document.getElementById('clearModelBtn').addEventListener('click', async () => {
      if (confirm('Reset ALL trained signs? This cannot be undone.')) {
        await SignClassifier.reset();
        UI.updateTrainedList({}, deleteSign);
        UI.showToast('Model reset.', 'info');
        UI.closeSettings();
      }
    });

    document.getElementById('exportModelBtn').addEventListener('click', () => {
      const ok = SignClassifier.exportModel();
      if (ok) UI.showToast('📥 Model exported!', 'success');
      else    UI.showToast('No model to export.', 'info');
    });

    const importInput = document.getElementById('importModelInput');
    document.getElementById('importModelBtn').addEventListener('click', () => {
      importInput.click();
    });
    importInput.addEventListener('change', async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      try {
        const text   = await file.text();
        const labels = await SignClassifier.importModel(text);
        UI.updateTrainedList(SignClassifier.getExampleCounts(), deleteSign, SignClassifier.isDynamic);
        UI.showToast(`📤 Imported ${labels.length} sign${labels.length !== 1 ? 's' : ''}!`, 'success');
        UI.closeSettings();
      } catch (err) {
        UI.showToast('Import failed: ' + err.message, 'error');
      }
      importInput.value = '';
    });
    document.getElementById('settingsOverlay').addEventListener('click', (e) => {
      if (e.target === e.currentTarget) UI.closeSettings();
    });

    document.getElementById('trainBtn').addEventListener('click', openTraining);
    document.getElementById('clearBtn').addEventListener('click', () => {
      UI.clearWordBuffer();
      UI.clearSentence();
      if (sentenceTimer) clearTimeout(sentenceTimer);
    });

    document.getElementById('undoBtn').addEventListener('click', UI.removeLastWordTile);
    document.getElementById('buildSentenceBtn').addEventListener('click', () => {
      buildSentenceNow(UI.getWords());
    });

    document.getElementById('copyBtn').addEventListener('click', () => {
      const text = UI.getCurrentSentence();
      if (!text) { UI.showToast('Nothing to copy.', 'info'); return; }
      navigator.clipboard.writeText(text).then(
        () => UI.showToast('Copied to clipboard!', 'success'),
        () => UI.showToast('Copy failed.', 'error')
      );
    });
    document.getElementById('speakBtn').addEventListener('click', () => {
      const text = UI.getCurrentSentence();
      if (!text) { UI.showToast('Nothing to speak.', 'info'); return; }
      const utt = new SpeechSynthesisUtterance(text);
      window.speechSynthesis.speak(utt);
    });
    document.getElementById('clearSentenceBtn').addEventListener('click', UI.clearSentence);

    document.getElementById('closeTrainBtn').addEventListener('click', closeTraining);
    document.getElementById('trainingOverlay').addEventListener('click', (e) => {
      if (e.target === e.currentTarget) closeTraining();
    });

    const captureBtn = document.getElementById('captureBtn');
    captureBtn.addEventListener('click', toggleCapture);

    document.addEventListener('keydown', (e) => {
      if (e.code === 'Space' && trainingMode && !e.target.matches('input, textarea')) {
        e.preventDefault();
        toggleCapture();
      }
    });

    document.getElementById('saveSignBtn').addEventListener('click', saveCurrentSign);

    bindOnboarding();
  }

  function bindOnboarding() {
    const ONBOARDING_KEY = 'signsense-onboarding-done';
    if (localStorage.getItem(ONBOARDING_KEY)) return;

    const overlay = document.getElementById('onboardingOverlay');
    if (!overlay) return;
    overlay.classList.remove('hidden');

    const steps     = overlay.querySelectorAll('.onboarding-step');
    const dots      = overlay.querySelectorAll('.onboarding-dot');
    const nextBtn   = document.getElementById('onboardingNext');
    const skipBtn   = document.getElementById('onboardingSkip');
    let current = 0;

    function showStep(i) {
      steps.forEach((s, idx) => {
        s.classList.toggle('active', idx === i);
      });
      dots.forEach((d, idx) => {
        d.classList.toggle('active', idx === i);
      });
      nextBtn.textContent = i === steps.length - 1 ? 'Get Started 🚀' : 'Next →';
    }

    nextBtn.addEventListener('click', () => {
      if (current < steps.length - 1) {
        current++;
        showStep(current);
      } else {
        dismiss();
      }
    });

    skipBtn.addEventListener('click', dismiss);

    function dismiss() {
      overlay.classList.add('hidden');
      localStorage.setItem(ONBOARDING_KEY, '1');
    }

    showStep(0);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }

})();
