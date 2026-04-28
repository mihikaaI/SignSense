const SignClassifier = (() => {
  const STORAGE_KEY          = 'signsense_knn_model';
  const STORAGE_LABELS_KEY    = 'signsense_labels';
  const STORAGE_VERSION_KEY   = 'signsense_model_version';
  const STORAGE_DYNAMIC_KEY   = 'signsense_dynamic_labels';
  const MODEL_VERSION         = 'v2_136';

  let knn         = null;
  let labelList   = [];
  let dynamicLabels = new Set();
  let isReady     = false;

  
  function toTensor(landmarks) {
    return tf.tensor1d(Array.from(landmarks));
  }

  
  async function init() {
    knn = knnClassifier.create();

    const storedVersion = localStorage.getItem(STORAGE_VERSION_KEY);
    if (storedVersion && storedVersion !== MODEL_VERSION) {
      console.warn('[Classifier] Model version mismatch — clearing old data.');
      localStorage.removeItem(STORAGE_KEY);
      localStorage.removeItem(STORAGE_LABELS_KEY);
      localStorage.setItem(STORAGE_VERSION_KEY, MODEL_VERSION);
      isReady = true;
      return [];
    }

    const savedData   = localStorage.getItem(STORAGE_KEY);
    const savedLabels = localStorage.getItem(STORAGE_LABELS_KEY);

    if (savedData && savedLabels) {
      try {
        const datasetObj = JSON.parse(savedData);

        const restored = {};
        for (const [cls, arr] of Object.entries(datasetObj)) {
          restored[cls] = tf.tensor2d(arr.values, arr.shape);
        }
        knn.setClassifierDataset(restored);
        labelList = JSON.parse(savedLabels);

        const savedDyn = localStorage.getItem(STORAGE_DYNAMIC_KEY);
        if (savedDyn) dynamicLabels = new Set(JSON.parse(savedDyn));
        console.log('[Classifier] Restored', labelList.length, 'signs from localStorage.');
      } catch (e) {
        console.warn('[Classifier] Failed to restore model, starting fresh.', e);
        knn = knnClassifier.create();
        labelList = [];
      }
    }

    isReady = true;
    return labelList;
  }

  
  function addExample(landmarks, label) {
    if (!isReady) throw new Error('Classifier not initialized.');
    const t = toTensor(landmarks);
    knn.addExample(t, label);
    t.dispose();
    if (!labelList.includes(label)) labelList.push(label);
  }

  
  async function predict(landmarks, threshold = 0.65) {
    if (!isReady || knn.getNumClasses() === 0) return null;
    const t = toTensor(landmarks);
    try {
      const result = await knn.predictClass(t, Math.min(5, knn.getNumClasses()));
      t.dispose();
      const conf = result.confidences[result.label] ?? 0;
      if (conf < threshold) return null;
      return { label: result.label, confidence: conf };
    } catch (e) {
      t.dispose();
      return null;
    }
  }

  
  function save() {
    if (!isReady || knn.getNumClasses() === 0) return false;
    localStorage.setItem(STORAGE_VERSION_KEY, MODEL_VERSION);
    const dataset = knn.getClassifierDataset();
    const serialized = {};
    for (const [cls, tensor] of Object.entries(dataset)) {
      serialized[cls] = { values: Array.from(tensor.dataSync()), shape: tensor.shape };
    }
    localStorage.setItem(STORAGE_KEY, JSON.stringify(serialized));
    localStorage.setItem(STORAGE_LABELS_KEY, JSON.stringify(labelList));
    return true;
  }

  
  function markDynamic(label, isDyn = true) {
    if (isDyn) dynamicLabels.add(label);
    else dynamicLabels.delete(label);
    localStorage.setItem(STORAGE_DYNAMIC_KEY, JSON.stringify([...dynamicLabels]));
  }

  
  function isDynamic(label) { return dynamicLabels.has(label); }

  
  function reset() {
    knn.clearAllClasses();
    labelList = [];
    dynamicLabels = new Set();
    localStorage.removeItem(STORAGE_KEY);
    localStorage.removeItem(STORAGE_LABELS_KEY);
    localStorage.removeItem(STORAGE_DYNAMIC_KEY);
    localStorage.removeItem(STORAGE_VERSION_KEY);
  }

  
  function removeClass(label) {
    try { knn.clearClass(label); } catch(e) {}
    labelList = labelList.filter(l => l !== label);
    save();
  }

  
  function getExampleCounts() {
    if (!isReady || knn.getNumClasses() === 0) return {};
    const dataset = knn.getClassifierDataset();
    const counts = {};
    for (const [cls, t] of Object.entries(dataset)) {
      counts[cls] = t.shape[0];
    }
    return counts;
  }

  function getLabels() { return [...labelList]; }
  function getNumClasses() { return knn ? knn.getNumClasses() : 0; }

  return { init, addExample, predict, save, reset, removeClass, getLabels, getExampleCounts, getNumClasses, markDynamic, isDynamic };
})();
