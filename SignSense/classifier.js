const SignClassifier = (() => {
  const DB_NAME               = 'signsense_db';
  const DB_VERSION            = 1;
  const DB_STORE              = 'model';
  const DB_MODEL_KEY          = 'knn_model';

  const LS_KEY                = 'signsense_knn_model';
  const LS_LABELS_KEY         = 'signsense_labels';
  const LS_VERSION_KEY        = 'signsense_model_version';
  const LS_DYNAMIC_KEY        = 'signsense_dynamic_labels';

  const MODEL_VERSION         = 'v2_136';

  let knn           = null;
  let labelList     = [];
  let dynamicLabels = new Set();
  let isReady       = false;
  let db            = null;

  function openDB() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const d = req.result;
        if (!d.objectStoreNames.contains(DB_STORE)) {
          d.createObjectStore(DB_STORE);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror   = () => reject(req.error);
    });
  }

  function idbGet(key) {
    return new Promise((resolve, reject) => {
      const tx    = db.transaction(DB_STORE, 'readonly');
      const store = tx.objectStore(DB_STORE);
      const req   = store.get(key);
      req.onsuccess = () => resolve(req.result);
      req.onerror   = () => reject(req.error);
    });
  }

  function idbPut(key, value) {
    return new Promise((resolve, reject) => {
      const tx    = db.transaction(DB_STORE, 'readwrite');
      const store = tx.objectStore(DB_STORE);
      const req   = store.put(value, key);
      req.onsuccess = () => resolve();
      req.onerror   = () => reject(req.error);
    });
  }

  function idbDelete(key) {
    return new Promise((resolve, reject) => {
      const tx    = db.transaction(DB_STORE, 'readwrite');
      const store = tx.objectStore(DB_STORE);
      const req   = store.delete(key);
      req.onsuccess = () => resolve();
      req.onerror   = () => reject(req.error);
    });
  }

  function toTensor(landmarks) {
    return tf.tensor1d(Array.from(landmarks));
  }

  function _serializeDataset() {
    const dataset = knn.getClassifierDataset();
    const serialized = {};
    for (const [cls, tensor] of Object.entries(dataset)) {
      serialized[cls] = { values: Array.from(tensor.dataSync()), shape: tensor.shape };
    }
    return serialized;
  }

  function _restoreDataset(datasetObj) {
    const restored = {};
    for (const [cls, arr] of Object.entries(datasetObj)) {
      restored[cls] = tf.tensor2d(arr.values, arr.shape);
    }
    knn.setClassifierDataset(restored);
  }

  async function init() {
    knn = knnClassifier.create();

    try {
      db = await openDB();
    } catch (e) {
      console.warn('[Classifier] IndexedDB unavailable, falling back to localStorage only.', e);
    }

    let loaded = false;
    if (db) {
      try {
        const model = await idbGet(DB_MODEL_KEY);
        if (model && model.version === MODEL_VERSION && model.dataset && model.labels) {
          _restoreDataset(model.dataset);
          labelList     = model.labels;
          dynamicLabels = new Set(model.dynamicLabels || []);
          loaded        = true;
          console.log('[Classifier] Restored', labelList.length, 'signs from IndexedDB.');
        } else if (model && model.version !== MODEL_VERSION) {
          console.warn('[Classifier] Model version mismatch in IndexedDB — clearing.');
          await idbDelete(DB_MODEL_KEY);
        }
      } catch (e) {
        console.warn('[Classifier] Failed to load from IndexedDB:', e);
      }
    }

    if (!loaded) {
      const storedVersion = localStorage.getItem(LS_VERSION_KEY);
      if (storedVersion && storedVersion !== MODEL_VERSION) {
        console.warn('[Classifier] Model version mismatch in localStorage — clearing.');
        _clearLocalStorage();
        isReady = true;
        return [];
      }

      const savedData   = localStorage.getItem(LS_KEY);
      const savedLabels = localStorage.getItem(LS_LABELS_KEY);

      if (savedData && savedLabels) {
        try {
          const datasetObj = JSON.parse(savedData);
          _restoreDataset(datasetObj);
          labelList = JSON.parse(savedLabels);

          const savedDyn = localStorage.getItem(LS_DYNAMIC_KEY);
          if (savedDyn) dynamicLabels = new Set(JSON.parse(savedDyn));

          console.log('[Classifier] Migrated', labelList.length, 'signs from localStorage to IndexedDB.');

          if (db) {
            await _saveToIDB();
            _clearLocalStorage();
            console.log('[Classifier] localStorage data migrated and cleared.');
          }
          loaded = true;
        } catch (e) {
          console.warn('[Classifier] Failed to restore from localStorage, starting fresh.', e);
          knn = knnClassifier.create();
          labelList = [];
        }
      }
    }

    isReady = true;
    return labelList;
  }

  function _clearLocalStorage() {
    localStorage.removeItem(LS_KEY);
    localStorage.removeItem(LS_LABELS_KEY);
    localStorage.removeItem(LS_DYNAMIC_KEY);
    localStorage.removeItem(LS_VERSION_KEY);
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

  async function _saveToIDB() {
    if (!db) return false;
    try {
      await idbPut(DB_MODEL_KEY, {
        version:       MODEL_VERSION,
        dataset:       _serializeDataset(),
        labels:        labelList,
        dynamicLabels: [...dynamicLabels],
        savedAt:       new Date().toISOString(),
      });
      return true;
    } catch (e) {
      console.error('[Classifier] IndexedDB save failed:', e);
      return false;
    }
  }

  async function save() {
    if (!isReady || knn.getNumClasses() === 0) return false;

    if (db) {
      const ok = await _saveToIDB();
      if (ok) return true;
    }

    const serialized = _serializeDataset();
    try {
      localStorage.setItem(LS_VERSION_KEY, MODEL_VERSION);
      localStorage.setItem(LS_KEY, JSON.stringify(serialized));
      localStorage.setItem(LS_LABELS_KEY, JSON.stringify(labelList));
      localStorage.setItem(LS_DYNAMIC_KEY, JSON.stringify([...dynamicLabels]));
    } catch (e) {
      console.error('[Classifier] Storage quota exceeded:', e);
      return 'quota';
    }
    return true;
  }

  function markDynamic(label, isDyn = true) {
    if (isDyn) dynamicLabels.add(label);
    else dynamicLabels.delete(label);
    save();
  }

  function isDynamic(label) { return dynamicLabels.has(label); }

  async function reset() {
    knn.clearAllClasses();
    labelList = [];
    dynamicLabels = new Set();
    _clearLocalStorage();
    if (db) {
      try { await idbDelete(DB_MODEL_KEY); } catch(e) {}
    }
  }

  async function removeClass(label) {
    try { knn.clearClass(label); } catch(e) {}
    labelList = labelList.filter(l => l !== label);
    dynamicLabels.delete(label);
    await save();
  }

  function exportModel() {
    if (!isReady || knn.getNumClasses() === 0) return false;
    const data = {
      version:       MODEL_VERSION,
      dataset:       _serializeDataset(),
      labels:        labelList,
      dynamicLabels: [...dynamicLabels],
      exportedAt:    new Date().toISOString(),
    };
    const blob = new Blob([JSON.stringify(data)], { type: 'application/json' });
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement('a');
    a.href     = url;
    a.download = `signsense-model-${new Date().toISOString().slice(0,10)}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    return true;
  }

  async function importModel(jsonString) {
    const data = JSON.parse(jsonString);
    if (!data.dataset || !data.labels) {
      throw new Error('Invalid model file — missing dataset or labels.');
    }
    knn.clearAllClasses();
    _restoreDataset(data.dataset);
    labelList     = data.labels;
    dynamicLabels = new Set(data.dynamicLabels || []);
    await save();
    return labelList;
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

  return {
    init, addExample, predict, save, reset, removeClass,
    getLabels, getExampleCounts, getNumClasses,
    markDynamic, isDynamic,
    exportModel, importModel,
  };
})();
