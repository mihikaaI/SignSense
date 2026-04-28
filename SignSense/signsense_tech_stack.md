# SignSense — Complete Technical Stack

## Architecture Overview

```
Webcam → MediaPipe → 136-float Feature Vector → KNN Classifier → NLP Engine → UI
           ↕                                          ↕
        FaceMesh                              localStorage
```

Entirely **serverless** — runs in the browser with no backend. Works over `file://` or any static host.

---

## 1. Computer Vision — MediaPipe (Google)

### MediaPipe Hands
- **CDN**: `@mediapipe/hands` (legacy bundle, works over `file://`)
- **Model complexity**: 1 (full accuracy)
- **Config**: `maxNumHands: 2`, `minDetectionConfidence: 0.6`, `minTrackingConfidence: 0.5`
- **Output**: 21 3D landmarks (x, y, z) per hand × up to 2 hands = **42 landmarks max**
- **Handedness**: MediaPipe labels each detected hand as `Left` or `Right`

### MediaPipe FaceMesh
- **CDN**: `@mediapipe/face_mesh`
- **Config**: `maxNumFaces: 1`, `refineLandmarks: false`
- **Output**: 468 3D facial landmarks
- **Used**: 10 derived expression features (not raw landmarks)

### MediaPipe Camera Utils
- **CDN**: `@mediapipe/camera_utils`
- **Role**: `Camera` class drives the webcam loop, feeds frames to Hands + FaceMesh simultaneously

### MediaPipe Drawing Utils
- **CDN**: `@mediapipe/drawing_utils`
- **Role**: `HAND_CONNECTIONS` constant used to draw the skeleton overlay on canvas

---

## 2. The 136-Float Feature Vector

Every frame produces one fixed-length vector fed to the classifier:

| Slice | Floats | Source | Content |
|-------|--------|--------|---------|
| `[0..62]` | 63 | Right hand | 21 landmarks × (x,y,z), normalised wrist-relative, scaled by wrist-MCP distance |
| `[63..125]` | 63 | Left hand | Same normalisation, zeroed if hand absent |
| `[126..135]` | 10 | FaceMesh | Derived expression features (see below) |

**Normalisation** (`mediapipe.js → normalizeLandmarks`):
- Origin shifted to wrist (landmark 0)
- All coordinates divided by distance from wrist to middle-MCP (landmark 9)
- Makes vector invariant to hand size and camera distance

**10 Face Expression Features** (`mediapipe.js → computeFaceFeatures`):

| Index | Feature | Landmarks used |
|-------|---------|---------------|
| 0 | Left eye EAR (Eye Aspect Ratio) | 159, 145, 33, 133 |
| 1 | Right eye EAR | 386, 374, 362, 263 |
| 2 | Mouth Aspect Ratio (MAR) | 13, 14, 78, 308 |
| 3 | Mouth width normalised | 78, 308, relative to face width |
| 4 | Left brow raise | 70 vs 159 (vertical offset) |
| 5 | Right brow raise | 300 vs 386 |
| 6 | Inner brow distance | 107, 336 (normalised) |
| 7 | Left mouth corner offset | 61 vs mouth centre |
| 8 | Right mouth corner offset | 291 vs mouth centre |
| 9 | Head tilt | 234, 454 (ear points) |

---

## 3. Machine Learning — TensorFlow.js + KNN Classifier

### TensorFlow.js
- **CDN**: `@tensorflow/tfjs@4.17.0`
- **Role**: Tensor operations, underlying math for KNN distance computation

### KNN Classifier
- **CDN**: `@tensorflow-models/knn-classifier@1.2.4`
- **Algorithm**: K-Nearest Neighbours (k=3 by default)
- **Distance metric**: L2 (Euclidean) in 136-dimensional feature space
- **Training**: Each captured frame adds one 136-float `tf.Tensor1D` to the class dataset
- **Prediction**: Returns label of the nearest class centroid + confidence score

### Model Versioning
- `MODEL_VERSION = 'v2_136'` stored in `localStorage`
- On mismatch (e.g. future vector size change), old data is auto-cleared with a user toast

### Persistence
- **Storage**: `localStorage` (browser)
- KNN dataset serialised to JSON: `{className: {values: Float32Array, shape: [136]}}`
- Keys: `signsense_knn_model`, `signsense_labels`, `signsense_dynamic_labels`, `signsense_model_version`

---

## 4. Recognition Modes

### Static Signs (default)
- **Mechanism**: Stability detection — rolling buffer of last 10 hand vectors
- **Stability metric**: Average absolute difference per feature per frame
- **Threshold**: `0.06` (hands must be nearly motionless)
- **Commit**: Sign committed after `holdDuration` seconds of stable, consistent prediction
- **Bar**: Yellow (stabilising) → Green (committing)

### Dynamic Signs (motion-based)
- **Triggered by**: Signs marked as 🏃 in training
- **Mechanism**: Frame voting — last 20 frames, 65% must predict the same label
- **No stability required** — captures signs mid-motion
- **Use for**: HELLO (wave), COME, GO, YES (nod), NO (head shake)

---

## 5. NLP Engine — 3-Tier AI System

### Tier 1: Gemini 2.0 Flash (optional, user API key)
- **Endpoint**: `generativelanguage.googleapis.com`
- **Model**: `gemini-2.0-flash`
- **Temperature**: 0.2 (deterministic)
- **Badge**: ✨ Gemini

### Tier 2: Pollinations.ai (free, always on, no key)
- **Endpoint**: `https://text.pollinations.ai/`
- **Model**: `openai` (GPT-4o-mini under the hood)
- **No API key required**
- **Badge**: 🤖 AI

### Tier 3: Smart Formatter (offline fallback)
- **Pronoun map**: I/YOU/HE/SHE/WE/THEY etc. → correct grammatical case
- **Lowercase set**: articles, conjunctions, prepositions stay lowercase
- **Title case**: everything else
- **Always produces clean output — never gibberish**
- **Badge**: 📝 Offline

---

## 6. Face Expression Panel — 8 Ekman Emotions

Derived from the 10 face features in real-time using rule-based scoring:

| Emotion | Colour | Primary signals |
|---------|--------|----------------|
| 😊 Happy | Yellow | Mouth corners UP |
| 😲 Surprise | Cyan | Raised brows + wide eyes + open mouth |
| 😨 Fear | Indigo | Raised + furrowed brows + wide eyes |
| 😠 Anger | Red | Furrowed brows + squinted eyes + tight mouth |
| 🤢 Disgust | Green | Partial furrow + corner asymmetry |
| 😢 Sad | Blue | Mouth corners DOWN + heavy eyes |
| 😑 Neutral | Gray | Inverse of all other scores |
| 😒 Contempt | Orange | Asymmetric mouth corner + brow asymmetry |

Dominant emotion gets full opacity; others dim to 35%.

---

## 7. Frontend Stack

### Core
- **HTML5** — Semantic structure
- **Vanilla CSS** — Custom design system (CSS variables, glassmorphism, animations)
- **Vanilla JavaScript (ES2020)** — All logic, no framework

### Fonts (Google Fonts CDN)
- **Inter** (300–800 weight) — UI text
- **JetBrains Mono** — Numbers, FPS, percentages

### Design System
- Dark mode with glassmorphism panels (`backdrop-filter: blur`)
- CSS variables: `--neon-cyan (#00f2fe)`, `--neon-purple (#a855f7)`, `--neon-green`
- Smooth transitions at 200–300ms
- Canvas overlay for skeleton rendering (cyan = right hand, purple = left hand)

---

## 8. File Structure

| File | Role |
|------|------|
| `index.html` | UI structure, CDN imports |
| `styles.css` | Full design system |
| `mediapipe.js` | Webcam → 136-float vector pipeline |
| `classifier.js` | KNN wrapper, persistence, dynamic label tracking |
| `nlp.js` | 3-tier sentence builder |
| `ui.js` | All DOM manipulation, expression scoring, training UI |
| `app.js` | Orchestrator — boots, routes frames, manages modes |

---

## 9. Browser APIs Used

| API | Used for |
|-----|---------|
| `getUserMedia` | Webcam access |
| `localStorage` | Model persistence |
| `Canvas 2D` | Skeleton overlay rendering |
| `fetch` | Pollinations.ai + Gemini API calls |
| `SpeechSynthesisUtterance` | Text-to-speech |
| `navigator.clipboard` | Copy sentence |
| `requestAnimationFrame` (via Camera util) | Frame loop |

---

## 10. Key Design Decisions

| Decision | Reason |
|----------|--------|
| KNN over neural net | No server needed, user-trainable in browser |
| 136-float vector | Enough expressiveness for two hands + face grammar |
| Stability detection | Better than fixed hold-timer for two-handed signs |
| Voting for dynamic signs | Can't use stability on motion signs |
| Pollinations.ai as free AI | No API key friction for users |
| Wrist-relative normalisation | Invariant to camera distance and hand size |
| localStorage for model | Works completely offline after first load |
| CDN scripts, no bundler | Works over `file://` without a build step |
