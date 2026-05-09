# 🤟 SignSense — Real-Time Sign Language to Text Translator

> A fully browser-based, AI-powered sign language recognition and translation app. No installation required. Train it on **any sign language** — ASL, BSL, ISL, or your own custom signs.

---

## 📌 What Is This?

SignSense is a web application that uses your **webcam** to recognise sign language gestures in real time and convert them into grammatically correct English sentences using AI.

The key things that make it different from other sign language apps:

- **You train it yourself** — it works for any sign language, any user, any gesture
- **No server, no cloud, no installation** — everything runs in your browser
- **Two-handed + facial expression aware** — it sees both hands and your face simultaneously
- **AI sentence construction** — sign words get assembled into proper sentences automatically

---

## ✨ Features

| Feature | Description |
|---|---|
| 🎥 Live webcam recognition | Detects and classifies hand signs in real time |
| 🤲 Two-hand tracking | Tracks left and right hands independently with colour-coded overlays |
| 😐 Facial expression detection | Reads 8 universal emotions from your face (Happy, Sad, Angry, Fearful, Surprised, Disgusted, Neutral, Contempt) |
| 🧠 In-browser AI training | Record your own signs and train the model without any code |
| 💾 Persistent model | Your trained signs are saved in **IndexedDB** and reload automatically |
| 🏃 Dynamic sign support | Motion-based signs (like waving HELLO) work via a special voting mode |
| 🤖 AI sentence builder | Signs → proper English sentences, powered by free AI (no API key needed) |
| 🔊 Text-to-speech | Speak the translated sentence aloud |
| 📋 Copy to clipboard | One click to copy the output |
| ⌨️ Spacebar shortcut | Hands-free capture toggle during training |
| 📥 Export / 📤 Import model | Save your trained dataset as a `.json` file and reload it on any device |
| 🌙 Light / Dark theme | Toggle between dark and light mode — preference is remembered |
| 📜 Sentence history | Previous sentences are listed below the output panel |
| 🎓 Onboarding tutorial | A 3-step guided walkthrough shown the first time you open the app |

---

## 🚀 How to Run

1. Download or clone this project folder
2. Open **`index.html`** directly in **Google Chrome** or **Microsoft Edge**
3. Allow camera access when prompted
4. That's it — no server, no `npm install`, no build step needed

> ⚠️ **Tip:** Use Chrome or Edge for best performance. Firefox has limited support for some WebGL features used by TensorFlow.js.

---

## 🖥️ How to Use

### Step 1 — Train Your Signs

1. Click **✏️ Train Signs** on the camera panel
2. Type a word label (e.g. `HELLO`, `THANKS`, `YES`)
3. **For static signs** (held handshapes): leave the Dynamic toggle OFF, form your sign in front of the camera, click **▶ Start Capture**, hold the sign until 30 samples are collected, then click **💾 Save Sign**
4. **For dynamic/motion signs** (like waving): toggle **🏃 Dynamic Sign** ON, click **▶ Start Capture**, perform the full motion naturally during capture
5. Repeat for as many signs as you want
6. Press **✕** to close the training drawer

> 💡 **Tip:** You can also press **Spacebar** to start/stop capture while your hands are busy signing — you don't need to click the button.

### Step 2 — Translate in Real Time

1. Make sure the Training drawer is closed
2. Form a sign in front of the camera
3. Watch the **Stability bar** fill up:
   - 🟡 Yellow = hands are settling
   - 🟢 Green = recognised, committing in…
4. The sign word appears as a tile in the **Sign Stream** panel
5. After a pause, the tiles are automatically assembled into an English sentence

### Step 3 — Build a Sentence Manually

- Click **✨ Build Sentence** at any time to immediately convert your accumulated signs into a sentence
- Use **↩ Undo Last** to remove the most recent sign tile
- Use **🗑️ Clear** to start fresh

### Step 4 — Output

- The sentence appears in the **Sentence Output** panel
- Click **🔊 Speak** for text-to-speech
- Click **📋 Copy** to copy it to your clipboard
- Previous sentences are kept in the **History** list below

---

## ⚙️ Settings

Open **⚙️ Settings** from the top-right corner to adjust:

| Setting | Default | What it does |
|---|---|---|
| Confidence Threshold | 70% | Minimum confidence needed to register a sign |
| Hold Duration | 1.5s | How long a stable sign must be held before it commits |
| Sentence Pause | 3.0s | Idle time after last sign before auto-building the sentence |
| Gemini API Key | (blank) | Optional: use Gemini for higher-quality sentences |

Additional actions in Settings:

| Button | What it does |
|---|---|
| 🗑️ Reset Trained Model | Wipes all saved signs and starts fresh |
| 📥 Export Model | Downloads your entire trained dataset as a `.json` file |
| 📤 Import Model | Loads a previously exported `.json` dataset |

---

## 🧠 How It Works — Technical Explanation

### 1. Seeing Your Hands and Face

Every webcam frame is processed by **Google MediaPipe**, a real-time computer vision library:

- **MediaPipe Hands** — detects 21 3D points (landmarks) on each hand — fingertips, knuckles, palm base, wrist
- **MediaPipe FaceMesh** — detects 468 points on your face, from which 10 expression features are derived

Both models run simultaneously on the same camera feed in the browser using WebGL.

### 2. The Feature Vector (what the AI actually sees)

Rather than feeding raw images to the classifier, we convert each frame into a **136-number vector**:

```
[ Right Hand (63) ][ Left Hand (63) ][ Face Expressions (10) ]
     ↑                    ↑                    ↑
21 landmarks          21 landmarks        Eye openness
× (x, y, z)          × (x, y, z)         Mouth aspect ratio
wrist-normalised      wrist-normalised     Brow position
                                          Mouth corners
                                          Head tilt
```

**Wrist normalisation** means the coordinates are relative to the wrist position and scaled by hand size — so it doesn't matter how close to the camera you are or how big your hands are.

### 3. The KNN Classifier

When you train a sign, each captured frame adds one 136-number vector to a dataset for that label. This uses **K-Nearest Neighbours (KNN)** from TensorFlow.js — the simplest and most transparent classification algorithm:

- During recognition, the live vector is compared to all training vectors
- The sign whose training data is closest (by Euclidean distance) wins
- A confidence score is returned

### 4. Model Storage — IndexedDB

Your trained model is stored in **IndexedDB** (the browser's built-in structured storage database), which supports much larger payloads than `localStorage`. On first load, any data found in the old `localStorage` format is automatically migrated to IndexedDB and the old keys are cleaned up.

The model is versioned (`v2_136`) — if a version mismatch is detected on load, the stale data is discarded gracefully rather than crashing.

### 5. Static vs Dynamic Recognition

**Static signs** (like letters or held handshapes):
- The system detects when your hands stop moving (stability check over the last 10 frames)
- Once stable and the same sign is predicted consistently → commit

**Dynamic signs** (motion-based, like waving HELLO):
- The system takes a vote over the last 20 frames
- If 65% of frames agree on the same label → commit
- No stability required — the motion itself is the sign

### 6. AI Sentence Builder

When signs are committed one by one (`I`, `WANT`, `WATER`), the NLP engine converts the gloss sequence into a natural English sentence. It tries three tiers:

1. **Gemini 2.0 Flash** — if you've provided a Google API key (highest quality)
2. **Pollinations.ai** — a free public AI API using GPT-4o-mini (no key needed, works by default)
3. **Smart formatter** — offline fallback that handles casing, pronouns, and articles cleanly

### 7. Facial Expression Panel

The 10 face features are mapped to **8 universal Ekman emotions** in real time using a scoring formula that combines:
- Eye Aspect Ratio (EAR) — how open your eyes are
- Mouth Aspect Ratio (MAR) — how open your mouth is
- Brow height and distance — raised = surprise/fear, furrowed = anger
- Mouth corner position — up = happy, down = sad
- Asymmetry — contempt shows on one side

These are displayed as live percentage bars, with the dominant emotion highlighted. In sign language, facial expressions carry grammatical meaning (raised brows = yes/no question, furrowed = wh-question).

---

## 🗂️ Project Files

```
SignSense/
├── index.html        — App structure and CDN imports
├── styles.css        — Complete design system (dark mode, glassmorphism, light theme)
├── mediapipe.js      — Webcam → 136-float feature vector pipeline
├── classifier.js     — KNN classifier + IndexedDB persistence + export/import
├── nlp.js            — 3-tier AI sentence builder
├── ui.js             — All DOM updates, emotion scoring, UI state, onboarding
└── app.js            — Main orchestrator: boots, routes frames, manages modes
```

---

## 📚 Libraries & APIs Used

| Library | Version | What it does |
|---|---|---|
| MediaPipe Hands | latest | 21-point hand landmark detection |
| MediaPipe FaceMesh | latest | 468-point facial landmark detection |
| MediaPipe Camera Utils | latest | Webcam frame loop |
| TensorFlow.js | 4.17.0 | Tensor math, runs in browser via WebGL |
| KNN Classifier | 1.2.4 | K-Nearest Neighbours classification |
| Pollinations.ai | (API) | Free AI sentence generation |
| Gemini 2.0 Flash | (API) | Optional premium sentence generation |
| Inter (Google Fonts) | — | UI typography |
| JetBrains Mono | — | Numbers and code-style readouts |

---

## 🎯 Accuracy

Recognition accuracy depends on the quality and consistency of your training data:

| Condition | Typical Accuracy |
|---|---|
| Good lighting, consistent pose, 30+ samples | 88–95% |
| Mixed lighting or slight pose variation | 75–88% |
| Dynamic/motion signs | 65–80% |
| Many visually similar signs (10+ classes) | 70–85% |

**To improve accuracy:**
- Increase samples per sign (edit `TRAIN_TARGET` in `app.js` from 30 → 50)
- Train in the same lighting you'll use for translation
- Train slight variations of the same sign — move your hand naturally during capture
- Keep the confidence threshold at 75–80% in Settings
- Use fewer, more visually distinct signs

---

## 🌍 Sign Language Support

SignSense is **language-agnostic** — it works for any sign language because you train it yourself. It does not come with pre-built ASL/BSL/ISL signs. Instead:

- Train **ASL signs** → it recognises ASL
- Train **BSL signs** → it recognises BSL
- Train **ISL signs** → it recognises ISL
- Train **custom gestures** → it recognises those too

The NLP engine is tuned for converting sign gloss (sequences of content words) into English sentences.

---

## 🔒 Privacy

- **Nothing leaves your device** except sentence text sent to Pollinations.ai / Gemini for NLP
- Your webcam feed is processed entirely locally — no video is uploaded anywhere
- Your trained model is stored in your browser's **IndexedDB** — it never leaves your machine
- No login, no account, no tracking

---

## 👤 Built For

This project was built as a **Project-Based Learning (PBL)** submission demonstrating:

- Real-time computer vision in the browser (MediaPipe)
- In-browser machine learning (TensorFlow.js KNN)
- Multi-modal sensing (hands + face simultaneously)
- Natural language processing pipeline (rule-based + AI)
- Robust browser storage with IndexedDB + automatic migration
- Accessible design with no server dependency
