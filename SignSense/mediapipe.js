const HandTracker = (() => {
  const VECTOR_SIZE = 136;

  const COLORS = {
    Left:  { point: '#00f2fe', conn: 'rgba(0,242,254,0.35)'  },
    Right: { point: '#a855f7', conn: 'rgba(168,85,247,0.35)' },
  };
  const FACE_COLOR = 'rgba(251,191,36,0.6)';

  const FL = {

    lEyeOuter:33, lEyeInner:133, lEyeTop:159, lEyeBot:145,
    rEyeOuter:263, rEyeInner:362, rEyeTop:386, rEyeBot:374,

    lBrowCtr:105, rBrowCtr:334,
    lBrowInner:107, rBrowInner:336,

    mLeft:61, mRight:291, mTop:13, mBot:14,

    fTop:10, fBot:152,
  };

  const FACE_DRAW_IDX = [
    33,133,159,145,263,362,386,374,
    105,334,107,336,
    61,291,13,14,
    1,152,10,
  ];

  let hands    = null;
  let faceMesh = null;
  let camera   = null;
  let onResultsCb  = null;

  let latestFaceFeatures  = new Float32Array(10);
  let latestFaceLandmarks = null;
  let faceDetected        = false;

  let frameCount  = 0;
  let lastFpsTime = performance.now();
  let currentFps  = 0;

  function dist2d(a, b) {
    return Math.hypot(a.x - b.x, a.y - b.y);
  }

  
  function normalizeLandmarks(lm) {
    const wrist = lm[0];
    const ref   = lm[9];
    const scale = Math.hypot(ref.x - wrist.x, ref.y - wrist.y, ref.z - wrist.z) || 1;
    const flat  = new Float32Array(63);
    for (let i = 0; i < 21; i++) {
      flat[i*3+0] = (lm[i].x - wrist.x) / scale;
      flat[i*3+1] = (lm[i].y - wrist.y) / scale;
      flat[i*3+2] = (lm[i].z - wrist.z) / scale;
    }
    return flat;
  }

  
  function computeFaceFeatures(lm) {
    const f = new Float32Array(10);
    const eyeSpan   = dist2d(lm[FL.lEyeOuter], lm[FL.rEyeOuter]) || 1;
    const faceH     = dist2d(lm[FL.fTop],       lm[FL.fBot])       || 1;

    f[0] = dist2d(lm[FL.lEyeTop], lm[FL.lEyeBot]) /
           (dist2d(lm[FL.lEyeOuter], lm[FL.lEyeInner]) || 1);

    f[1] = dist2d(lm[FL.rEyeTop], lm[FL.rEyeBot]) /
           (dist2d(lm[FL.rEyeOuter], lm[FL.rEyeInner]) || 1);

    const mouthW = dist2d(lm[FL.mLeft], lm[FL.mRight]) || 1;
    const mouthH = dist2d(lm[FL.mTop],  lm[FL.mBot]);

    f[2] = mouthH / mouthW;

    f[3] = mouthW / eyeSpan;

    const lEyeCY = (lm[FL.lEyeTop].y + lm[FL.lEyeBot].y) / 2;
    const rEyeCY = (lm[FL.rEyeTop].y + lm[FL.rEyeBot].y) / 2;

    f[4] = (lEyeCY - lm[FL.lBrowCtr].y) / faceH;

    f[5] = (rEyeCY - lm[FL.rBrowCtr].y) / faceH;

    f[6] = dist2d(lm[FL.lBrowInner], lm[FL.rBrowInner]) / eyeSpan;

    const mCY = (lm[FL.mTop].y + lm[FL.mBot].y) / 2;

    f[7] = (mCY - lm[FL.mLeft].y)  / (mouthH || 1);

    f[8] = (mCY - lm[FL.mRight].y) / (mouthH || 1);

    f[9] = (lm[FL.lEyeOuter].y - lm[FL.rEyeOuter].y) / eyeSpan;

    return f;
  }

  
  function combineFeatures(leftLm, rightLm, faceFeats) {
    const vec = new Float32Array(VECTOR_SIZE);
    if (leftLm)  vec.set(normalizeLandmarks(leftLm),   0);
    if (rightLm) vec.set(normalizeLandmarks(rightLm), 63);
    if (faceFeats) vec.set(faceFeats, 126);
    return vec;
  }

  function drawHand(ctx, lm, label, W, H) {
    const col = COLORS[label] || COLORS.Left;
    if (window.HAND_CONNECTIONS) {
      ctx.strokeStyle = col.conn;
      ctx.lineWidth   = 2;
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
      ctx.fillStyle   = col.point;
      ctx.shadowColor = col.point;
      ctx.shadowBlur  = 8;
      ctx.fill();
      ctx.shadowBlur = 0;
    }
  }

  function drawFace(ctx, lm, W, H) {
    ctx.fillStyle   = FACE_COLOR;
    ctx.shadowColor = FACE_COLOR;
    ctx.shadowBlur  = 6;
    for (const idx of FACE_DRAW_IDX) {
      ctx.beginPath();
      ctx.arc(lm[idx].x * W, lm[idx].y * H, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.shadowBlur = 0;

    ctx.strokeStyle = 'rgba(251,191,36,0.5)';
    ctx.lineWidth   = 1.5;
    ctx.beginPath();
    ctx.moveTo(lm[FL.mLeft].x * W,  lm[FL.mLeft].y * H);
    ctx.lineTo(lm[FL.mRight].x * W, lm[FL.mRight].y * H);
    ctx.stroke();

    for (const [a, b] of [[FL.lBrowInner, FL.lBrowCtr], [FL.rBrowInner, FL.rBrowCtr]]) {
      ctx.beginPath();
      ctx.moveTo(lm[a].x * W, lm[a].y * H);
      ctx.lineTo(lm[b].x * W, lm[b].y * H);
      ctx.stroke();
    }
  }

  function init(videoEl, canvasEl, onResults) {
    onResultsCb = onResults;
    const ctx = canvasEl.getContext('2d');

    hands = new Hands({
      locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
    });
    hands.setOptions({
      maxNumHands: 2,
      modelComplexity: 1,
      minDetectionConfidence: 0.6,
      minTrackingConfidence: 0.5,
    });

    hands.onResults((results) => {

      frameCount++;
      const now = performance.now();
      if (now - lastFpsTime >= 1000) {
        currentFps  = Math.round(frameCount * 1000 / (now - lastFpsTime));
        frameCount  = 0;
        lastFpsTime = now;
      }

      const W = canvasEl.width  = videoEl.videoWidth  || 640;
      const H = canvasEl.height = videoEl.videoHeight || 480;
      ctx.clearRect(0, 0, W, H);

      let leftLm  = null;
      let rightLm = null;
      let rightHandDetected = false;
      let leftHandDetected  = false;

      if (results.multiHandLandmarks) {
        results.multiHandLandmarks.forEach((lm, i) => {
          const mpLabel = results.multiHandedness?.[i]?.label ?? 'Left';
          drawHand(ctx, lm, mpLabel, W, H);
          if (mpLabel === 'Left')  { rightLm = lm; rightHandDetected = true; }
          else                     { leftLm  = lm; leftHandDetected  = true; }
        });
      }

      if (latestFaceLandmarks) drawFace(ctx, latestFaceLandmarks, W, H);

      const hasAnyHand = rightHandDetected || leftHandDetected;
      const vec = hasAnyHand
        ? combineFeatures(leftLm, rightLm, latestFaceFeatures)
        : null;

      onResultsCb({
        landmarks: vec,
        fps: currentFps,
        rightHand: rightHandDetected,
        leftHand:  leftHandDetected,
        face:      faceDetected,
      });
    });

    faceMesh = new FaceMesh({
      locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`,
    });
    faceMesh.setOptions({
      maxNumFaces: 1,
      refineLandmarks: false,
      minDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    faceMesh.onResults((results) => {
      if (results.multiFaceLandmarks?.length > 0) {
        latestFaceLandmarks = results.multiFaceLandmarks[0];
        latestFaceFeatures  = computeFaceFeatures(latestFaceLandmarks);
        faceDetected        = true;
      } else {
        latestFaceLandmarks = null;
        latestFaceFeatures  = new Float32Array(10);
        faceDetected        = false;
      }
    });

    camera = new Camera(videoEl, {
      onFrame: async () => {
        await hands.send({ image: videoEl });
        await faceMesh.send({ image: videoEl });
      },
      width: 640, height: 480,
    });
    camera.start();
  }

  function stop() {
    if (camera) camera.stop();
  }

  return { init, stop, normalizeLandmarks, computeFaceFeatures, combineFeatures, VECTOR_SIZE };
})();
