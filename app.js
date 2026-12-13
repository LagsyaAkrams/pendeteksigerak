import { HandLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const video = document.getElementById("webcam");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const modelStatus = document.getElementById("modelStatus");
const liveCharEl = document.getElementById("liveChar");
const holdLabelEl = document.getElementById("holdLabel");
const progressFill = document.getElementById("progressFill");
const sentenceOutput = document.getElementById("sentenceOutput");
const toggleCamBtn = document.getElementById("toggleCamBtn");
const guideGrid = document.getElementById("guideGrid");

// Data Panduan 26 Huruf (Standar SIBI / ASL Satu Tangan)
const SIGN_GUIDE = [
  { letter: "A", desc: "Kepal semua jari, jempol tegak menempel di sisi telunjuk." },
  { letter: "B", desc: "4 jari lurus rapat ke atas, jempol dilipat ke telapak." },
  { letter: "C", desc: "Semua jari melengkung membentuk huruf C." },
  { letter: "D", desc: "Telunjuk lurus ke atas, jempol & jari lain membentuk lingkaran." },
  { letter: "E", desc: "Semua ujung jari ditekuk rapat menyentuh jempol di bawah." },
  { letter: "F", desc: "Ujung telunjuk & jempol bertemu (lingkaran), 3 jari lain tegak." },
  { letter: "G", desc: "Telunjuk & jempol menunjuk lurus ke samping sejajar." },
  { letter: "H", desc: "Telunjuk & jari tengah menunjuk lurus ke samping berdempetan." },
  { letter: "I", desc: "Hanya kelingking lurus ke atas, jari lain mengepal." },
  { letter: "J", desc: "Kelingking tegak lalu ayunkan sedikit melengkung ke bawah." },
  { letter: "K", desc: "Telunjuk & jari tengah membentuk V, jempol di antara keduanya." },
  { letter: "L", desc: "Telunjuk tegak ke atas & jempol ke samping (huruf L)." },
  { letter: "M", desc: "3 jari (telunjuk, tengah, manis) melipat di atas jempol." },
  { letter: "N", desc: "2 jari (telunjuk & tengah) melipat di atas jempol." },
  { letter: "O", desc: "Semua ujung jari bertemu ujung jempol membentuk lingkaran O." },
  { letter: "P", desc: "Seperti huruf K namun diarahkan menunduk ke bawah." },
  { letter: "Q", desc: "Telunjuk & jempol menunjuk ke bawah." },
  { letter: "R", desc: "Telunjuk & jari tengah menyilang tegak ke atas." },
  { letter: "S", desc: "Kepalan tinju penuh dengan jempol melintang di depan jari." },
  { letter: "T", desc: "Kepalan dengan jempol menyelip keluar di bawah telunjuk." },
  { letter: "U", desc: "Telunjuk & jari tengah tegak lurus rapat ke atas." },
  { letter: "V", desc: "Telunjuk & jari tengah tegak terbuka membentuk huruf V." },
  { letter: "W", desc: "Telunjuk, tengah, dan manis tegak terbuka (3 jari)." },
  { letter: "X", desc: "Telunjuk ditekuk seperti kait, jari lainnya mengepal." },
  { letter: "Y", desc: "Jempol & kelingking terbuka lebar, 3 jari tengah mengepal." },
  { letter: "Z", desc: "Telunjuk menunjuk ke depan/atas (gerakan zigzag Z)." }
];

// Render Kartu Panduan
SIGN_GUIDE.forEach(item => {
  const div = document.createElement("div");
  div.className = "guide-item";
  div.id = `guide-${item.letter}`;
  div.innerHTML = `
    <div class="guide-letter">${item.letter}</div>
    <div class="guide-desc">${item.desc}</div>
  `;
  guideGrid.appendChild(div);
});

let handLandmarker = null;
let running = false;
let currentCandidate = "";
let holdStartTime = 0;
let lockedUntilRelease = false;
const HOLD_DURATION = 1200; // 1.2 detik untuk cetak huruf

// Inisialisasi MediaPipe HandLandmarker
async function initMediaPipe() {
  try {
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "GPU"
      },
      runningMode: "VIDEO",
      numHands: 1,
      minHandDetectionConfidence: 0.65,
      minHandPresenceConfidence: 0.65,
      minTrackingConfidence: 0.65
    });
    modelStatus.textContent = "Model AI Siap";
  } catch (err) {
    modelStatus.textContent = "Gagal Memuat Model";
    console.error(err);
  }
}

// Helper Jarak Euclidean 2D
function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

// Klasifikasi Geometri 21 Titik Sendi Tangan
function classifySign(lm) {
  const wrist = lm[0];

  // Status jari terbuka (ujung lebih jauh dari pergelangan dibanding sendi tengah PIP)
  const indexOpen  = dist(lm[8], wrist) > dist(lm[6], wrist) * 1.15;
  const middleOpen = dist(lm[12], wrist) > dist(lm[10], wrist) * 1.15;
  const ringOpen   = dist(lm[16], wrist) > dist(lm[14], wrist) * 1.15;
  const pinkyOpen  = dist(lm[20], wrist) > dist(lm[18], wrist) * 1.15;

  // Jempol terbuka menjauh dari pangkal kelingking
  const thumbOpen  = dist(lm[4], lm[17]) > dist(lm[3], lm[17]) * 1.15;

  // Jarak antar ujung jari kunci
  const thumbIndexDist  = dist(lm[4], lm[8]);
  const thumbMiddleDist = dist(lm[4], lm[12]);
  const indexMiddleDist = dist(lm[8], lm[12]);
  const palmSize        = dist(lm[0], lm[9]);

  // Orientasi tangan
  const pointingSideways = Math.abs(lm[8].x - lm[5].x) > Math.abs(lm[8].y - lm[5].y) * 1.2;
  const pointingDown     = lm[8].y > lm[5].y + palmSize * 0.4;
  const thumbPointingDown = lm[4].y > lm[2].y + palmSize * 0.45 && !indexOpen && !middleOpen && !ringOpen && !pinkyOpen;

  // 1. Kontrol Kata
  if (thumbPointingDown) return "DEL";
  if (thumbOpen && indexOpen && middleOpen && ringOpen && pinkyOpen && indexMiddleDist > palmSize * 0.22) {
    return "SPACE";
  }

  // 2. Huruf A–Z berbasis karakteristik geometri jari
  // B: 4 jari tegak rapat, jempol melipat
  if (!thumbOpen && indexOpen && middleOpen && ringOpen && pinkyOpen) return "B";

  // F: Lingkaran telunjuk-jempol + 3 jari tegak
  if (thumbIndexDist < palmSize * 0.32 && middleOpen && ringOpen && pinkyOpen) return "F";

  // O & C: Semua jari melengkung
  if (!indexOpen && !middleOpen && !ringOpen && !pinkyOpen && thumbIndexDist < palmSize * 0.35 && dist(lm[8], lm[5]) > palmSize * 0.55) {
    return "O";
  }
  if (!indexOpen && !middleOpen && !ringOpen && !pinkyOpen && thumbIndexDist >= palmSize * 0.35 && thumbIndexDist < palmSize * 0.75 && dist(lm[8], lm[5]) > palmSize * 0.55) {
    return "C";
  }

  // Q & P: Menunjuk ke bawah
  if (pointingDown && indexOpen && !middleOpen) return "Q";
  if (pointingDown && indexOpen && middleOpen) return "P";

  // G & H: Menunjuk ke samping
  if (pointingSideways && indexOpen && !middleOpen && !ringOpen) return "G";
  if (pointingSideways && indexOpen && middleOpen && !ringOpen) return "H";

  // W: 3 jari tegak (telunjuk, tengah, manis)
  if (indexOpen && middleOpen && ringOpen && !pinkyOpen) return "W";

  // R, U, V, K: Telunjuk & jari tengah tegak
  if (indexOpen && middleOpen && !ringOpen && !pinkyOpen) {
    if (lm[8].x > lm[12].x && dist(lm[8], lm[12]) < palmSize * 0.2) return "R";
    if (thumbOpen && dist(lm[4], lm[10]) < palmSize * 0.35) return "K";
    if (indexMiddleDist < palmSize * 0.24) return "U";
    return "V";
  }

  // L, D, X, Z: Hanya telunjuk aktif
  if (indexOpen && !middleOpen && !ringOpen && !pinkyOpen) {
    if (thumbOpen && dist(lm[4], lm[8]) > palmSize * 0.75) return "L";
    if (thumbMiddleDist < palmSize * 0.35) return "D";
    if (lm[8].y > lm[7].y) return "X";
    return "Z";
  }

  // Y & I: Kelingking tegak
  if (!indexOpen && !middleOpen && !ringOpen && pinkyOpen) {
    return thumbOpen ? "Y" : "I";
  }

  // J: Kelingking miring ke samping
  if (!indexOpen && !middleOpen && !ringOpen && dist(lm[20], lm[17]) > palmSize * 0.6 && Math.abs(lm[20].x - lm[17].x) > palmSize * 0.45) {
    return "J";
  }

  // Variasi Kepalan: A, S, T, E, M, N
  if (!indexOpen && !middleOpen && !ringOpen && !pinkyOpen) {
    if (thumbOpen && lm[4].y < lm[6].y) return "A";
    if (lm[4].y > lm[8].y && dist(lm[4], lm[8]) < palmSize * 0.35) return "E";
    if (dist(lm[4], lm[10]) < palmSize * 0.28) return "T";
    if (dist(lm[4], lm[14]) < palmSize * 0.3) return "N";
    if (dist(lm[4], lm[18]) < palmSize * 0.3) return "M";
    return "S";
  }

  return "";
}

// Menggambar Kerangka Tangan di Canvas
function drawHand(lm) {
  const connections = [
    [0,1],[1,2],[2,3],[3,4],
    [0,5],[5,6],[6,7],[7,8],
    [5,9],[9,10],[10,11],[11,12],
    [9,13],[13,14],[14,15],[15,16],
    [13,17],[17,18],[18,19],[19,20],[0,17]
  ];

  ctx.strokeStyle = "#00e599";
  ctx.lineWidth = 3;
  for (const [start, end] of connections) {
    ctx.beginPath();
    ctx.moveTo(lm[start].x * canvas.width, lm[start].y * canvas.height);
    ctx.lineTo(lm[end].x * canvas.width, lm[end].y * canvas.height);
    ctx.stroke();
  }

  for (let i = 0; i < lm.length; i++) {
    ctx.fillStyle = i % 4 === 0 && i !== 0 ? "#ffffff" : "#00e599";
    ctx.beginPath();
    ctx.arc(lm[i].x * canvas.width, lm[i].y * canvas.height, 4.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

// Highlight Panduan Aktif
function highlightGuide(letter) {
  document.querySelectorAll(".guide-item.active").forEach(el => el.classList.remove("active"));
  if (letter && letter.length === 1) {
    const target = document.getElementById(`guide-${letter}`);
    if (target) target.classList.add("active");
  }
}

// Eksekusi Cetak Huruf / Aksi Kata
function commitGesture(symbol) {
  if (symbol === "SPACE") {
    sentenceOutput.value += " ";
  } else if (symbol === "DEL") {
    sentenceOutput.value = sentenceOutput.value.slice(0, -1);
  } else {
    sentenceOutput.value += symbol;
  }
}

// Loop Deteksi Webcam
async function predictLoop() {
  if (!running) return;

  if (video.videoWidth && canvas.width !== video.videoWidth) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
  }

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const results = handLandmarker.detectForVideo(video, performance.now());

  if (results.landmarks && results.landmarks.length > 0) {
    const lm = results.landmarks[0];
    drawHand(lm);

    const detected = classifySign(lm);
    liveCharEl.textContent = detected === "SPACE" ? "␣" : detected === "DEL" ? "⌫" : (detected || "?");
    highlightGuide(detected);

    if (detected) {
      if (detected !== currentCandidate) {
        currentCandidate = detected;
        holdStartTime = performance.now();
        lockedUntilRelease = false;
      }

      if (!lockedUntilRelease) {
        const elapsed = performance.now() - holdStartTime;
        const pct = Math.min(100, (elapsed / HOLD_DURATION) * 100);
        progressFill.style.width = `${pct}%`;
        holdLabelEl.textContent = `Tahan "${detected}"... ${Math.round(pct)}%`;

        if (elapsed >= HOLD_DURATION) {
          commitGesture(detected);
          lockedUntilRelease = true;
          holdLabelEl.textContent = `Tercetak: ${detected}! Ubah posisi tangan untuk huruf berikutnya.`;
        }
      }
    } else {
      currentCandidate = "";
      progressFill.style.width = "0%";
      holdLabelEl.textContent = "Posisi jari belum dikenali, sesuaikan dengan panduan.";
    }
  } else {
    liveCharEl.textContent = "-";
    currentCandidate = "";
    lockedUntilRelease = false;
    progressFill.style.width = "0%";
    holdLabelEl.textContent = "Arahkan satu tangan ke kamera";
    highlightGuide("");
  }

  requestAnimationFrame(predictLoop);
}

// Kontrol Tombol Kamera & Kalimat
toggleCamBtn.addEventListener("click", async () => {
  if (!handLandmarker) return;

  if (!running) {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    video.srcObject = stream;
    await video.play();
    running = true;
    toggleCamBtn.textContent = "Matikan Kamera";
    predictLoop();
  } else {
    running = false;
    video.srcObject?.getTracks().forEach(t => t.stop());
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    toggleCamBtn.textContent = "Mulai Kamera";
  }
});

document.getElementById("spaceBtn").addEventListener("click", () => (sentenceOutput.value += " "));
document.getElementById("backspaceBtn").addEventListener("click", () => (sentenceOutput.value = sentenceOutput.value.slice(0, -1)));
document.getElementById("clearBtn").addEventListener("click", () => (sentenceOutput.value = ""));

document.getElementById("copyBtn").addEventListener("click", () => {
  navigator.clipboard.writeText(sentenceOutput.value);
});

document.getElementById("speakBtn").addEventListener("click", () => {
  const text = sentenceOutput.value.trim();
  if (!text) return;
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text);
  utter.lang = "id-ID";
  utter.rate = 0.95;
  window.speechSynthesis.speak(utter);
});

initMediaPipe();
