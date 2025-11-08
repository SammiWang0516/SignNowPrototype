// gloss.js
const startGlossBtn = document.getElementById("start-gloss-btn");
const glossBox = document.getElementById("gloss-box");
const videoArea = document.getElementById("video-area");

const BACKEND_URL = "http://127.0.0.1:8000";

// Store last video sequence for replay
let lastVideoList = [];
let videoPlayer = null;

// =========================================================
// 🧠 Start Gloss Button
// =========================================================
startGlossBtn.addEventListener("click", async () => {
  glossBox.textContent = "⏳ Generating ASL gloss...";
  startGlossBtn.disabled = true;

  try {
    // Step 1️⃣: Request gloss text from backend
    const glossResponse = await fetch(`${BACKEND_URL}/gloss`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
    });

    if (!glossResponse.ok) throw new Error(`HTTP ${glossResponse.status}`);
    const glossData = await glossResponse.json();

    if (!glossData.gloss) {
      glossBox.textContent = "⚠️ No gloss returned. Check backend logs.";
      startGlossBtn.disabled = false;
      return;
    }

    // ✅ Show the gloss and keep it visible
    glossBox.textContent = glossData.gloss;

    // Step 2️⃣: Get mapped video sequence
    const videoResponse = await fetch(`${BACKEND_URL}/gloss/videos`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
    });

    if (!videoResponse.ok) throw new Error(`Video HTTP ${videoResponse.status}`);
    const videoData = await videoResponse.json();
    const videoList = videoData.videos.map(v => v.video_url);

    if (!videoList.length) {
      glossBox.textContent += "\n⚠️ No mapped videos found.";
      startGlossBtn.disabled = false;
      return;
    }

    lastVideoList = videoList;

    // Step 3️⃣: Replace image with video player if not yet created
    if (!videoPlayer) {
      videoPlayer = document.createElement("video");
      videoPlayer.id = "video-player";
      videoPlayer.autoplay = true;
      videoPlayer.playsInline = true;
      videoPlayer.muted = false;
      videoPlayer.loop = false;
      videoPlayer.controls = false;

      Object.assign(videoPlayer.style, {
        position: "absolute",
        top: "181px",
        left: "43px",
        width: "296px",
        height: "392px",
        borderRadius: "10px",
        objectFit: "cover",
        backgroundColor: "black",
        cursor: "pointer", // clickable for replay
      });

      // Replace <img> placeholder with <video>
      videoArea.replaceWith(videoPlayer);

      // Add replay click listener
      videoPlayer.addEventListener("click", () => {
        if (lastVideoList.length > 0) {
          playVideoSequence(lastVideoList);
        }
      });
    }

    // Step 4️⃣: Play sequence
    playVideoSequence(lastVideoList);

  } catch (err) {
    console.error("Error fetching gloss/videos:", err);
    glossBox.textContent = "❌ Failed to connect to backend.";
  } finally {
    startGlossBtn.disabled = false;
  }
});

// =========================================================
// 🎞️ Play the video clips in sequence (keep gloss text shown)
// =========================================================
function playVideoSequence(videoList) {
  if (!videoPlayer) return;

  let current = 0;
  videoPlayer.src = videoList[current];
  videoPlayer.play();

  videoPlayer.onended = () => {
    current++;
    if (current < videoList.length) {
      videoPlayer.src = videoList[current];
      videoPlayer.play();
    } else {
      // Sequence finished – gloss stays visible, nothing changes
      console.log("✅ All videos finished. Click video to replay.");
    }
  };
}

