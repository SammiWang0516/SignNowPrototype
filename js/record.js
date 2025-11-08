let mediaRecorder;
let audioChunks = [];

document.addEventListener("DOMContentLoaded", () => {
  const recordBox = document.getElementById("record-box");
  const stopBtn = document.getElementById("stop-btn");
  const transcriptText = document.getElementById("transcript-text");

  // Start recording
  recordBox.addEventListener("click", async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaRecorder = new MediaRecorder(stream);
      audioChunks = [];

      mediaRecorder.ondataavailable = (event) => {
        audioChunks.push(event.data);
      };

      mediaRecorder.onstop = async () => {
        const audioBlob = new Blob(audioChunks, { type: "audio/wav" });
        const formData = new FormData();
        formData.append("file", audioBlob, "recording.wav");

        // Send audio to backend
        const response = await fetch("http://127.0.0.1:8000/transcribe", {
          method: "POST",
          body: formData,
        });

        const data = await response.json();

        // ✅ Update the text on your webpage
        transcriptText.textContent = data.text || "No speech detected.";
      };

      mediaRecorder.start();
      transcriptText.textContent = "🎙️ Recording... speak now!";
      console.log("Recording started...");
    } catch (error) {
      console.error("Microphone access error:", error);
      transcriptText.textContent = "⚠️ Microphone access denied or unavailable.";
    }
  });

  // Stop recording
  stopBtn.addEventListener("click", () => {
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
        mediaRecorder.stop();
        transcriptText.textContent = "Processing audio... ⏳";
        console.log("Recording stopped.");
        // 🧠 Release the microphone device:
        mediaRecorder.stream.getTracks().forEach(track => track.stop());
    }
  });
});
