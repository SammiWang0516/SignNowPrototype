let mediaRecorder = null;
let audioChunks = [];

export async function startRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

        // ⭐ store globally so next page can use it
        window._globalAudioStream = stream;

        mediaRecorder = new MediaRecorder(stream);
        audioChunks = [];

        mediaRecorder.ondataavailable = e => audioChunks.push(e.data);

        mediaRecorder.start();
        console.log("🎙 Recording started");
        return true;

    } catch (err) {
        console.error("Microphone error:", err);
        return false;
    }
}

export async function stopRecordingAndTranscribe() {
    return new Promise((resolve, reject) => {

        // ⚠️ Rebuild recorder if page reloaded mid-recording
        if (!mediaRecorder) {
            const stream = window._globalAudioStream;
            if (!stream) {
                reject("No active recording stream");
                return;
            }
            mediaRecorder = new MediaRecorder(stream);
            audioChunks = [];

            mediaRecorder.ondataavailable = e => audioChunks.push(e.data);
        }

        mediaRecorder.onstop = async () => {
            const audioBlob = new Blob(audioChunks, { type: "audio/wav" });
            const formData = new FormData();
            formData.append("file", audioBlob, "recording.wav");

            // 1️⃣ Send audio → backend /transcribe
            const response = await fetch("https://backend-sammi.ngrok.app/transcribe", {
                method: "POST",
                body: formData
            });

            const data = await response.json();

            // 2️⃣ Save transcript text for translation page
            if (data.text) {
                localStorage.setItem("transcript", data.text);
            } else {
                localStorage.setItem("transcript", "");
            }

            // 3️⃣ Release mic
            if (mediaRecorder.stream) {
                mediaRecorder.stream.getTracks().forEach(t => t.stop());
            }
            window._globalAudioStream = null;

            resolve(data);
        };

        mediaRecorder.stop();
        console.log("🛑 Recording stopped");
    });
}
