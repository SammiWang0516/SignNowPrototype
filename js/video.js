async function playGlossVideos() {
  const response = await fetch("http://127.0.0.1:8000/gloss/videos", { method: "POST" });
  const data = await response.json();
  const videoList = data.videos.map(v => v.video_url);

  const videoElement = document.createElement("video");
  videoElement.width = 320;
  videoElement.height = 240;
  videoElement.controls = true;
  document.body.appendChild(videoElement);

  // Play each video one after another
  let current = 0;
  videoElement.src = videoList[current];
  videoElement.play();

  videoElement.onended = () => {
    current++;
    if (current < videoList.length) {
      videoElement.src = videoList[current];
      videoElement.play();
    } else {
      console.log("✅ Finished all videos.");
    }
  };
}
