"""Lightweight local web recorder to capture 16kHz mono WAV test clips into samples/."""

from __future__ import annotations

import http.server
import json
import os
import urllib.parse
from pathlib import Path

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Pronunciator - Record Phase 1 Test Clips</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 640px; margin: 40px auto; padding: 0 16px; background: #0f172a; color: #e2e8f0; }
  h1 { font-size: 1.4rem; }
  .card { background: #1e293b; border-radius: 10px; padding: 16px; margin: 14px 0; display: flex; align-items: center; justify-content: space-between; }
  button { padding: 8px 16px; border-radius: 6px; border: none; cursor: pointer; font-weight: 600; background: #38bdf8; color: #0f172a; }
  button.recording { background: #ef4444; color: #fff; }
  .status { font-size: 0.9rem; color: #94a3b8; margin-top: 4px; }
  .ok { color: #4ade80; }
</style>
</head>
<body>
<h1>Record Phase 1 Test Words</h1>
<p>Click Record, say the word clearly, then click Stop. Clips save directly to <code>samples/&lt;word&gt;.wav</code> (16kHz mono WAV).</p>
<div id="cards"></div>
<script>
const words = ["think", "vine", "ship", "sink", "wine", "sip"];
const container = document.getElementById("cards");
let activeRecorder = null;

function encodeWav16k(float32Samples, origRate) {
  const targetRate = 16000;
  const ratio = origRate / targetRate;
  const newLen = Math.round(float32Samples.length / ratio);
  const resampled = new Float32Array(newLen);
  for (let i = 0; i < newLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = float32Samples[idx] || 0;
    const s1 = float32Samples[Math.min(idx + 1, float32Samples.length - 1)] || 0;
    resampled[i] = s0 + (s1 - s0) * frac;
  }
  const buffer = new ArrayBuffer(44 + resampled.length * 2);
  const view = new DataView(buffer);
  const writeStr = (off, str) => { for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i)); };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + resampled.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, resampled.length * 2, true);
  let offset = 44;
  for (let i = 0; i < resampled.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, resampled[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

words.forEach((word) => {
  const card = document.createElement("div");
  card.className = "card";
  card.innerHTML = `<div><strong>${word}</strong><div class="status" id="st-${word}">Not recorded yet</div></div>
                    <button id="btn-${word}">Record</button>`;
  container.appendChild(card);

  const btn = document.getElementById(`btn-${word}`);
  const st = document.getElementById(`st-${word}`);
  let chunks = [];
  let mediaRecorder = null;
  let stream = null;

  btn.onclick = async () => {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      mediaRecorder.stop();
      btn.textContent = "Record";
      btn.classList.remove("recording");
      return;
    }
    if (activeRecorder && activeRecorder.state === "recording") return;
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    chunks = [];
    mediaRecorder = new MediaRecorder(stream);
    activeRecorder = mediaRecorder;
    mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
    mediaRecorder.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      st.textContent = "Encoding 16kHz WAV...";
      const blob = new Blob(chunks);
      const arr = await blob.arrayBuffer();
      const ctx = new AudioContext();
      const decoded = await ctx.decodeAudioData(arr);
      const mono = decoded.getChannelData(0);
      const wavBlob = encodeWav16k(mono, decoded.sampleRate);
      await ctx.close();
      const resp = await fetch(`/save?word=${encodeURIComponent(word)}`, { method: "POST", body: wavBlob });
      const data = await resp.json();
      st.textContent = `Saved ${data.path} (${data.bytes} bytes)`;
      st.className = "status ok";
    };
    mediaRecorder.start();
    btn.textContent = "Stop";
    btn.classList.add("recording");
    st.textContent = "Recording...";
  };
});
</script>
</body>
</html>
"""


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode("utf-8"))

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/save":
            self.send_error(404)
            return
        qs = urllib.parse.parse_qs(parsed.query)
        word = qs.get("word", [""])[0].strip().lower()
        if not word.isalpha():
            self.send_error(400, "Invalid word")
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        out_path = SAMPLES_DIR / f"{word}.wav"
        out_path.write_bytes(body)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"path": str(out_path), "bytes": len(body)}).encode("utf-8"))

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8765"))
    print(f"Recorder running at http://127.0.0.1:{port} -> saving WAVs to {SAMPLES_DIR}")
    print("Press Ctrl+C when finished recording think, vine, ship.")
    http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
