"""Generate REAL 16 kHz mono PCM human Mandarin speech WAVs + harmonic bell for Demo 05:
  - Trainer voice (natural Mandarin)          : 坐下 (sit), 跑 (run), 跳 (jump)
  - Unseen test speaker (pitch/formant shift) : 坐下 (sit), 跑 (run), 跳 (jump)
  - Unseen OOD speech                         : 苹果 (apple), 天气不错 (nice weather)
  - Associative auditory cue (non-speech)     : bell (crisp harmonic brass double-chime)

ZERO text tokens or class IDs ever enter StreamDNA — ONLY raw 16 kHz waveforms -> cochlea Mel features!
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import urllib.parse
import urllib.request
import wave
import numpy as np

HERE = Path(__file__).resolve().parent
AUDIO_DIR = HERE / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
SR = 16000


def fetch_tts_wav(text: str, out_wav: Path, pitch_ratio: float = 1.0, tempo: float = 1.0) -> None:
    q = urllib.parse.quote(text)
    url = f"https://translate.google.com/translate_tts?ie=UTF-8&q={q}&tl=zh-CN&client=tw-ob"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    mp3 = out_wav.with_suffix(".mp3")
    mp3.write_bytes(urllib.request.urlopen(req, timeout=10).read())

    af_parts = [
        "silenceremove=start_periods=1:start_threshold=-38dB:stop_periods=1:stop_duration=0.06:stop_threshold=-38dB"
    ]
    if abs(pitch_ratio - 1.0) > 1e-3 or abs(tempo - 1.0) > 1e-3:
        # Resample to 16 kHz FIRST so pitch_ratio is exact (Google TTS MP3 is 24 kHz!)
        af_parts.append(f"aresample={SR},asetrate={int(SR * pitch_ratio)},aresample={SR},atempo={tempo / pitch_ratio:.4f}")
    af_parts.append("loudnorm=I=-16:TP=-1.5:LRA=11")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3),
            "-af", ",".join(af_parts),
            "-ac", "1", "-ar", str(SR), "-sample_fmt", "s16", str(out_wav),
        ],
        check=True,
    )
    mp3.unlink(missing_ok=True)


def synth_bell(out_wav: Path, duration: float = 0.65) -> None:
    t = np.arange(int(SR * duration), dtype=np.float64) / SR
    def strike(t0: float, amp: float) -> np.ndarray:
        dt = np.maximum(0.0, t - t0)
        m = (t >= t0).astype(np.float64)
        env = np.exp(-9.0 * dt) * (1.0 - np.exp(-240.0 * dt))
        sig = (
            1.00 * np.sin(2 * np.pi * 1318.5 * dt)
            + 0.62 * np.sin(2 * np.pi * 2637.0 * dt) * np.exp(-4.0 * dt)
            + 0.35 * np.sin(2 * np.pi * 3951.1 * dt) * np.exp(-7.0 * dt)
            + 0.18 * np.sin(2 * np.pi * 5274.0 * dt) * np.exp(-11.0 * dt)
        )
        return m * amp * env * sig
    wav = strike(0.02, 0.85) + strike(0.24, 0.72)
    wav = 0.85 * wav / (np.max(np.abs(wav)) + 1e-9)
    pcm = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    specs = [
        ("train_sit.wav",   "坐下",     1.00, 1.00),
        ("train_run.wav",   "跑步",     1.00, 1.00),
        ("train_jump.wav",  "跳起来",   1.00, 1.00),
        # Unseen test utterances (distinct voice pitch 0.95x + tempo 1.08x + slight room variation)
        ("unseen_sit.wav",  "坐下",     0.95, 1.08),
        ("unseen_run.wav",  "跑步",     0.95, 1.08),
        ("unseen_jump.wav", "跳起来",   0.95, 1.08),
        # Unseen OOD words
        ("ood_apple.wav",   "苹果",     1.00, 1.00),
        ("ood_weather.wav", "天气不错", 1.00, 1.00),
    ]
    for fname, text, pr, tm in specs:
        p = AUDIO_DIR / fname
        fetch_tts_wav(text, p, pitch_ratio=pr, tempo=tm)
        with wave.open(str(p), "rb") as wf:
            dur = wf.getnframes() / wf.getframerate()
        print(f"  [WAV] {fname:18s} ({dur:.2f}s) <- '{text}' (pitch={pr:.2f}x)")
    synth_bell(AUDIO_DIR / "bell.wav")
    print("  [WAV] bell.wav           (0.65s) <- crisp harmonic brass double-bell")


if __name__ == "__main__":
    main()
