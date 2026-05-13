"""
Audio capture and multi-method silence detection.

The key insight: background noise is CONSTANT energy.
Real speech has HIGH VARIATION — loud consonants, quiet pauses, rising/falling.

Detection uses 4 checks — ALL must pass:
  1. RMS energy         — overall loudness
  2. Peak amplitude     — at least one clearly loud moment
  3. Speech frame ratio — enough frames above energy floor
  4. Dynamic range      — ratio of loud frames to quiet frames
                          (noise = flat, speech = spiky)
"""
import numpy as np
import sounddevice as sd
import soundfile as sf
import time
from pathlib import Path
from config.config import AUDIO_CONFIG, TEMP_DIR


def record_audio(prompt="🎤 Speak NOW!", duration=None, sr=None) -> np.ndarray:
    duration = duration or AUDIO_CONFIG["duration"]
    sr       = sr or AUDIO_CONFIG["sample_rate"]
    print(f"  {prompt}  (speak for {duration}s)")
    for i in range(3, 0, -1):
        print(f"  Starting in {i}…", end="\r")
        time.sleep(1)
    print("  🔴 RECORDING — speak clearly now!    ")
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype=np.float32)
    sd.wait()
    print("  ⏹️  Recording stopped.")
    return audio.flatten()


def check_speech(audio: np.ndarray) -> tuple:
    """
    Returns (is_speech: bool, reason: str).

    Uses 4 independent checks. All must pass.
    The dynamic range check is the key one that catches background noise.
    """
    sr = AUDIO_CONFIG["sample_rate"]

    # ── Compute per-frame RMS ────────────────────────────────────────────────
    frame_len = int(sr * 0.025)   # 25ms
    hop_len   = int(sr * 0.010)   # 10ms hop
    frame_rms = []
    for start in range(0, len(audio) - frame_len, hop_len):
        frame = audio[start:start + frame_len]
        frame_rms.append(float(np.sqrt(np.mean(frame ** 2))))
    frame_rms = np.array(frame_rms) if frame_rms else np.array([0.0])

    # ── Global stats ─────────────────────────────────────────────────────────
    overall_rms  = float(np.sqrt(np.mean(audio ** 2)))
    overall_peak = float(np.max(np.abs(audio)))

    # ── Check 1: RMS ─────────────────────────────────────────────────────────
    rms_thr = AUDIO_CONFIG["rms_threshold"]
    rms_ok  = overall_rms > rms_thr

    # ── Check 2: Peak ─────────────────────────────────────────────────────────
    peak_thr = AUDIO_CONFIG["peak_threshold"]
    peak_ok  = overall_peak > peak_thr

    # ── Check 3: Voiced frame ratio ───────────────────────────────────────────
    floor_thr   = AUDIO_CONFIG["frame_energy_threshold"]
    ratio_thr   = AUDIO_CONFIG["speech_ratio_threshold"]
    voiced      = int(np.sum(frame_rms > floor_thr))
    total       = len(frame_rms)
    speech_ratio = voiced / total if total > 0 else 0.0
    ratio_ok    = speech_ratio > ratio_thr

    # ── Check 4: Dynamic range (KEY CHECK) ───────────────────────────────────
    # Real speech: the top 5% of frames are MUCH louder than the bottom 20%.
    # Background noise: all frames are similar energy — low dynamic range.
    p95  = float(np.percentile(frame_rms, 95))   # loudest frames
    p20  = float(np.percentile(frame_rms, 20))   # quietest frames
    dyn_ratio = p95 / (p20 + 1e-9)              # how spiky is the signal?
    dyn_thr   = AUDIO_CONFIG["dynamic_range_threshold"]
    dyn_ok    = dyn_ratio > dyn_thr

    print(f"  📊 Speech check —"
          f" RMS: {overall_rms:.5f} (min {rms_thr}) |"
          f" Peak: {overall_peak:.5f} (min {peak_thr}) |"
          f" Voiced: {speech_ratio*100:.1f}% (min {ratio_thr*100:.0f}%) |"
          f" DynRange: {dyn_ratio:.1f}x (min {dyn_thr}x)")

    # All four must pass
    if not rms_ok:
        return False, f"RMS {overall_rms:.5f} too low (min {rms_thr}) — speak louder"
    if not peak_ok:
        return False, f"Peak {overall_peak:.5f} too low (min {peak_thr}) — speak louder"
    if not ratio_ok:
        return False, (f"Only {speech_ratio*100:.1f}% voiced frames (min {ratio_thr*100:.0f}%) "
                       f"— keep speaking for the full {AUDIO_CONFIG['duration']}s")
    if not dyn_ok:
        return False, (f"Dynamic range {dyn_ratio:.1f}x too low (min {dyn_thr}x) "
                       f"— sounds like background noise, not speech. Speak clearly.")

    return True, "speech detected"


def is_silent(audio: np.ndarray) -> bool:
    ok, _ = check_speech(audio)
    return not ok


def save_audio(audio: np.ndarray, path: Path, sr=None):
    sr = sr or AUDIO_CONFIG["sample_rate"]
    sf.write(str(path), audio, sr)


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(audio))
    return audio / (peak + 1e-9)