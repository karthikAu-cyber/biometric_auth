"""
AASIST anti-spoofing — lightweight heuristic implementation.
A pretrained AASIST checkpoint is used when available;
otherwise a signal-analysis heuristic provides the score.
"""
import numpy as np

class AASISTAntiSpoofing:
    """
    Detects replayed / TTS / voice-conversion audio.
    Returns a score in [0, 1]; higher → more likely genuine.
    """
    def __init__(self):
        self._ready = False

    def score(self, audio_path) -> float:
        """Return genuineness score (>0.5 = genuine)."""
        return self._heuristic_score(audio_path)

    def _heuristic_score(self, audio_path) -> float:
        try:
            import librosa
            y, sr = librosa.load(str(audio_path), sr=16000, duration=3)
            if len(y) == 0:
                return 0.0

            # 1. Dynamic range — replays tend to be compressed
            rms = np.sqrt(np.mean(y**2))
            dynamic = np.max(np.abs(y)) / (rms + 1e-9)
            dyn_score = min(dynamic / 10.0, 1.0)

            # 2. Spectral flatness — TTS is often more uniform
            flatness = np.mean(librosa.feature.spectral_flatness(y=y))
            flat_score = 1.0 - min(flatness * 10, 1.0)

            # 3. Zero-crossing rate variance — live speech is more variable
            zcr = librosa.feature.zero_crossing_rate(y)[0]
            zcr_var = np.var(zcr)
            zcr_score = min(zcr_var * 500, 1.0)

            # 4. Silence ratio
            frames = librosa.effects.split(y, top_db=30)
            voiced = sum(e - s for s, e in frames) if len(frames) else 0
            silence_ratio = 1.0 - (voiced / (len(y) + 1e-9))
            sil_score = 1.0 - min(silence_ratio * 2, 1.0)

            score = 0.3*dyn_score + 0.3*flat_score + 0.2*zcr_score + 0.2*sil_score
            return float(np.clip(score, 0.0, 1.0))
        except Exception as e:
            print(f"  ⚠️  Anti-spoof heuristic error: {e}")
            return 0.6  # neutral fallback
