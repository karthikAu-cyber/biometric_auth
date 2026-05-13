"""
ECAPA-TDNN speaker verification using SpeechBrain 0.5.16.
Loads from local models/pretrained/ecapa_tdnn folder — no internet needed.
"""
import numpy as np
import warnings
warnings.filterwarnings("ignore")


class ECAPASpeakerVerifier:
    def __init__(self):
        self._model  = None
        self._sf     = None
        self._torch  = None
        self._device = None

    @property
    def using_fallback(self):
        return self._model == "fallback"

    def _load(self):
        if self._model is not None:
            return
        try:
            import torch, soundfile as _sf

            # --- Patch torchaudio if list_audio_backends is missing ----------
            try:
                import torchaudio
                if not hasattr(torchaudio, "list_audio_backends"):
                    torchaudio.list_audio_backends = lambda: ["soundfile"]
            except ImportError:
                pass

            # --- SpeechBrain ≥1.0 moved pretrained → inference ---------------
            try:
                from speechbrain.inference import EncoderClassifier
            except (ImportError, ModuleNotFoundError):
                from speechbrain.pretrained import EncoderClassifier

            print("  ⏳ Loading ECAPA-TDNN from local model files…")
            self._model = EncoderClassifier.from_hparams(
                source="models/pretrained/ecapa_tdnn",
                savedir="models/pretrained/ecapa_tdnn",
                run_opts={"device": "cpu"},
            )
            self._torch  = torch
            self._sf     = _sf
            self._device = "cpu"
            print("  ✅ ECAPA-TDNN loaded — real speaker verification active")

        except Exception as e:
            print(f"  ❌ ECAPA load failed: {e}")
            print("  ⚠️  Using librosa fallback — speaker rejection will be weaker")
            self._model = "fallback"

    def extract_embedding(self, audio_path, target_dim=None):
        self._load()
        if self._model == "fallback":
            emb = self._librosa_embedding(audio_path)
        else:
            emb = self._speechbrain_embedding(audio_path)
        if emb is None:
            return None
        if target_dim is not None and len(emb) != target_dim:
            emb = self._resize(emb, target_dim)
        norm = np.linalg.norm(emb)
        if norm < 1e-9:
            return None
        return (emb / norm).astype(np.float32)

    def _speechbrain_embedding(self, audio_path):
        try:
            data, fs = self._sf.read(str(audio_path), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            if fs != 16000:
                new_len = int(len(data) * 16000 / fs)
                data = np.interp(
                    np.linspace(0, len(data)-1, new_len),
                    np.arange(len(data)), data).astype("float32")
            signal = self._torch.tensor(data).unsqueeze(0).to(self._device)
            with self._torch.no_grad():
                emb = self._model.encode_batch(signal).squeeze().cpu().numpy()
            return (emb / (np.linalg.norm(emb) + 1e-9)).astype(np.float32)
        except Exception as e:
            print(f"  ❌ ECAPA inference error: {e}")
            return self._librosa_embedding(audio_path)

    def _librosa_embedding(self, audio_path):
        try:
            import librosa
            y, sr = librosa.load(str(audio_path), sr=16000, duration=6)
            if len(y) < sr * 0.5:
                return None
            feats = []
            mfcc   = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
            delta  = librosa.feature.delta(mfcc)
            delta2 = librosa.feature.delta(mfcc, order=2)
            feats += [np.mean(mfcc,1), np.std(mfcc,1),
                      np.mean(delta,1), np.mean(delta2,1)]
            f0, vf, _ = librosa.pyin(y, fmin=librosa.note_to_hz('C2'),
                                     fmax=librosa.note_to_hz('C7'), sr=sr)
            f0v = f0[vf] if vf is not None and vf.any() else np.array([100.0])
            feats.append(np.array([
                np.mean(f0v), np.std(f0v), np.median(f0v),
                np.percentile(f0v, 25), np.percentile(f0v, 75),
                float(np.sum(vf)/len(vf)) if vf is not None else 0.0,
            ]))
            feats.append(np.mean(librosa.feature.spectral_contrast(y=y,sr=sr),axis=1))
            feats.append(np.mean(librosa.feature.chroma_stft(y=y,sr=sr),axis=1))
            feat_vec = np.concatenate([f.flatten() for f in feats])
            feat_vec = (feat_vec[:256] if len(feat_vec)>=256
                       else np.pad(feat_vec,(0,256-len(feat_vec))))
            std = np.std(feat_vec)
            if std > 1e-9:
                feat_vec = (feat_vec - np.mean(feat_vec)) / std
            norm = np.linalg.norm(feat_vec)
            if norm < 1e-9:
                return None
            return (feat_vec / norm).astype(np.float32)
        except Exception as e:
            print(f"  ❌ Librosa embedding error: {e}")
            return None

    @staticmethod
    def _resize(emb, target_dim):
        return np.interp(
            np.linspace(0, len(emb)-1, target_dim),
            np.arange(len(emb)), emb).astype(np.float32)

    @staticmethod
    def cosine_distance(a, b):
        if len(a) != len(b):
            if len(a) > len(b):
                a = ECAPASpeakerVerifier._resize(a, len(b))
            else:
                b = ECAPASpeakerVerifier._resize(b, len(a))
        return float(1.0 - np.dot(a,b) /
                     (np.linalg.norm(a)*np.linalg.norm(b)+1e-9))

    @staticmethod
    def cosine_similarity(a, b):
        return 1.0 - ECAPASpeakerVerifier.cosine_distance(a, b)