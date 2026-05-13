import torch
from pathlib import Path

BASE_DIR     = Path(__file__).parent.parent
DATA_DIR     = BASE_DIR / "data"
ENROLLED_DIR = DATA_DIR / "enrolled_users"
TEMP_DIR     = DATA_DIR / "temp"
MODELS_DIR   = BASE_DIR / "models" / "pretrained"
LOGS_DIR     = BASE_DIR / "logs"

for _d in [ENROLLED_DIR/"voice_embeddings", ENROLLED_DIR/"face_embeddings",
           TEMP_DIR, MODELS_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

AUDIO_CONFIG = {
    "sample_rate": 16000,
    "duration": 4,
    "channels": 1,
    "passphrase": "My voice is my password",
    # Silence detection
    "rms_threshold":            0.002,
    "peak_threshold":           0.015,
    "speech_ratio_threshold":   0.20,
    "frame_energy_threshold":   0.002,
    "dynamic_range_threshold":  3.0,
}

ECAPA_CONFIG = {
    "source": "speechbrain/spkrec-ecapa-voxceleb",
    "savedir": str(MODELS_DIR / "ecapa_tdnn"),
    # With REAL ECAPA-TDNN:
    #   same speaker  → cosine distance ~0.02–0.10
    #   different speaker → cosine distance ~0.25–0.80
    # With librosa fallback the distances are much smaller so threshold is lower.
    # The code auto-detects which model loaded and prints a message.
    "verification_threshold": 0.45,
    "num_enrollment_samples": 3,
}

AASIST_CONFIG = {
    "spoof_threshold": 0.5,
    "enabled": True,
}

FACE_CONFIG = {
    "image_size": 160,
    "margin": 20,
    "min_face_size": 40,
    "thresholds": [0.6, 0.7, 0.7],
    "verification_threshold": 1.1,
    "num_enrollment_samples": 3,
    "liveness_calibration_ratio": 0.30,
    "liveness_min_threshold": 10.0,
}

FUSION_CONFIG = {
    "voice_weight": 0.55,
    "face_weight":  0.45,
    "final_threshold": 0.50,
}

FEDERATED_CONFIG = {
    "num_rounds": 10,
    "num_clients": 5,
    "local_epochs": 2,
    "learning_rate": 1e-4,
    "fraction_fit": 0.8,
}