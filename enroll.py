#!/usr/bin/env python3
"""
Adaptive Multi-Modal Biometric Enrollment
==========================================
Enrolls a user's password, voice, and face templates.

ENROLLMENT RULES:
  - Backup password is enrolled first (for voice-failure fallback)
  - Silence is strictly rejected — user MUST speak
  - If silent, system asks again (up to max_attempts)
  - Face must pass liveness check (not blurry / dark)
  - If face fails, system asks again
  - Need at least 2 valid samples of each to complete enrollment
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import pickle
import hashlib
import numpy as np

from config.config import (ENROLLED_DIR, TEMP_DIR, AUDIO_CONFIG,
                            ECAPA_CONFIG, FACE_CONFIG, AASIST_CONFIG)
from models.ecapa_tdnn import ECAPASpeakerVerifier
from models.aasist import AASISTAntiSpoofing
from models.face_recognition_model import FaceRecognitionModel
from utils.audio_processing import record_audio, save_audio, check_speech
from utils.face_processing import (capture_frame, save_frame,
                                   measure_camera_sharpness)

SEP = "─" * 70

print("=" * 70)
print("🛡️   ADAPTIVE MULTI-MODAL BIOMETRIC ENROLLMENT")
print("     Password + Voice + Face")
print("=" * 70)

user_id = input("👤  Enter User ID: ").strip()
if not user_id:
    print("❌  User ID cannot be empty.")
    sys.exit(1)

voice_dir    = ENROLLED_DIR / "voice_embeddings"
face_dir     = ENROLLED_DIR / "face_embeddings"
password_dir = ENROLLED_DIR / "passwords"
voice_dir.mkdir(parents=True, exist_ok=True)
face_dir.mkdir(parents=True, exist_ok=True)
password_dir.mkdir(parents=True, exist_ok=True)

# ── Duplicate enrollment check ────────────────────────────────────────────────
existing_voice = (voice_dir / f"{user_id}.pkl").exists()
existing_face  = (face_dir  / f"{user_id}.pkl").exists()
if existing_voice or existing_face:
    print(f"\n  ⚠️  User '{user_id}' is already enrolled!")
    answer = input("  Do you want to overwrite the existing enrollment? (y/N): ").strip().lower()
    if answer != "y":
        print("  ↩️  Enrollment cancelled. Existing data preserved.")
        sys.exit(0)
    print(f"  🔄  Will overwrite enrollment for '{user_id}'.\n")

# ══════════════════════════════════════════════════════════════════════════════
# PASSWORD ENROLLMENT (backup for voice failure)
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("🔑  BACKUP PASSWORD ENROLLMENT")
print("    This password is used as fallback when voice authentication fails")
print("    (e.g., due to throat infection or voice change).")
print(SEP)

while True:
    password  = input("  Enter backup password: ")
    confirm   = input("  Confirm password:      ")
    if not password or len(password) < 4:
        print("  ❌  Password must be at least 4 characters.")
        continue
    if password != confirm:
        print("  ❌  Passwords do not match. Try again.")
        continue
    break

# Store as salted SHA-256 hash
salt = os.urandom(16)
pw_hash = hashlib.sha256(salt + password.encode()).hexdigest()
with open(password_dir / f"{user_id}.pkl", "wb") as f:
    pickle.dump({"salt": salt, "hash": pw_hash}, f)
print("  ✅  Backup password saved (stored as salted SHA-256 hash)")

verifier     = ECAPASpeakerVerifier()
antispoofing = AASISTAntiSpoofing()
face_model   = FaceRecognitionModel()

# ══════════════════════════════════════════════════════════════════════════════
# VOICE ENROLLMENT
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print(f"🎙️   VOICE ENROLLMENT")
print(f"     Say clearly: \"{AUDIO_CONFIG['passphrase']}\"")
print(f"     Silence will be rejected — you must speak every time.")
print(SEP)

n_needed     = ECAPA_CONFIG["num_enrollment_samples"]
MAX_ATTEMPTS = n_needed + 5   # allow several retries
voice_embeddings = []
attempt = 0

while len(voice_embeddings) < n_needed:
    attempt += 1
    if attempt > MAX_ATTEMPTS:
        print(f"\n❌  Too many failed attempts ({MAX_ATTEMPTS}). Enrollment aborted.")
        print("    Make sure your microphone is working and you speak clearly.")
        sys.exit(1)

    print(f"\n  Sample {len(voice_embeddings)+1}/{n_needed}  (attempt {attempt}/{MAX_ATTEMPTS})")
    input("  Press ENTER then speak immediately…")
    audio = record_audio(prompt="🎤 Speak NOW!")

    # ── Silence check ────────────────────────────────────────────────────────
    speech_ok, reason = check_speech(audio)
    if not speech_ok:
        print(f"  ❌  No speech detected — {reason}")
        print(f"  ↩️   Please try again. Speak loudly and clearly.")
        continue

    tmp_path = TEMP_DIR / f"enroll_voice_{attempt}.wav"
    save_audio(audio, tmp_path)

    # ── Anti-spoofing ────────────────────────────────────────────────────────
    if AASIST_CONFIG["enabled"]:
        score  = antispoofing.score(tmp_path)
        passed = score >= AASIST_CONFIG["spoof_threshold"]
        print(f"  Anti-spoofing : {'✅ PASSED' if passed else '❌ FAILED'}  (score {score:.3f})")
        if not passed:
            print("  ↩️   Possible synthetic/replayed audio — please try again.")
            continue

    # ── Extract embedding ────────────────────────────────────────────────────
    emb = verifier.extract_embedding(tmp_path)
    if emb is None:
        print("  ❌  Could not extract voice features — try again.")
        continue

    voice_embeddings.append(emb)
    print(f"  ✅  Voice sample {len(voice_embeddings)}/{n_needed} accepted")

if len(voice_embeddings) < 2:
    print("❌  Not enough valid voice samples. Enrollment failed.")
    sys.exit(1)

avg_voice = np.mean(voice_embeddings, axis=0)
avg_voice /= (np.linalg.norm(avg_voice) + 1e-9)
with open(voice_dir / f"{user_id}.pkl", "wb") as f:
    pickle.dump(avg_voice, f)
print(f"\n  💾  Voice template saved  ({len(voice_embeddings)} samples averaged)")

# ══════════════════════════════════════════════════════════════════════════════
# FACE ENROLLMENT
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("😎  FACE ENROLLMENT")
print("    Look directly at the camera — dark or blurry frames are rejected.")
print(SEP)

# Auto-calibrate liveness threshold from a test shot
print("\n  🔧 Calibrating camera…")
cam_sharp    = measure_camera_sharpness()
liveness_thr = max(FACE_CONFIG["liveness_min_threshold"],
                   cam_sharp * FACE_CONFIG["liveness_calibration_ratio"])
print(f"  📷 Camera sharpness: {cam_sharp:.1f} → liveness threshold: {liveness_thr:.1f}")

n_needed     = FACE_CONFIG["num_enrollment_samples"]
MAX_ATTEMPTS = n_needed + 5
face_embeddings = []
attempt = 0

while len(face_embeddings) < n_needed:
    attempt += 1
    if attempt > MAX_ATTEMPTS:
        print(f"\n❌  Too many failed face attempts ({MAX_ATTEMPTS}). Enrollment aborted.")
        print("    Ensure good lighting and look directly at the camera.")
        sys.exit(1)

    print(f"\n  Sample {len(face_embeddings)+1}/{n_needed}  (attempt {attempt}/{MAX_ATTEMPTS})")
    input("  Press ENTER then look at the camera…")
    frame = capture_frame()

    if frame is None:
        print("  ❌  Camera capture failed — check connection and lighting.")
        print("  ↩️   Please try again.")
        continue

    tmp_path = TEMP_DIR / f"enroll_face_{attempt}.jpg"
    save_frame(frame, tmp_path)

    # ── Liveness check ───────────────────────────────────────────────────────
    alive, sharp = FaceRecognitionModel.liveness_check(tmp_path, threshold=liveness_thr)
    print(f"  Liveness : {'✅ PASSED' if alive else '❌ FAILED'}  "
          f"(sharpness {sharp:.1f}, min {liveness_thr:.1f})")
    if not alive:
        print("  ❌  Image too blurry or too dark.")
        print("  ↩️   Ensure good lighting, hold still, and try again.")
        continue

    # ── Extract embedding ────────────────────────────────────────────────────
    emb = face_model.extract_embedding(tmp_path)
    if emb is None:
        print("  ❌  No face detected — look directly at the camera.")
        print("  ↩️   Please try again.")
        continue

    face_embeddings.append(emb)
    print(f"  ✅  Face sample {len(face_embeddings)}/{n_needed} accepted")

if len(face_embeddings) < 2:
    print("❌  Not enough valid face samples. Enrollment failed.")
    sys.exit(1)

avg_face = np.mean(face_embeddings, axis=0)
avg_face /= (np.linalg.norm(avg_face) + 1e-9)
with open(face_dir / f"{user_id}.pkl", "wb") as f:
    pickle.dump(avg_face, f)
print(f"\n  💾  Face template saved  ({len(face_embeddings)} samples averaged)")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("🎉  ENROLLMENT COMPLETE")
print("=" * 70)
print(f"  👤  User ID  : {user_id}")
print(f"  🔑  Password : ✅ saved (hashed)")
print(f"  🎤  Voice    : {len(voice_embeddings)}/{ECAPA_CONFIG['num_enrollment_samples']} samples ✅")
print(f"  😎  Face     : {len(face_embeddings)}/{FACE_CONFIG['num_enrollment_samples']} samples  ✅")
print(f"\n  Normal auth:   Voice + Face")
print(f"  Fallback auth: Password + Face (if voice fails)")
print(f"\n  Run:  python authenticate.py")
print("=" * 70)
