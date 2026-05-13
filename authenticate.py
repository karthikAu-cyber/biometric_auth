#!/usr/bin/env python3
"""
Adaptive Multi-Modal Biometric Authentication
=============================================

STRICT GATE PIPELINE — every gate must pass independently.
Any single failure = immediate ACCESS DENIED. No exceptions.

  PRIMARY MODE (Voice + Face):
    Gate 1 — Silence check     : RMS + peak + voiced-frame ratio
    Gate 2 — Anti-spoofing     : detect replay / TTS / synthetic voice
    Gate 3 — Speaker match     : cosine distance vs your enrolled voice
    Gate 4a — Face liveness    : multi-frame motion + moiré + color
    Gate 4b — Blur check       : Laplacian sharpness
    Gate 4c — Blink challenge  : interactive blink-on-command
    Gate 5 — Face match        : L2 distance vs your enrolled face

  FALLBACK MODE (Password + Face) — when voice fails:
    Gate A — Password match    : salted SHA-256 hash verification
    Gate 4a–4c — Face liveness : same as primary
    Gate 5 — Face match        : same as primary

Fallback is offered only when voice authentication fails
(e.g., throat infection, voice change).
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
                                   measure_camera_sharpness,
                                   multi_frame_liveness_check,
                                   blink_challenge)

SEP = "─" * 70

# ── Helpers ───────────────────────────────────────────────────────────────────
def print_result(user_id, granted, reason="", mode="primary"):
    print("\n" + "=" * 70)
    print("🏆  AUTHENTICATION RESULT")
    print("=" * 70)
    print(f"  👤  User : {user_id}")
    if granted:
        if mode == "primary":
            print("  🎤  Voice : ✅ PASSED")
        else:
            print("  🔑  Password : ✅ PASSED  (fallback mode)")
        print("  😎  Face  : ✅ PASSED")
        print()
        print("  🎉  FINAL DECISION :  ✅  ACCESS GRANTED")
        if mode == "fallback":
            print("  ℹ️   Authenticated via PASSWORD + FACE fallback")
    else:
        print()
        print("  🚫  FINAL DECISION :  ❌  ACCESS DENIED")
        print(f"  ❗  Reason         :  {reason}")
    print("=" * 70)

def deny(user_id, reason):
    print_result(user_id, granted=False, reason=reason)
    sys.exit(1)

# ── Banner ────────────────────────────────────────────────────────────────────
print("=" * 70)
print("🔐  ADAPTIVE MULTI-MODAL BIOMETRIC AUTHENTICATION")
print("     Voice + Face — BOTH must independently pass")
print("=" * 70)

user_id = input("👤  Enter User ID: ").strip()
if not user_id:
    print("❌  User ID cannot be empty.")
    sys.exit(1)

# ── Load enrolled templates ───────────────────────────────────────────────────
voice_file = ENROLLED_DIR / "voice_embeddings" / f"{user_id}.pkl"
face_file  = ENROLLED_DIR / "face_embeddings"  / f"{user_id}.pkl"

if not voice_file.exists() or not face_file.exists():
    print(f"\n❌  User '{user_id}' not enrolled.")
    print("    Run:  python enroll.py")
    sys.exit(1)

with open(voice_file, "rb") as f:
    voice_template = pickle.load(f)
with open(face_file, "rb") as f:
    face_template = pickle.load(f)
print(f"  ✅  Templates loaded for '{user_id}'")

verifier     = ECAPASpeakerVerifier()
antispoofing = AASISTAntiSpoofing()
face_model   = FaceRecognitionModel()

# ══════════════════════════════════════════════════════════════════════════════
# GATES 1–3 : VOICE
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print(f"🎙️   STEP 1 / 2 — VOICE AUTHENTICATION")
print(f"     Say: \"{AUDIO_CONFIG['passphrase']}\"")
print(SEP)

input("  Press ENTER then speak immediately…")
audio = record_audio(prompt="🎤 Speak NOW!")

# ── Gate 1: silence ───────────────────────────────────────────────────────────
speech_ok, reason = check_speech(audio)
if not speech_ok:
    deny(user_id, f"No speech detected — {reason}. You must speak the passphrase.")

tmp_voice = TEMP_DIR / "auth_voice.wav"
save_audio(audio, tmp_voice)

# ── Gate 2: anti-spoofing ─────────────────────────────────────────────────────
if AASIST_CONFIG["enabled"]:
    spoof_score = antispoofing.score(tmp_voice)
    passed      = spoof_score >= AASIST_CONFIG["spoof_threshold"]
    print(f"  Anti-spoofing : {'✅ PASSED' if passed else '❌ FAILED'}  "
          f"(score {spoof_score:.3f}, min {AASIST_CONFIG['spoof_threshold']})")
    if not passed:
        deny(user_id,
             f"Anti-spoofing failed (score {spoof_score:.3f}) — "
             "possible replay or synthetic voice detected.")

# ── Gate 3: speaker match ─────────────────────────────────────────────────────
voice_emb = verifier.extract_embedding(tmp_voice)
if voice_emb is None:
    deny(user_id, "Voice embedding extraction failed — recording may be corrupted.")

dist       = ECAPASpeakerVerifier.cosine_distance(voice_emb, voice_template)
thr        = ECAPA_CONFIG["verification_threshold"]
voice_pass = dist <= thr
print(f"  Speaker match : {'✅ PASSED' if voice_pass else '❌ FAILED'}  "
      f"(distance {dist:.4f}, max allowed {thr})")

if not voice_pass:
    print(f"  ❌  Voice FAILED (distance {dist:.4f} > threshold {thr})")
    print()
    print(f"{SEP}")
    print("🔑  VOICE FAILED — FALLBACK: Password + Face")
    print("    If your voice has changed (illness, etc.), you can")
    print("    authenticate with your backup password + face instead.")
    print(SEP)

    use_fallback = input("  Use password fallback? (y/N): ").strip().lower()
    if use_fallback != "y":
        deny(user_id,
             f"Voice does not match (distance {dist:.4f} > threshold {thr}). "
             "Wrong speaker or unclear speech.")

    # ── Load stored password hash ─────────────────────────────────────────
    pw_file = ENROLLED_DIR / "passwords" / f"{user_id}.pkl"
    if not pw_file.exists():
        deny(user_id,
             "No backup password enrolled. Cannot use fallback. "
             "Re-enroll with:  python enroll.py")

    with open(pw_file, "rb") as f:
        pw_data = pickle.load(f)

    # ── Verify password ───────────────────────────────────────────────────
    password = input("  Enter backup password: ")
    pw_hash  = hashlib.sha256(pw_data["salt"] + password.encode()).hexdigest()
    if pw_hash != pw_data["hash"]:
        deny(user_id, "Backup password incorrect.")

    print("  🔑  Password : ✅ PASSED")
    print("  ✅  Fallback authentication — proceeding to face verification")
    auth_mode = "fallback"
else:
    # ── Fallback security check ───────────────────────────────────────────
    if verifier.using_fallback:
        print("  ⚠️  WARNING: ECAPA-TDNN not loaded — using weak librosa fallback.")
        print("     Speaker verification is UNRELIABLE in this mode.")
        print("     Fix: activate your venv and run  pip install -r requirements.txt")
    print("  ✅  Voice PASSED")
    auth_mode = "primary"

# ══════════════════════════════════════════════════════════════════════════════
# GATES 4–5 : FACE
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("😎  STEP 2 / 2 — FACE AUTHENTICATION")
print("     Look at the camera and stay still but natural.")
print(SEP)

input("  Press ENTER then look at the camera…")

# ── Gate 4a: Multi-frame liveness (motion + texture + color) ─────────────────
print("  📷 Analyzing liveness (hold still ~3s, look at camera)…")
is_live, live_reason, frame = multi_frame_liveness_check()

if frame is None:
    deny(user_id, "Camera capture failed — check connection and lighting.")

tmp_face = TEMP_DIR / "auth_face.jpg"
save_frame(frame, tmp_face)

print(f"  Liveness      : {'✅ PASSED' if is_live else '❌ FAILED'}  ({live_reason})")
if not is_live:
    deny(user_id,
         f"Liveness FAILED — {live_reason}. "
         "Use your real face, not a photo or screen.")

# ── Gate 4b: Blur check (still useful for very blurry frames) ────────────────
alive, sharp = FaceRecognitionModel.liveness_check(tmp_face, threshold=30.0)
print(f"  Sharpness     : {'✅ PASSED' if alive else '❌ FAILED'}  "
      f"(score {sharp:.1f}, min 30.0)")
if not alive:
    deny(user_id,
         f"Image too blurry (sharpness {sharp:.1f}) — hold still and ensure good lighting.")

# ── Gate 4c: Blink challenge (defeats video replay) ──────────────────────────
print("  🫣  Blink challenge — follow the prompt…")
blink_pass, blink_reason = blink_challenge()
print(f"  Blink test    : {'✅ PASSED' if blink_pass else '❌ FAILED'}  ({blink_reason})")
if not blink_pass:
    deny(user_id,
         f"Blink challenge FAILED — {blink_reason}. "
         "Possible video replay attack.")

# ── Gate 5: face match ────────────────────────────────────────────────────────
face_emb = face_model.extract_embedding(tmp_face)
if face_emb is None:
    deny(user_id, "No face detected — look directly at the camera.")

dist      = FaceRecognitionModel.l2_distance(face_emb, face_template)
thr       = FACE_CONFIG["verification_threshold"]
face_pass = dist <= thr
print(f"  Face match    : {'✅ PASSED' if face_pass else '❌ FAILED'}  "
      f"(distance {dist:.4f}, max allowed {thr})")

if not face_pass:
    deny(user_id,
         f"Face does not match (distance {dist:.4f} > threshold {thr}). Wrong person.")

print("  ✅  Face PASSED")

# ══════════════════════════════════════════════════════════════════════════════
# ALL GATES PASSED → GRANT ACCESS
# ══════════════════════════════════════════════════════════════════════════════
print_result(user_id, granted=True, mode=auth_mode)
sys.exit(0)
