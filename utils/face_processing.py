"""
Camera capture with auto-warmup and liveness calibration.

capture_frame()         — returns best (sharpest) frame after warmup
measure_camera_sharpness() — calibration shot used to set liveness threshold
"""
import cv2
import time
import numpy as np


def _open_camera(camera_index=0):
    """Open camera with DSHOW backend on Windows for faster init."""
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    return cap if cap.isOpened() else None


def _best_frame(cap, n=8, delay=0.05) -> tuple:
    """Read n frames and return the sharpest one."""
    best_frame, best_sharp = None, -1.0
    for _ in range(n):
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(delay)
            continue
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if sharp > best_sharp:
            best_sharp = sharp
            best_frame = frame
        time.sleep(delay)
    return best_frame, best_sharp


def capture_frame(camera_index=0, warmup=2.5):
    """
    Warm up camera, flush stale frames, capture sharpest frame.
    Returns frame (numpy array) or None on failure.
    """
    print(f"  📷 Look directly at the camera… (warming up {warmup:.0f}s)")
    cap = _open_camera(camera_index)
    if cap is None:
        print("  ❌ Camera not accessible")
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

    time.sleep(warmup)

    # Flush stale / auto-exposure settling frames
    for _ in range(15):
        cap.read()

    frame, sharpness = _best_frame(cap, n=8)
    cap.release()
    cv2.destroyAllWindows()

    if frame is None:
        print("  ❌ Could not capture a valid frame.")
        return None

    brightness = float(np.mean(frame))
    if brightness < 10.0:
        print(f"  ❌ Frame too dark (brightness {brightness:.1f}) — improve lighting.")
        return None

    return frame


def measure_camera_sharpness(camera_index=0, warmup=1.5) -> float:
    """
    Quick calibration shot — returns Laplacian variance of best frame.
    Used to set liveness threshold relative to this camera's actual output.
    """
    cap = _open_camera(camera_index)
    if cap is None:
        return 0.0
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    time.sleep(warmup)
    for _ in range(10):
        cap.read()
    _, sharpness = _best_frame(cap, n=5)
    cap.release()
    cv2.destroyAllWindows()
    return sharpness if sharpness > 0 else 0.0


def multi_frame_liveness_check(camera_index=0, num_frames=12, capture_secs=2.0):
    """
    Capture multiple frames and detect photo/screen attacks.

    Returns (is_live: bool, reason: str, best_frame: ndarray or None).

    Checks:
      1. Motion variance — real faces have micro-movements; photos are static
      2. Screen moiré   — phone/laptop screens produce high-freq texture patterns
      3. Color bands    — screens have abnormal saturation distributions
    """
    cap = _open_camera(camera_index)
    if cap is None:
        return False, "Camera not accessible", None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Warm-up and flush stale frames
    time.sleep(1.0)
    for _ in range(10):
        cap.read()

    # ── Capture frames ────────────────────────────────────────────────────────
    delay = capture_secs / num_frames
    frames = []
    for _ in range(num_frames):
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append(frame)
        time.sleep(delay)

    cap.release()
    cv2.destroyAllWindows()

    if len(frames) < 6:
        return False, "Could not capture enough frames", None

    # ── Pick best (sharpest) frame ────────────────────────────────────────────
    sharpness = []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        sharpness.append(cv2.Laplacian(g, cv2.CV_64F).var())
    best_idx = int(np.argmax(sharpness))
    best_frame = frames[best_idx]

    # ── Check 1: Motion variance (micro-movements) ───────────────────────────
    # Compare consecutive frames — real faces shift slightly, photos don't
    diffs = []
    for i in range(1, len(frames)):
        g1 = cv2.cvtColor(frames[i-1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        g2 = cv2.cvtColor(frames[i],   cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff = np.mean(np.abs(g2 - g1))
        diffs.append(diff)

    motion_var  = float(np.var(diffs))
    motion_mean = float(np.mean(diffs))
    # Real face: motion_mean > 0.5, motion_var > 0.02
    # Photo on screen: motion_mean ~ 0.1-0.3, motion_var ~ 0.001-0.01
    MOTION_MEAN_THR = 0.4
    MOTION_VAR_THR  = 0.01

    print(f"  🔍 Motion       : mean={motion_mean:.3f} (min {MOTION_MEAN_THR}), "
          f"var={motion_var:.4f} (min {MOTION_VAR_THR})")

    if motion_mean < MOTION_MEAN_THR and motion_var < MOTION_VAR_THR:
        return False, (f"No natural movement detected (motion {motion_mean:.3f}, "
                       f"var {motion_var:.4f}) — possible photo/screen attack"), best_frame

    # ── Check 2: Screen moiré / high-frequency texture ───────────────────────
    # Phone screens produce periodic high-frequency patterns from pixel grids
    gray = cv2.cvtColor(best_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    f_transform = np.fft.fft2(gray)
    f_shift = np.fft.fftshift(f_transform)
    magnitude = np.log1p(np.abs(f_shift))

    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    # High-freq region = outer 20% of spectrum
    mask = np.zeros_like(magnitude, dtype=bool)
    for y in range(h):
        for x in range(w):
            dist = np.sqrt((y - cy)**2 + (x - cx)**2)
            if dist > min(cy, cx) * 0.8:
                mask[y, x] = True

    hf_energy = float(np.mean(magnitude[mask])) if mask.any() else 0.0
    total_energy = float(np.mean(magnitude))
    hf_ratio = hf_energy / (total_energy + 1e-9)

    MOIRE_THR = 0.97
    print(f"  🔍 HF texture   : ratio={hf_ratio:.3f} (max {MOIRE_THR})")

    # Only fail on moiré if motion is ALSO low (strong motion = clearly live)
    if hf_ratio > MOIRE_THR and motion_mean < 1.5:
        return False, (f"Screen moiré pattern detected (HF ratio {hf_ratio:.3f}) "
                       f"— possible screen/photo attack"), best_frame

    # ── Check 3: Color saturation analysis ───────────────────────────────────
    # Screens tend to have abnormally uniform or over-saturated colors
    hsv = cv2.cvtColor(best_frame, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    sat_std = float(np.std(sat))

    SAT_STD_MIN = 15.0
    print(f"  🔍 Color spread : sat_std={sat_std:.1f} (min {SAT_STD_MIN})")

    # Only fail on color if motion is ALSO low
    if sat_std < SAT_STD_MIN and motion_mean < 1.5:
        return False, (f"Abnormal color distribution (sat_std {sat_std:.1f}) "
                       f"— possible screen attack"), best_frame

    return True, "Live face detected", best_frame


def _detect_eyes_in_face(frame, face_cascade, eye_cascade):
    """
    Detect eyes within the face region only (reduces false positives).
    Returns (n_eyes, face_found).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=5, minSize=(80, 80)
    )
    if len(faces) == 0:
        return 0, False

    # Take largest face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    # Eyes are in the upper 60% of the face
    roi = gray[y:y + int(h * 0.6), x:x + w]

    eyes = eye_cascade.detectMultiScale(
        roi, scaleFactor=1.1, minNeighbors=4, minSize=(15, 15)
    )
    return len(eyes), True


def blink_challenge(camera_index=0, max_wait=6.0):
    """
    Interactive blink challenge to defeat PHOTO and VIDEO replay attacks.

    Uses face detection + eye detection within face region.
    A photo's eyes never close, so blink prompt always fails.

    Flow:
      1. Verify face + eyes are detected
      2. Hold eyes open for 2s (defeats constant-blink videos)
      3. Random delay, then prompt "BLINK NOW!"
      4. Detect eyes disappear within face (actual blink)
      5. Detect eyes reappear

    Returns (passed: bool, reason: str).
    """
    import random

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"
    )

    cap = _open_camera(camera_index)
    if cap is None:
        return False, "Camera not accessible"

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Warm up
    time.sleep(0.5)
    for _ in range(8):
        cap.read()

    # ── Step 1: Confirm face + eyes are detected ─────────────────────────────
    print("  👁️  Checking face and eyes are visible…")
    eyes_seen = False
    for _ in range(25):
        ret, frame = cap.read()
        if ret and frame is not None:
            n_eyes, face_ok = _detect_eyes_in_face(frame, face_cascade, eye_cascade)
            if face_ok and n_eyes >= 2:
                eyes_seen = True
                break
        time.sleep(0.1)

    if not eyes_seen:
        cap.release()
        cv2.destroyAllWindows()
        return False, "Could not detect face with open eyes — look directly at the camera"

    # ── Step 2: Sustained eyes-open check (defeats constant-blink videos) ─────
    print("  👁️  Keep eyes OPEN for 2 seconds…")
    open_count = 0
    total_checks = 0
    start = time.time()
    while time.time() - start < 2.0:
        ret, frame = cap.read()
        if ret and frame is not None:
            total_checks += 1
            n_eyes, face_ok = _detect_eyes_in_face(frame, face_cascade, eye_cascade)
            if face_ok and n_eyes >= 2:
                open_count += 1
        time.sleep(0.1)

    open_ratio = open_count / max(total_checks, 1)
    if open_ratio < 0.50:
        cap.release()
        cv2.destroyAllWindows()
        return False, (f"Eyes not consistently open ({open_ratio*100:.0f}% of frames) "
                       f"— possible video with blinking")

    # ── Step 3: Random delay, then prompt blink ───────────────────────────────
    wait = random.uniform(1.0, 2.5)
    time.sleep(wait)
    print("  👀  *** BLINK NOW! ***  (close eyes firmly for a moment)")

    # ── Step 4: Detect blink (eyes disappear from face region) ────────────────
    # A photo's eyes are always visible — they never disappear.
    # n_eyes < 2 = blink detected (allows for 1 eye false-positive)
    blink_detected = False
    start = time.time()
    while time.time() - start < 3.0:
        ret, frame = cap.read()
        if ret and frame is not None:
            n_eyes, face_ok = _detect_eyes_in_face(frame, face_cascade, eye_cascade)
            # Face must still be there, but eyes gone = blink
            if face_ok and n_eyes < 2:
                blink_detected = True
                break
        time.sleep(0.02)  # fast polling — blinks are ~200ms

    if not blink_detected:
        cap.release()
        cv2.destroyAllWindows()
        return False, "No blink detected — eyes stayed open (possible photo attack)"

    # ── Step 5: Eyes reopen ───────────────────────────────────────────────────
    eyes_reopened = False
    start = time.time()
    while time.time() - start < 2.0:
        ret, frame = cap.read()
        if ret and frame is not None:
            n_eyes, face_ok = _detect_eyes_in_face(frame, face_cascade, eye_cascade)
            if face_ok and n_eyes >= 2:
                eyes_reopened = True
                break
        time.sleep(0.05)

    cap.release()
    cv2.destroyAllWindows()

    if not eyes_reopened:
        return False, "Eyes did not reopen after blink — keep looking at camera"

    return True, "Blink challenge passed"


def save_frame(frame: np.ndarray, path) -> bool:
    return cv2.imwrite(str(path), frame)

