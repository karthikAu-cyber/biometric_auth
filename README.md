# Adaptive Multi-Modal Biometric Authentication System

A highly secure, multi-modal biometric authentication system that requires both **Voice** and **Face** verification to grant access. It features a strict 5-gate security pipeline including silence detection, anti-spoofing, and interactive liveness checks to prevent replay attacks.

---

## 🚀 How to Install and Run

### Step 1 — Clone the Repository and Setup Virtual Environment (One Time Only)
Open your terminal and run these commands to download the code and install all the required dependencies.

```powershell

# Clone the repository
git clone https://github.com/YOUR-USERNAME/biometric_auth.git
cd biometric_auth

# Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate

# Install the required dependencies
pip install --upgrade pip
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cpu
pip install "numpy<2"
pip install -r requirements.txt


Step 2 — Activate the Environment (Every time you open a new terminal)
Before running the project, always make sure your virtual environment is active.

powershell
cd biometric_auth
venv\Scripts\activate



Step 3 — Enroll a New User
To use the system, you must first register your face and voice.

powershell
python enroll.py
Enter a User ID (e.g. karthik).
Record 3 voice samples — say "My voice is my password" clearly each time.
Capture 3 face photos — look straight at the camera each time.
Note: Silence, blurry photos, or bad lighting will be rejected automatically. You will be asked to try again.



Step 4 — Authenticate
Once enrolled, you can test the authentication pipeline.

powershell
python authenticate.py
Enter your User ID.
Say the passphrase clearly.
Look at the camera and complete the blink challenge.
All 5 security gates must pass independently, or access is denied immediately.



📂 Project Structure
text
biometric_auth/
├── authenticate.py          ← Run this script to log in / authenticate
├── enroll.py                ← Run this script to register a new user
├── requirements.txt         ← List of all Python dependencies
├── .gitignore               ← Hides venv and sensitive biometric data from GitHub
├── README.md                ← Project documentation
│
├── config/
│   └── config.py            ← All security thresholds and settings
│
├── models/
│   ├── ecapa_tdnn.py        ← Voice embedding extractor
│   ├── aasist.py            ← Voice Anti-spoofing detector
│   └── face_recognition_model.py  ← FaceNet face verifier
│
├── utils/
│   ├── audio_processing.py  ← Microphone recording and silence detection
│   └── face_processing.py   ← Camera capture, blink challenge, liveness check
│
└── data/                    ← Local database (ignored by Git for privacy)
    ├── enrolled_users/      ← Stored biometric templates and hashed passwords
    └── temp/                ← Temporary cache for active authentication frames


🔐 Security Gates (Authentication Pipeline)
Gate	Check	Fail =
1	Silence detection	DENIED — no speech
2	Anti-spoofing	DENIED — replay/synthetic voice
3	Speaker match	DENIED — wrong person's voice
4	Face liveness	DENIED — blurry / photo / video attack
5	Face match	DENIED — wrong person's face
(There is no score fusion — one single failure results in an immediate denial).

🛠️ Troubleshooting
Problem	Fix
Silence rejected despite speaking	Speak louder and get closer to your microphone.
Voice match fails repeatedly	    Re-enroll your profile. Ensure you speak clearly and consistently.
Face liveness fails	                Improve the lighting in your room and hold your head still.
Camera returns a black frame        Wait for the camera to warm up or check your USB connection.
SpeechBrain symlink error	        This is normal on Windows — the system will automatically use the librosa fallback.
