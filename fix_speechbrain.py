"""
Run this script ONCE to patch SpeechBrain's fetching code so it works
with newer huggingface_hub versions that removed 'use_auth_token'.
This directly edits the installed SpeechBrain source file.
"""
import os, sys, re

# Find speechbrain fetching.py
venv_lib = os.path.join(os.path.dirname(sys.executable), "..", "Lib", "site-packages")
fetching_path = os.path.normpath(os.path.join(venv_lib, "speechbrain", "utils", "fetching.py"))

if not os.path.exists(fetching_path):
    print(f"❌ Could not find: {fetching_path}")
    sys.exit(1)

with open(fetching_path, "r", encoding="utf-8") as f:
    content = f.read()

if "use_auth_token" not in content:
    print("✅ Already patched — use_auth_token not found in fetching.py")
    sys.exit(0)

# Remove use_auth_token= from the hf_hub_download call
patched = re.sub(r',?\s*use_auth_token\s*=\s*[^,\n)]+', '', content)

with open(fetching_path, "w", encoding="utf-8") as f:
    f.write(patched)

print(f"✅ Patched: {fetching_path}")
print("   Removed 'use_auth_token' from hf_hub_download() call.")
print("   Now run:  python enroll.py")