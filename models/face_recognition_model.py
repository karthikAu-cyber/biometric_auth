"""
FaceNet-based face recognition (facenet-pytorch + MTCNN).
Falls back to OpenCV color/texture histograms if facenet-pytorch is absent.
"""
import numpy as np
import cv2

class FaceRecognitionModel:
    def __init__(self):
        self._mtcnn = None
        self._resnet = None
        self._mode = None

    def _load(self):
        if self._mode is not None:
            return
        try:
            import torch
            from facenet_pytorch import MTCNN, InceptionResnetV1
            from config.config import FACE_CONFIG, DEVICE
            print("  ⏳ Loading FaceNet (MTCNN + InceptionResnetV1)…")
            self._mtcnn = MTCNN(
                image_size=FACE_CONFIG["image_size"],
                margin=FACE_CONFIG["margin"],
                min_face_size=FACE_CONFIG["min_face_size"],
                thresholds=FACE_CONFIG["thresholds"],
                device=DEVICE,
                keep_all=False,
            )
            self._resnet = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)
            self._device = DEVICE
            self._torch = torch
            self._mode = "facenet"
            print("  ✅ FaceNet ready")
        except Exception as e:
            print(f"  ⚠️  facenet-pytorch unavailable, using histogram fallback: {e}")
            self._mode = "fallback"

    def extract_embedding(self, image_path):
        self._load()
        if self._mode == "fallback":
            return self._histogram_embedding(image_path)
        try:
            from PIL import Image
            img = Image.open(str(image_path)).convert("RGB")
            face_tensor = self._mtcnn(img)
            if face_tensor is None:
                print("  ⚠️  No face detected, trying full image")
                face_tensor = self._preprocess_full(img)
            face_tensor = face_tensor.unsqueeze(0).to(self._device)
            with self._torch.no_grad():
                emb = self._resnet(face_tensor).squeeze().cpu().numpy()
            emb /= (np.linalg.norm(emb) + 1e-9)
            return emb.astype(np.float32)
        except Exception as e:
            print(f"  ❌ FaceNet error: {e}")
            return self._histogram_embedding(image_path)

    def _preprocess_full(self, pil_img):
        import torch
        from torchvision import transforms
        from config.config import FACE_CONFIG
        t = transforms.Compose([
            transforms.Resize((FACE_CONFIG["image_size"], FACE_CONFIG["image_size"])),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),
        ])
        return t(pil_img)

    def _histogram_embedding(self, image_path):
        try:
            img = cv2.imread(str(image_path))
            if img is None:
                return None
            img = cv2.resize(img, (224, 224))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            feats = np.hstack([
                cv2.calcHist([img[:,:,c]], [0], None, [32], [0,256]).flatten()
                for c in range(3)
            ] + [
                [cv2.Laplacian(gray, cv2.CV_64F).var(),
                 cv2.Canny(gray, 50, 150).var()]
            ])
            feats = feats[:512] if len(feats)>=512 else np.pad(feats,(0,512-len(feats)))
            feats /= (np.linalg.norm(feats) + 1e-9)
            return feats.astype(np.float32)
        except Exception as e:
            print(f"  ❌ Histogram fallback error: {e}")
            return None

    @staticmethod
    def l2_distance(a, b):
        return float(np.linalg.norm(a - b))

    @staticmethod
    def cosine_similarity(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a)*np.linalg.norm(b) + 1e-9))

    @staticmethod
    def liveness_check(image_path, threshold=100.0):
        """Blur-based liveness — very blurry images are likely photos of photos."""
        img = cv2.imread(str(image_path))
        if img is None:
            return False, 0.0
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        score = cv2.Laplacian(gray, cv2.CV_64F).var()
        return score >= threshold, float(score)
