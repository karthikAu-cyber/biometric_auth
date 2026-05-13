"""Score-level fusion for combining voice and face authentication scores."""
from config.config import FUSION_CONFIG


def fuse_scores(voice_score: float, face_score: float,
                voice_w=None, face_w=None) -> float:
    """Weighted average fusion.  Scores should be in [0,1] (higher = more genuine)."""
    vw = voice_w if voice_w is not None else FUSION_CONFIG["voice_weight"]
    fw = face_w if face_w is not None else FUSION_CONFIG["face_weight"]
    total = vw + fw
    return (vw * voice_score + fw * face_score) / total


def make_decision(fused_score: float, threshold=None) -> bool:
    thr = threshold if threshold is not None else FUSION_CONFIG["final_threshold"]
    return fused_score >= thr
