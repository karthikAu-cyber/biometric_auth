"""Performance metrics: EER, FAR, FRR, accuracy."""
import numpy as np


def compute_eer(genuine_scores, imposter_scores):
    all_scores = np.concatenate([genuine_scores, imposter_scores])
    labels     = np.concatenate([np.ones(len(genuine_scores)),
                                  np.zeros(len(imposter_scores))])
    thresholds = np.linspace(all_scores.min(), all_scores.max(), 1000)
    best_eer, best_thr = 1.0, 0.5
    for thr in thresholds:
        far = np.mean(imposter_scores >= thr)
        frr = np.mean(genuine_scores < thr)
        eer = (far + frr) / 2
        if eer < best_eer:
            best_eer, best_thr = eer, thr
    return best_eer, best_thr


def compute_metrics(genuine_scores, imposter_scores, threshold):
    far = float(np.mean(imposter_scores >= threshold))
    frr = float(np.mean(genuine_scores < threshold))
    tp  = int(np.sum(genuine_scores >= threshold))
    tn  = int(np.sum(imposter_scores < threshold))
    acc = (tp + tn) / (len(genuine_scores) + len(imposter_scores))
    return {"FAR": far, "FRR": frr, "Accuracy": acc}
