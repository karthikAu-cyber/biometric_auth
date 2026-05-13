#!/usr/bin/env python3
"""
Federated Learning Training Script
------------------------------------
Simulates multiple clients training locally without sharing raw data.
Each client trains on local enrollment data; the server aggregates (FedAvg).
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pickle
from pathlib import Path

from config.config import ENROLLED_DIR, FEDERATED_CONFIG
from federated.client import BiometricClient
from federated.server import FederatedServer

parser = argparse.ArgumentParser(description="Federated biometric model training")
parser.add_argument("--num_clients", type=int, default=FEDERATED_CONFIG["num_clients"])
parser.add_argument("--num_rounds",  type=int, default=FEDERATED_CONFIG["num_rounds"])
parser.add_argument("--lr",          type=float, default=FEDERATED_CONFIG["learning_rate"])
parser.add_argument("--local_epochs",type=int, default=FEDERATED_CONFIG["local_epochs"])
args = parser.parse_args()

print("=" * 60)
print("🌐  FEDERATED LEARNING TRAINING")
print(f"    Clients: {args.num_clients}  |  Rounds: {args.num_rounds}")
print("=" * 60)

# ── Synthetic client data from enrolled templates ────────────────────────────
voice_dir = ENROLLED_DIR / "voice_embeddings"
face_dir  = ENROLLED_DIR / "face_embeddings"

enrolled_users = [p.stem for p in voice_dir.glob("*.pkl")]
print(f"  Found {len(enrolled_users)} enrolled users: {enrolled_users}")

def load_user_data(user_id):
    """Returns (concat_emb, label) pairs: genuine=1, synthetic_imposter=0"""
    data = []
    vf = voice_dir / f"{user_id}.pkl"
    ff = face_dir  / f"{user_id}.pkl"
    if vf.exists() and ff.exists():
        v = pickle.load(open(vf, "rb"))
        f = pickle.load(open(ff, "rb"))
        # genuine sample
        x = np.concatenate([v, f])
        data.append((x, 1))
        # synthetic imposter (add noise)
        for _ in range(3):
            v_imp = v + np.random.randn(*v.shape) * 0.3
            f_imp = f + np.random.randn(*f.shape) * 0.3
            data.append((np.concatenate([v_imp, f_imp]), 0))
    return data

# Distribute users across clients
all_data = []
for uid in enrolled_users:
    all_data.extend(load_user_data(uid))

np.random.shuffle(all_data)
chunk = max(1, len(all_data) // args.num_clients)
client_datasets = [all_data[i*chunk:(i+1)*chunk] for i in range(args.num_clients)]

# ── Federated rounds ─────────────────────────────────────────────────────────
server  = FederatedServer()
clients = [BiometricClient(i, data) for i, data in enumerate(client_datasets)]

for rnd in range(1, args.num_rounds + 1):
    global_params = server.get_global_parameters()
    round_params  = []
    round_accs    = []

    for client in clients:
        params, n_samples, _ = client.fit(
            global_params, {"lr": args.lr, "local_epochs": args.local_epochs})
        acc, _, _ = client.evaluate(params, {})
        round_params.append(params)
        round_accs.append(acc)

    server.aggregate(round_params)
    avg_acc = np.mean(round_accs)
    print(f"  Round {rnd:2d}/{args.num_rounds}  |  Avg client accuracy: {avg_acc:.3f}")

print("\n✅  Federated training complete.")
print("=" * 60)
