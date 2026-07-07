# =============================================================================
# 01_generate_dataset.py
# Generates a realistic synthetic IoT network traffic dataset
# that mimics the Gotham 2025 dataset structure and statistical
# properties for end-to-end pipeline testing.
#
# Author : Mohammad Zaki (B01816555)
# Project: Explainable IoT IDS — MSc Cyber Security, UWS
# =============================================================================

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATA_DIR, DATASET_PATH, N_SAMPLES, RANDOM_SEED, IMBALANCE_RATIO
)

np.random.seed(RANDOM_SEED)

# ── Attack type distribution ───────────────────────────────────────────────────
ATTACK_TYPES = {
    "DDoS":             0.30,
    "Port_Scan":        0.20,
    "Botnet":           0.18,
    "MITM":             0.12,
    "Brute_Force":      0.10,
    "Data_Exfiltration":0.06,
    "Firmware_Exploit": 0.04,
}

PROTOCOL_MAP = {"TCP": 0, "UDP": 1, "ICMP": 2, "HTTP": 3, "MQTT": 4}
FLAG_MAP     = {"SYN": 0, "ACK": 1, "FIN": 2, "RST": 3, "SYN-ACK": 4, "URG": 5}


def _benign_traffic(n: int) -> pd.DataFrame:
    """Generate realistic benign IoT traffic features."""
    rng = np.random.default_rng(RANDOM_SEED)
    df  = pd.DataFrame()

    df["pkt_rate"]         = rng.normal(120, 40, n).clip(1, 800)
    df["byte_count"]       = rng.lognormal(7.5, 1.2, n).clip(64, 65535).astype(int)
    df["flow_duration"]    = rng.exponential(2.5, n).clip(0.001, 120)
    df["inter_arrival"]    = rng.exponential(0.08, n).clip(0.0001, 5)
    df["pkt_size_mean"]    = rng.normal(380, 120, n).clip(40, 1500)
    df["pkt_size_std"]     = rng.exponential(80, n).clip(0, 600)
    df["dst_port"]         = rng.choice([80, 443, 8080, 1883, 5683, 22, 53, 123], n,
                                        p=[0.25, 0.30, 0.10, 0.15, 0.05, 0.05, 0.05, 0.05])
    df["src_port"]         = rng.integers(1024, 49151, n)
    df["protocol"]         = rng.choice(list(PROTOCOL_MAP.values()), n,
                                        p=[0.45, 0.30, 0.05, 0.15, 0.05])
    df["flag"]             = rng.choice(list(FLAG_MAP.values()), n,
                                        p=[0.10, 0.60, 0.15, 0.05, 0.08, 0.02])
    df["syn_flag_ratio"]   = rng.beta(1, 8, n)
    df["rst_flag_ratio"]   = rng.beta(1, 15, n)
    df["fwd_pkt_count"]    = rng.integers(1, 50, n)
    df["bwd_pkt_count"]    = rng.integers(1, 50, n)
    df["fwd_bwd_ratio"]    = df["fwd_pkt_count"] / (df["bwd_pkt_count"] + 1)
    df["byte_per_pkt"]     = df["byte_count"] / (df["fwd_pkt_count"] + df["bwd_pkt_count"] + 1)
    df["src_ip_entropy"]   = rng.uniform(3.5, 5.0, n)
    df["dst_ip_entropy"]   = rng.uniform(3.0, 4.5, n)
    df["ttl"]              = rng.choice([64, 128, 255], n, p=[0.50, 0.40, 0.10])
    df["window_size"]      = rng.choice([8192, 16384, 32768, 65535], n,
                                        p=[0.15, 0.25, 0.30, 0.30])
    df["payload_entropy"]  = rng.normal(4.2, 0.6, n).clip(0, 8)
    df["active_time"]      = rng.exponential(1.5, n).clip(0, 60)
    df["idle_time"]        = rng.exponential(0.5, n).clip(0, 30)
    df["tcp_urg_count"]    = rng.poisson(0.01, n)
    df["device_type"]      = rng.choice([0, 1, 2, 3, 4], n,
                                        p=[0.30, 0.25, 0.20, 0.15, 0.10])
    df["attack_type"]      = "Benign"
    df["label"]            = 0
    return df


def _attack_traffic(n: int, attack_type: str, seed_offset: int) -> pd.DataFrame:
    """Generate traffic features for a specific attack type."""
    rng = np.random.default_rng(RANDOM_SEED + seed_offset)
    df  = pd.DataFrame()

    if attack_type == "DDoS":
        df["pkt_rate"]      = rng.normal(8500, 1200, n).clip(2000, 15000)
        df["byte_count"]    = rng.normal(1200, 400, n).clip(64, 5000).astype(int)
        df["flow_duration"] = rng.exponential(0.003, n).clip(0.0001, 0.05)
        df["inter_arrival"] = rng.exponential(0.0001, n).clip(0.00001, 0.002)
        df["pkt_size_mean"] = rng.normal(80, 20, n).clip(40, 200)
        df["dst_port"]      = rng.choice([80, 443, 53], n, p=[0.5, 0.3, 0.2])
        df["syn_flag_ratio"]= rng.beta(8, 1, n)
        df["rst_flag_ratio"]= rng.beta(1, 5, n)
        df["flag"]          = rng.choice([0, 3], n, p=[0.8, 0.2])

    elif attack_type == "Port_Scan":
        df["pkt_rate"]      = rng.normal(600, 150, n).clip(100, 3000)
        df["byte_count"]    = rng.normal(150, 50, n).clip(40, 500).astype(int)
        df["flow_duration"] = rng.exponential(0.1, n).clip(0.001, 2)
        df["inter_arrival"] = rng.exponential(0.002, n).clip(0.0001, 0.05)
        df["pkt_size_mean"] = rng.normal(60, 15, n).clip(40, 120)
        df["dst_port"]      = rng.integers(1, 65535, n)
        df["syn_flag_ratio"]= rng.beta(9, 1, n)
        df["rst_flag_ratio"]= rng.beta(6, 2, n)
        df["flag"]          = rng.choice([0, 3], n, p=[0.7, 0.3])

    elif attack_type == "Botnet":
        df["pkt_rate"]      = rng.normal(45, 20, n).clip(5, 300)
        df["byte_count"]    = rng.normal(800, 300, n).clip(100, 5000).astype(int)
        df["flow_duration"] = rng.normal(8, 3, n).clip(0.5, 60)
        df["inter_arrival"] = rng.normal(0.3, 0.1, n).clip(0.01, 2)
        df["pkt_size_mean"] = rng.normal(220, 60, n).clip(60, 600)
        df["dst_port"]      = rng.choice([6667, 4444, 1337, 8080], n, p=[0.3, 0.3, 0.2, 0.2])
        df["syn_flag_ratio"]= rng.beta(2, 4, n)
        df["rst_flag_ratio"]= rng.beta(1, 8, n)
        df["flag"]          = rng.choice([1, 4], n, p=[0.6, 0.4])

    elif attack_type == "MITM":
        df["pkt_rate"]      = rng.normal(200, 60, n).clip(30, 800)
        df["byte_count"]    = rng.normal(2400, 800, n).clip(200, 10000).astype(int)
        df["flow_duration"] = rng.normal(12, 5, n).clip(1, 60)
        df["inter_arrival"] = rng.exponential(0.05, n).clip(0.001, 1)
        df["pkt_size_mean"] = rng.normal(500, 150, n).clip(100, 1500)
        df["dst_port"]      = rng.choice([80, 443, 21, 25], n, p=[0.4, 0.3, 0.2, 0.1])
        df["syn_flag_ratio"]= rng.beta(2, 5, n)
        df["rst_flag_ratio"]= rng.beta(1, 10, n)
        df["flag"]          = rng.choice([0, 1, 4], n, p=[0.3, 0.5, 0.2])

    elif attack_type == "Brute_Force":
        df["pkt_rate"]      = rng.normal(350, 80, n).clip(50, 2000)
        df["byte_count"]    = rng.normal(400, 100, n).clip(100, 2000).astype(int)
        df["flow_duration"] = rng.exponential(0.5, n).clip(0.01, 5)
        df["inter_arrival"] = rng.exponential(0.01, n).clip(0.0001, 0.2)
        df["pkt_size_mean"] = rng.normal(150, 40, n).clip(60, 400)
        df["dst_port"]      = rng.choice([22, 23, 21, 3389], n, p=[0.4, 0.2, 0.2, 0.2])
        df["syn_flag_ratio"]= rng.beta(7, 2, n)
        df["rst_flag_ratio"]= rng.beta(3, 5, n)
        df["flag"]          = rng.choice([0, 3], n, p=[0.6, 0.4])

    elif attack_type == "Data_Exfiltration":
        df["pkt_rate"]      = rng.normal(80, 25, n).clip(10, 500)
        df["byte_count"]    = rng.lognormal(9, 1.5, n).clip(1000, 100000).astype(int)
        df["flow_duration"] = rng.normal(20, 8, n).clip(2, 120)
        df["inter_arrival"] = rng.exponential(0.2, n).clip(0.01, 5)
        df["pkt_size_mean"] = rng.normal(1200, 200, n).clip(500, 1500)
        df["dst_port"]      = rng.choice([443, 53, 80, 8443], n, p=[0.4, 0.3, 0.2, 0.1])
        df["syn_flag_ratio"]= rng.beta(1, 6, n)
        df["rst_flag_ratio"]= rng.beta(1, 12, n)
        df["flag"]          = rng.choice([1, 4], n, p=[0.7, 0.3])

    else:  # Firmware_Exploit
        df["pkt_rate"]      = rng.normal(30, 15, n).clip(1, 200)
        df["byte_count"]    = rng.normal(3000, 1000, n).clip(500, 15000).astype(int)
        df["flow_duration"] = rng.normal(5, 2, n).clip(0.5, 30)
        df["inter_arrival"] = rng.exponential(0.5, n).clip(0.01, 10)
        df["pkt_size_mean"] = rng.normal(800, 300, n).clip(200, 1500)
        df["dst_port"]      = rng.choice([80, 8080, 8443, 102], n, p=[0.3, 0.3, 0.2, 0.2])
        df["syn_flag_ratio"]= rng.beta(3, 5, n)
        df["rst_flag_ratio"]= rng.beta(2, 6, n)
        df["flag"]          = rng.choice([0, 1, 5], n, p=[0.4, 0.4, 0.2])

    # Common fields for all attack types
    df["pkt_size_std"]   = rng.exponential(60, n).clip(0, 400)
    df["src_port"]       = rng.integers(32768, 65535, n)
    df["protocol"]       = rng.choice(list(PROTOCOL_MAP.values()), n,
                                      p=[0.55, 0.25, 0.10, 0.05, 0.05])
    df["fwd_pkt_count"]  = rng.integers(1, 500, n)
    df["bwd_pkt_count"]  = rng.integers(0, 20, n)
    df["fwd_bwd_ratio"]  = df["fwd_pkt_count"] / (df["bwd_pkt_count"] + 1)
    df["byte_per_pkt"]   = df["byte_count"] / (df["fwd_pkt_count"] + df["bwd_pkt_count"] + 1)
    df["src_ip_entropy"] = rng.uniform(0.1, 2.5, n)
    df["dst_ip_entropy"] = rng.uniform(0.5, 3.0, n)
    df["ttl"]            = rng.choice([64, 128, 255, 32], n, p=[0.40, 0.35, 0.15, 0.10])
    df["window_size"]    = rng.choice([1024, 4096, 8192], n, p=[0.4, 0.35, 0.25])
    df["payload_entropy"]= rng.normal(6.5, 1.0, n).clip(0, 8)
    df["active_time"]    = rng.exponential(0.5, n).clip(0, 20)
    df["idle_time"]      = rng.exponential(0.2, n).clip(0, 10)
    df["tcp_urg_count"]  = rng.poisson(0.5, n)
    df["device_type"]    = rng.choice([0, 1, 2, 3, 4], n)
    df["attack_type"]    = attack_type
    df["label"]          = 1
    return df


def generate_dataset() -> pd.DataFrame:
    """Build and save the full synthetic Gotham 2025 dataset."""
    os.makedirs(DATA_DIR, exist_ok=True)

    n_attack = int(N_SAMPLES * IMBALANCE_RATIO)
    n_benign = N_SAMPLES - n_attack

    print(f"[01] Generating synthetic Gotham 2025 dataset")
    print(f"     Total samples : {N_SAMPLES:,}")
    print(f"     Benign        : {n_benign:,}  ({100*(1-IMBALANCE_RATIO):.0f}%)")
    print(f"     Attack        : {n_attack:,}  ({100*IMBALANCE_RATIO:.0f}%)")

    benign_df = _benign_traffic(n_benign)

    attack_frames = []
    for i, (atype, ratio) in enumerate(ATTACK_TYPES.items()):
        n_a = max(1, int(n_attack * ratio))
        attack_frames.append(_attack_traffic(n_a, atype, seed_offset=i * 13))

    attack_df = pd.concat(attack_frames, ignore_index=True)

    # Ensure exact count
    if len(attack_df) < n_attack:
        extra = _attack_traffic(n_attack - len(attack_df), "DDoS", seed_offset=999)
        attack_df = pd.concat([attack_df, extra], ignore_index=True)
    attack_df = attack_df.iloc[:n_attack]

    df = pd.concat([benign_df, attack_df], ignore_index=True)

    # Inject realistic noise / missing values (~2%)
    rng = np.random.default_rng(RANDOM_SEED + 1)
    noise_cols = ["pkt_size_std", "inter_arrival", "idle_time", "tcp_urg_count"]
    for col in noise_cols:
        mask = rng.random(len(df)) < 0.02
        df.loc[mask, col] = np.nan

    # Introduce ~0.5% duplicate rows
    dup_idx = rng.choice(len(df), size=int(len(df) * 0.005), replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)

    # Shuffle
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    df.to_csv(DATASET_PATH, index=False)
    print(f"\n[01] Dataset saved  : {DATASET_PATH}")
    print(f"     Shape          : {df.shape}")
    print(f"\n     Label distribution:")
    print(df["label"].value_counts().to_string())
    print(f"\n     Attack type breakdown:")
    print(df["attack_type"].value_counts().to_string())
    print(f"\n     Missing values per column:")
    miss = df.isnull().sum()
    print(miss[miss > 0].to_string())
    return df


if __name__ == "__main__":
    generate_dataset()
    print("\n[01] Done ✓")
