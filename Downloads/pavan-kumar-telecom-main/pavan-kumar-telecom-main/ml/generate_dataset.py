"""
Synthetic Telecom Dataset Generator
Generates 10,000 realistic telecom records with controlled fraud patterns.
Fraud is NOT perfectly separable — overlapping behavior makes the ML task realistic.
"""
import numpy as np
import pandas as pd
import argparse
import os
from datetime import datetime


def generate_dataset(
    n_records: int = 10000,
    fraud_rate: float = 0.12,
    noise_level: float = 0.15,
    random_seed: int = 42,
    output_path: str = None,
) -> pd.DataFrame:
    """
    Generate a synthetic telecom activity dataset.

    Fraud indicators (with noise to prevent perfect separability):
    - Very high calls per day
    - Very high SMS per day
    - Very high unique contacts
    - High night activity
    - Frequent location changes
    - High recharge frequency
    - Extreme data usage patterns
    """
    rng = np.random.default_rng(random_seed)

    n_fraud = int(n_records * fraud_rate)
    n_normal = n_records - n_fraud

    records = []

    # ── Normal users ──────────────────────────────────────────────────────────
    for i in range(n_normal):
        calls = rng.integers(5, 50)
        sms = rng.integers(3, 80)
        avg_call_dur = rng.uniform(1.0, 20.0)
        data_usage = rng.uniform(0.2, 5.0)
        unique_contacts = rng.integers(5, 60)
        recharge_count = rng.integers(1, 8)
        night_activity = rng.uniform(0.0, 0.35)
        location_changes = rng.integers(0, 8)

        # Previous period (slightly different)
        prev_calls = max(0, calls + rng.integers(-10, 10))
        prev_sms = max(0, sms + rng.integers(-20, 20))
        prev_data = max(0, data_usage + rng.uniform(-1.0, 1.0))
        account_age = rng.integers(30, 1800)
        international_calls = rng.integers(0, 5)
        roaming = rng.uniform(0, 0.1)

        # Add noise to create borderline cases
        fraud_label = 0
        if rng.random() < noise_level * 0.3:
            # Borderline normal that looks slightly suspicious
            calls = min(calls + rng.integers(20, 50), 150)
            sms = min(sms + rng.integers(30, 80), 250)
            night_activity = min(night_activity + rng.uniform(0.1, 0.3), 0.7)

        records.append({
            "sim_id": f"SIM-{10000 + i:05d}",
            "calls_per_day": calls,
            "sms_per_day": sms,
            "avg_call_duration": round(avg_call_dur, 2),
            "data_usage_gb": round(data_usage, 3),
            "unique_contacts": unique_contacts,
            "recharge_count": recharge_count,
            "night_activity": round(night_activity, 3),
            "location_changes": location_changes,
            "previous_calls_per_day": prev_calls,
            "previous_sms_per_day": prev_sms,
            "previous_data_usage": round(prev_data, 3),
            "account_age_days": account_age,
            "international_calls": international_calls,
            "roaming_activity": round(roaming, 3),
            "fraud_label": fraud_label,
        })

    # ── Fraud users ───────────────────────────────────────────────────────────
    fraud_types = ["sim_cloning", "sms_spam", "call_fraud", "data_abuse", "multi_pattern"]
    for i in range(n_fraud):
        ftype = rng.choice(fraud_types)

        if ftype == "sim_cloning":
            # SIM cloning: high location changes, many contacts, moderate calls
            calls = rng.integers(80, 300)
            sms = rng.integers(100, 400)
            avg_call_dur = rng.uniform(0.5, 5.0)
            data_usage = rng.uniform(1.0, 8.0)
            unique_contacts = rng.integers(80, 300)
            recharge_count = rng.integers(10, 30)
            night_activity = rng.uniform(0.5, 1.0)
            location_changes = rng.integers(20, 100)

        elif ftype == "sms_spam":
            # SMS spam: massive SMS, moderate calls
            calls = rng.integers(10, 50)
            sms = rng.integers(500, 2000)
            avg_call_dur = rng.uniform(0.5, 3.0)
            data_usage = rng.uniform(0.1, 2.0)
            unique_contacts = rng.integers(200, 800)
            recharge_count = rng.integers(5, 20)
            night_activity = rng.uniform(0.3, 0.8)
            location_changes = rng.integers(0, 5)

        elif ftype == "call_fraud":
            # Premium rate/international fraud: high calls, long duration
            calls = rng.integers(150, 500)
            sms = rng.integers(5, 30)
            avg_call_dur = rng.uniform(30.0, 120.0)
            data_usage = rng.uniform(0.5, 5.0)
            unique_contacts = rng.integers(10, 50)
            recharge_count = rng.integers(15, 40)
            night_activity = rng.uniform(0.6, 1.0)
            location_changes = rng.integers(0, 10)

        elif ftype == "data_abuse":
            # Data resale/IMSI catcher: extreme data usage
            calls = rng.integers(20, 80)
            sms = rng.integers(10, 50)
            avg_call_dur = rng.uniform(5.0, 20.0)
            data_usage = rng.uniform(25.0, 80.0)
            unique_contacts = rng.integers(5, 30)
            recharge_count = rng.integers(20, 50)
            night_activity = rng.uniform(0.4, 0.9)
            location_changes = rng.integers(5, 30)

        else:  # multi_pattern
            # Multiple fraud signals combined
            calls = rng.integers(100, 400)
            sms = rng.integers(200, 800)
            avg_call_dur = rng.uniform(1.0, 15.0)
            data_usage = rng.uniform(10.0, 40.0)
            unique_contacts = rng.integers(100, 500)
            recharge_count = rng.integers(20, 60)
            night_activity = rng.uniform(0.5, 1.0)
            location_changes = rng.integers(15, 80)

        # Add noise to prevent perfect separability
        if rng.random() < noise_level:
            calls = max(0, calls - rng.integers(30, 80))
            sms = max(0, sms - rng.integers(50, 150))
            location_changes = max(0, location_changes - rng.integers(5, 15))

        prev_calls = max(0, int(calls * rng.uniform(0.1, 0.5)))
        prev_sms = max(0, int(sms * rng.uniform(0.1, 0.5)))
        prev_data = max(0, data_usage * rng.uniform(0.1, 0.5))
        account_age = rng.integers(1, 90)  # Fraud accounts tend to be new
        international_calls = rng.integers(0, 50)
        roaming = rng.uniform(0.3, 1.0)

        records.append({
            "sim_id": f"SIM-F{20000 + i:05d}",
            "calls_per_day": int(calls),
            "sms_per_day": int(sms),
            "avg_call_duration": round(float(avg_call_dur), 2),
            "data_usage_gb": round(float(data_usage), 3),
            "unique_contacts": int(unique_contacts),
            "recharge_count": int(recharge_count),
            "night_activity": round(float(night_activity), 3),
            "location_changes": int(location_changes),
            "previous_calls_per_day": int(prev_calls),
            "previous_sms_per_day": int(prev_sms),
            "previous_data_usage": round(float(prev_data), 3),
            "account_age_days": int(account_age),
            "international_calls": int(international_calls),
            "roaming_activity": round(float(roaming), 3),
            "fraud_label": 1,
        })

    # Shuffle to mix fraud and normal
    df = pd.DataFrame(records)
    df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)

    print(f"\nDataset generated: {len(df)} records")
    print(f"  Normal:    {(df['fraud_label'] == 0).sum()} ({(df['fraud_label'] == 0).mean():.1%})")
    print(f"  Fraud:     {(df['fraud_label'] == 1).sum()} ({(df['fraud_label'] == 1).mean():.1%})")
    print(f"\nFeature statistics:")
    print(df[["calls_per_day", "sms_per_day", "data_usage_gb", "unique_contacts"]].describe().round(2))

    if output_path:
        df.to_csv(output_path, index=False)
        print(f"\nSaved to: {output_path}")

    return df


def generate_unlabeled_dataset(n_records: int = 500, random_seed: int = 99) -> pd.DataFrame:
    """
    Generate a dataset WITHOUT fraud labels for anomaly detection / prediction demo.
    """
    rng = np.random.default_rng(random_seed)
    records = []

    for i in range(n_records):
        # Mix of normal and anomalous (no labels)
        is_anomalous = rng.random() < 0.10

        if is_anomalous:
            calls = rng.integers(100, 400)
            sms = rng.integers(150, 500)
            data_usage = rng.uniform(5.0, 30.0)
            unique_contacts = rng.integers(80, 300)
            night_activity = rng.uniform(0.5, 1.0)
            location_changes = rng.integers(15, 60)
            recharge_count = rng.integers(10, 30)
        else:
            calls = rng.integers(5, 60)
            sms = rng.integers(3, 100)
            data_usage = rng.uniform(0.1, 6.0)
            unique_contacts = rng.integers(5, 70)
            night_activity = rng.uniform(0.0, 0.4)
            location_changes = rng.integers(0, 10)
            recharge_count = rng.integers(1, 8)

        records.append({
            "sim_id": f"SIM-U{i:05d}",
            "calls_per_day": int(calls),
            "sms_per_day": int(sms),
            "avg_call_duration": round(rng.uniform(1.0, 30.0), 2),
            "data_usage_gb": round(float(data_usage), 3),
            "unique_contacts": int(unique_contacts),
            "recharge_count": int(recharge_count),
            "night_activity": round(float(night_activity), 3),
            "location_changes": int(location_changes),
        })

    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic telecom fraud dataset")
    parser.add_argument("--records", type=int, default=10000, help="Number of records")
    parser.add_argument("--fraud-rate", type=float, default=0.12, help="Fraction of fraud records")
    parser.add_argument("--output", type=str, default="./data/telecom_dataset.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unlabeled", action="store_true", help="Also generate unlabeled dataset")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Labeled dataset
    df = generate_dataset(
        n_records=args.records,
        fraud_rate=args.fraud_rate,
        random_seed=args.seed,
        output_path=args.output,
    )

    # Unlabeled dataset for prediction demo
    if args.unlabeled:
        unlabeled_path = args.output.replace(".csv", "_unlabeled.csv")
        unlabeled_df = generate_unlabeled_dataset(n_records=500, random_seed=99)
        unlabeled_df.to_csv(unlabeled_path, index=False)
        print(f"Unlabeled dataset saved to: {unlabeled_path}")
