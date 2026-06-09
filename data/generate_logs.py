import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import json

random.seed(42)
np.random.seed(42)

USERS = [f"user_{i}" for i in range(1, 21)]
RESOURCES = ["s3:GetObject", "iam:CreateUser", "iam:AttachRolePolicy",
             "ec2:DescribeInstances", "lambda:InvokeFunction",
             "iam:DeleteUser", "s3:PutObject", "iam:UpdateRole"]
REGIONS = ["ca-central-1", "us-east-1", "eu-west-1"]
IPS = [f"192.168.{random.randint(0,255)}.{random.randint(0,255)}" for _ in range(50)]

def generate_normal_event(ts):
    user = random.choice(USERS)
    hour = ts.hour
    # Les users normaux travaillent entre 7h et 19h
    if not (7 <= hour <= 19):
        return None
    return {
        "timestamp": ts.isoformat(),
        "user_id": user,
        "action": random.choice(RESOURCES[:5]),  # actions inoffensives
        "source_ip": random.choice(IPS[:30]),
        "region": "ca-central-1",
        "success": True,
        "mfa_used": True,
        "is_anomaly": 0
    }

def generate_anomaly_event(ts):
    anomaly_type = random.choice(["odd_hours", "priv_escalation", "brute_force", "new_ip"])
    user = random.choice(USERS)

    if anomaly_type == "odd_hours":
        ts = ts.replace(hour=random.choice([1, 2, 3, 4]))
        action = random.choice(RESOURCES)
    elif anomaly_type == "priv_escalation":
        action = random.choice(["iam:CreateUser", "iam:AttachRolePolicy", "iam:DeleteUser"])
        ts = ts.replace(hour=random.randint(0, 6))
    elif anomaly_type == "brute_force":
        action = "iam:CreateUser"
    else:  # new_ip
        action = random.choice(RESOURCES[5:])

    return {
        "timestamp": ts.isoformat(),
        "user_id": user,
        "action": action,
        "source_ip": f"10.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(0,255)}",
        "region": random.choice(REGIONS),
        "success": random.choice([True, False]),
        "mfa_used": False,
        "is_anomaly": 1
    }

def generate_dataset(n_normal=2000, n_anomaly=100):
    events = []
    base_ts = datetime.now() - timedelta(days=30)

    for i in range(n_normal):
        ts = base_ts + timedelta(minutes=random.randint(0, 43200))
        event = generate_normal_event(ts)
        if event:
            events.append(event)

    for i in range(n_anomaly):
        ts = base_ts + timedelta(minutes=random.randint(0, 43200))
        events.append(generate_anomaly_event(ts))

    df = pd.DataFrame(events).sort_values("timestamp").reset_index(drop=True)
    df.to_csv("data/iam_logs.csv", index=False)
    print(f"Generated {len(df)} events ({df['is_anomaly'].sum()} anomalies)")
    return df

if __name__ == "__main__":
    df = generate_dataset()
    print(df.head(10))