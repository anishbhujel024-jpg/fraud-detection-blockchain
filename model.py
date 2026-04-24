"""Machine learning model and feature engineering for blockchain fraud detection."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


FEATURE_COLUMNS = [
    "amount",
    "log_amount",
    "tx_count_sender",
    "tx_count_receiver",
    "sender_receiver_activity_ratio",
    "amount_per_sender_tx",
    "amount_per_receiver_tx",
    "is_high_amount",
    "sender_spike",
    "new_receiver",
    "new_receiver_large_funds",
    "hour_of_day",
    "is_night_transfer",
]


@dataclass
class PredictionResult:
    fraud_probability: float
    risk: str
    status: str
    threshold: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "fraud_probability": round(self.fraud_probability, 4),
            "risk": self.risk,
            "status": self.status,
            "threshold": self.threshold,
        }


class FraudDetectionModel:
    """Random Forest classifier with optional Isolation Forest anomaly signal."""

    def __init__(self, threshold: float = 0.6, random_state: int = 42) -> None:
        self.threshold = threshold
        self.random_state = random_state
        self.classifier = RandomForestClassifier(
            n_estimators=220,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=random_state,
        )
        self.anomaly_detector = IsolationForest(
            n_estimators=150,
            contamination=0.12,
            random_state=random_state,
        )
        self.is_trained = False
        self.metrics: dict[str, float] = {}

    @staticmethod
    def engineer_features(transactions: pd.DataFrame | list[dict[str, Any]] | dict[str, Any]) -> pd.DataFrame:
        if isinstance(transactions, dict):
            df = pd.DataFrame([transactions])
        elif isinstance(transactions, list):
            df = pd.DataFrame(transactions)
        else:
            df = transactions.copy()

        if "timestamp" not in df.columns:
            df["timestamp"] = datetime.now(timezone.utc)

        timestamps = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        timestamps = timestamps.fillna(pd.Timestamp.now(tz="UTC"))

        df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).clip(lower=0.0)
        df["tx_count_sender"] = pd.to_numeric(df["tx_count_sender"], errors="coerce").fillna(0).astype(int)
        df["tx_count_receiver"] = pd.to_numeric(df["tx_count_receiver"], errors="coerce").fillna(0).astype(int)

        df["log_amount"] = np.log1p(df["amount"])
        df["sender_receiver_activity_ratio"] = df["tx_count_sender"] / (df["tx_count_receiver"] + 1)
        df["amount_per_sender_tx"] = df["amount"] / (df["tx_count_sender"] + 1)
        df["amount_per_receiver_tx"] = df["amount"] / (df["tx_count_receiver"] + 1)
        df["is_high_amount"] = (df["amount"] >= 5000).astype(int)
        df["sender_spike"] = (df["tx_count_sender"] >= 45).astype(int)
        df["new_receiver"] = (df["tx_count_receiver"] <= 2).astype(int)
        df["new_receiver_large_funds"] = ((df["tx_count_receiver"] <= 2) & (df["amount"] >= 2500)).astype(int)
        df["hour_of_day"] = timestamps.dt.hour
        df["is_night_transfer"] = timestamps.dt.hour.isin([0, 1, 2, 3, 4]).astype(int)

        return df[FEATURE_COLUMNS]

    def train(self, transactions: pd.DataFrame) -> dict[str, float]:
        if "label" not in transactions.columns:
            raise ValueError("Training data must include a 'label' column where 0=legit and 1=fraud")

        x = self.engineer_features(transactions)
        y = transactions["label"].astype(int)

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.25,
            random_state=self.random_state,
            stratify=y,
        )

        self.classifier.fit(x_train, y_train)
        legit_train = x_train[y_train == 0]
        self.anomaly_detector.fit(legit_train if not legit_train.empty else x_train)
        predictions = self.classifier.predict(x_test)

        self.metrics = {
            "accuracy": round(accuracy_score(y_test, predictions), 4),
            "precision": round(precision_score(y_test, predictions, zero_division=0), 4),
            "recall": round(recall_score(y_test, predictions, zero_division=0), 4),
            "f1": round(f1_score(y_test, predictions, zero_division=0), 4),
        }
        self.is_trained = True
        return self.metrics

    def predict_probability(self, transaction: dict[str, Any]) -> float:
        if not self.is_trained:
            raise RuntimeError("Model must be trained before scoring transactions")

        features = self.engineer_features(transaction)
        class_index = list(self.classifier.classes_).index(1)
        supervised_probability = float(self.classifier.predict_proba(features)[0][class_index])

        raw_anomaly_score = -float(self.anomaly_detector.decision_function(features)[0])
        anomaly_probability = 1.0 / (1.0 + np.exp(-8.0 * raw_anomaly_score))

        blended_probability = (0.85 * supervised_probability) + (0.15 * anomaly_probability)
        return float(np.clip(blended_probability, 0.0, 1.0))

    def score_transaction(self, transaction: dict[str, Any]) -> PredictionResult:
        fraud_probability = self.predict_probability(transaction)
        risk = self.risk_level(fraud_probability)
        status = "FLAGGED" if fraud_probability >= self.threshold else "APPROVED"
        return PredictionResult(
            fraud_probability=fraud_probability,
            risk=risk,
            status=status,
            threshold=self.threshold,
        )

    @staticmethod
    def risk_level(fraud_probability: float) -> str:
        if fraud_probability >= 0.7:
            return "HIGH"
        if fraud_probability >= 0.35:
            return "MEDIUM"
        return "LOW"

    def feature_importance(self) -> pd.DataFrame:
        if not self.is_trained:
            raise RuntimeError("Model must be trained before reading feature importance")
        return pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "importance": self.classifier.feature_importances_,
            }
        ).sort_values("importance", ascending=False)

    @staticmethod
    def plot_fraud_distribution(transactions: pd.DataFrame, output_path: str | Path) -> Path:
        try:
            import matplotlib

            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise RuntimeError("matplotlib is required for visualization") from exc

        output = Path(output_path)
        counts = transactions["label"].map({0: "Legitimate", 1: "Fraud"}).value_counts().reindex(
            ["Legitimate", "Fraud"],
            fill_value=0,
        )

        fig, ax = plt.subplots(figsize=(7, 4.5))
        counts.plot(kind="bar", ax=ax, color=["#2f855a", "#c53030"])
        ax.set_title("Fraud vs Legitimate Transactions")
        ax.set_xlabel("Transaction Type")
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=0)
        fig.tight_layout()
        fig.savefig(output, dpi=150)
        plt.close(fig)
        return output


def generate_synthetic_transactions(rows: int = 2500, fraud_ratio: float = 0.16, seed: int = 42) -> pd.DataFrame:
    """Create labeled training data with realistic fraud patterns."""

    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    accounts = [f"wallet_{i:04d}" for i in range(1, 350)]
    base_time = datetime.now(timezone.utc) - timedelta(days=30)
    fraud_rows = int(rows * fraud_ratio)

    for i in range(rows):
        is_fraud = i < fraud_rows
        sender = str(rng.choice(accounts))
        receiver = str(rng.choice(accounts))
        while receiver == sender:
            receiver = str(rng.choice(accounts))

        timestamp = base_time + timedelta(
            minutes=int(rng.integers(0, 30 * 24 * 60)),
            seconds=int(rng.integers(0, 60)),
        )

        if is_fraud:
            fraud_pattern = rng.choice(["high_amount", "sender_spike", "new_receiver_large", "night_burst"])
            if rng.random() < 0.12:
                amount = float(rng.uniform(650, 2800))
                tx_count_sender = int(rng.integers(22, 58))
                tx_count_receiver = int(rng.integers(0, 5))
                timestamp = timestamp.replace(hour=int(rng.integers(0, 5)))
            elif fraud_pattern == "high_amount":
                amount = float(rng.uniform(8500, 45000))
                tx_count_sender = int(rng.integers(4, 35))
                tx_count_receiver = int(rng.integers(3, 30))
            elif fraud_pattern == "sender_spike":
                amount = float(rng.uniform(1800, 12000))
                tx_count_sender = int(rng.integers(48, 120))
                tx_count_receiver = int(rng.integers(2, 25))
            elif fraud_pattern == "new_receiver_large":
                amount = float(rng.uniform(2800, 25000))
                tx_count_sender = int(rng.integers(6, 50))
                tx_count_receiver = int(rng.integers(0, 3))
            else:
                amount = float(rng.uniform(3500, 18000))
                tx_count_sender = int(rng.integers(45, 130))
                tx_count_receiver = int(rng.integers(0, 5))
                timestamp = timestamp.replace(hour=int(rng.integers(0, 5)))
            label = 1
        else:
            legit_pattern = rng.random()
            if legit_pattern < 0.06:
                amount = float(rng.uniform(5000, 16000))
                tx_count_sender = int(rng.integers(18, 80))
                tx_count_receiver = int(rng.integers(18, 95))
            elif legit_pattern < 0.11:
                amount = float(rng.uniform(80, 2200))
                tx_count_sender = int(rng.integers(45, 115))
                tx_count_receiver = int(rng.integers(15, 80))
            else:
                amount = float(rng.lognormal(mean=5.2, sigma=0.85))
                amount = min(amount, float(rng.uniform(50, 4200)))
                tx_count_sender = int(rng.poisson(12) + 1)
                tx_count_receiver = int(rng.poisson(10) + 1)
            label = 0

        records.append(
            {
                "transaction_id": f"train_{i:06d}",
                "sender": sender,
                "receiver": receiver,
                "amount": round(amount, 2),
                "timestamp": timestamp,
                "tx_count_sender": tx_count_sender,
                "tx_count_receiver": tx_count_receiver,
                "label": label,
            }
        )

    rng.shuffle(records)
    return pd.DataFrame(records)
