"""Run a blockchain fraud detection demo.

Install dependencies:
    pip install -r requirements.txt

Run:
    python main.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from blockchain import Blockchain, Transaction
from model import FraudDetectionModel, generate_synthetic_transactions


PROJECT_DIR = Path(__file__).resolve().parent
LEDGER_PATH = PROJECT_DIR / "blockchain_ledger.json"
PLOT_PATH = PROJECT_DIR / "fraud_distribution.png"


def process_transaction(
    blockchain: Blockchain,
    detector: FraudDetectionModel,
    *,
    sender: str,
    receiver: str,
    amount: float,
    tx_count_sender: int,
    tx_count_receiver: int,
) -> dict[str, Any]:
    transaction = Transaction(
        sender=sender,
        receiver=receiver,
        amount=amount,
        timestamp=datetime.now(timezone.utc),
        tx_count_sender=tx_count_sender,
        tx_count_receiver=tx_count_receiver,
    )

    prediction = detector.score_transaction(transaction.to_dict())
    transaction.fraud_probability = round(prediction.fraud_probability, 4)
    transaction.risk = prediction.risk
    transaction.status = prediction.status

    blockchain_result = blockchain.add_transaction(transaction)
    output = {
        "transaction_id": transaction.transaction_id,
        "fraud_probability": transaction.fraud_probability,
        "risk": transaction.risk,
        "status": transaction.status,
    }

    if transaction.status == "FLAGGED":
        print(f"ALERT: Suspicious transaction flagged: {transaction.transaction_id}")

    print(json.dumps(output, indent=2))
    if blockchain_result["mined_block"]:
        print(f"Mined block #{blockchain_result['mined_block']['index']}")

    return output


def train_detector() -> tuple[FraudDetectionModel, Any]:
    training_data = generate_synthetic_transactions()
    detector = FraudDetectionModel(threshold=0.6)
    metrics = detector.train(training_data)

    print("Model evaluation metrics")
    print(json.dumps(metrics, indent=2))
    print("\nTop feature importance")
    print(detector.feature_importance().head(8).to_string(index=False))

    try:
        plot_path = detector.plot_fraud_distribution(training_data, PLOT_PATH)
        print(f"\nSaved visualization: {plot_path}")
    except RuntimeError as exc:
        print(f"\nVisualization skipped: {exc}")

    return detector, training_data


def run_demo() -> None:
    detector, _ = train_detector()
    blockchain = Blockchain(block_size=3)

    demo_transactions = [
        {
            "sender": "wallet_0101",
            "receiver": "wallet_0124",
            "amount": 220.75,
            "tx_count_sender": 9,
            "tx_count_receiver": 12,
        },
        {
            "sender": "wallet_0017",
            "receiver": "wallet_0333",
            "amount": 18250.00,
            "tx_count_sender": 15,
            "tx_count_receiver": 14,
        },
        {
            "sender": "wallet_0200",
            "receiver": "wallet_new_9001",
            "amount": 9100.00,
            "tx_count_sender": 54,
            "tx_count_receiver": 0,
        },
        {
            "sender": "wallet_0088",
            "receiver": "wallet_0199",
            "amount": 760.00,
            "tx_count_sender": 13,
            "tx_count_receiver": 19,
        },
    ]

    print("\nProcessing transactions")
    for tx in demo_transactions:
        process_transaction(blockchain, detector, **tx)

    if blockchain.pending_transactions:
        blockchain.mine_pending_transactions()

    blockchain.save_to_json(LEDGER_PATH)
    print(f"\nBlockchain valid: {blockchain.is_chain_valid()}")
    print(f"Saved blockchain ledger: {LEDGER_PATH}")


if __name__ == "__main__":
    run_demo()
