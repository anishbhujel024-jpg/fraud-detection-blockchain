"""Streamlit frontend for the blockchain fraud detection system.

Run:
    streamlit run frontend.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from blockchain import Blockchain, Transaction
from model import FraudDetectionModel, generate_synthetic_transactions


LEDGER_PATH = Path(__file__).resolve().parent / "frontend_blockchain_ledger.json"


SAMPLE_SCENARIOS = {
    "Normal transfer": {
        "sender": "wallet_0101",
        "receiver": "wallet_0124",
        "amount": 220.75,
        "tx_count_sender": 9,
        "tx_count_receiver": 12,
    },
    "High value transfer": {
        "sender": "wallet_0017",
        "receiver": "wallet_0333",
        "amount": 18250.00,
        "tx_count_sender": 15,
        "tx_count_receiver": 14,
    },
    "New receiver large funds": {
        "sender": "wallet_0200",
        "receiver": "wallet_new_9001",
        "amount": 9100.00,
        "tx_count_sender": 54,
        "tx_count_receiver": 0,
    },
    "High frequency sender": {
        "sender": "wallet_0444",
        "receiver": "wallet_0155",
        "amount": 3750.00,
        "tx_count_sender": 88,
        "tx_count_receiver": 4,
    },
}


def configure_page() -> None:
    st.set_page_config(
        page_title="Blockchain Fraud Monitor",
        page_icon="",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .app-title {
            font-size: 2rem;
            font-weight: 750;
            margin-bottom: 0.2rem;
        }
        .app-subtitle {
            color: #5b6472;
            font-size: 1rem;
            margin-bottom: 1.1rem;
        }
        .risk-card {
            border: 1px solid #dde3ea;
            border-left-width: 7px;
            border-radius: 8px;
            padding: 1rem 1.1rem;
            background: #ffffff;
            margin-bottom: 1rem;
        }
        .risk-card h3 {
            margin: 0 0 0.25rem 0;
            font-size: 1.1rem;
        }
        .risk-card p {
            margin: 0.15rem 0;
            color: #4b5563;
        }
        .risk-low { border-left-color: #2f855a; }
        .risk-medium { border-left-color: #b7791f; }
        .risk-high { border-left-color: #c53030; }
        .chain-pill {
            display: inline-block;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            background: #eef2f7;
            color: #334155;
            font-size: 0.82rem;
            margin-right: 0.35rem;
        }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #dde3ea;
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Training fraud detection model...")
def load_detector() -> tuple[FraudDetectionModel, pd.DataFrame, dict[str, float], pd.DataFrame]:
    training_data = generate_synthetic_transactions()
    detector = FraudDetectionModel(threshold=0.6)
    metrics = detector.train(training_data)
    importance = detector.feature_importance()
    return detector, training_data, metrics, importance


def init_session(block_size: int) -> None:
    if "blockchain" not in st.session_state:
        st.session_state.blockchain = Blockchain(block_size=block_size)
    st.session_state.blockchain.block_size = block_size

    if "processed_transactions" not in st.session_state:
        st.session_state.processed_transactions = []

    if "last_result" not in st.session_state:
        st.session_state.last_result = None


def score_and_add_transaction(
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
        sender=sender.strip(),
        receiver=receiver.strip(),
        amount=float(amount),
        timestamp=datetime.now(timezone.utc),
        tx_count_sender=int(tx_count_sender),
        tx_count_receiver=int(tx_count_receiver),
    )
    prediction = detector.score_transaction(transaction.to_dict())
    transaction.fraud_probability = round(prediction.fraud_probability, 4)
    transaction.risk = prediction.risk
    transaction.status = prediction.status

    chain_result = blockchain.add_transaction(transaction)
    result = {
        "transaction_id": transaction.transaction_id,
        "sender": transaction.sender,
        "receiver": transaction.receiver,
        "amount": transaction.amount,
        "fraud_probability": transaction.fraud_probability,
        "risk": transaction.risk,
        "status": transaction.status,
        "mined_block": chain_result["mined_block"]["index"] if chain_result["mined_block"] else None,
    }
    st.session_state.processed_transactions.insert(0, result)
    st.session_state.last_result = result
    return result


def risk_card(result: dict[str, Any]) -> None:
    risk = str(result["risk"]).lower()
    status = result["status"]
    probability = float(result["fraud_probability"])
    st.markdown(
        f"""
        <div class="risk-card risk-{risk}">
            <h3>{status}: {result["risk"]} risk</h3>
            <p>Fraud probability: <strong>{probability:.2%}</strong></p>
            <p>Transaction ID: <code>{result["transaction_id"]}</code></p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(probability)
    st.json(
        {
            "transaction_id": result["transaction_id"],
            "fraud_probability": probability,
            "risk": result["risk"],
            "status": status,
        }
    )


def render_sidebar(detector: FraudDetectionModel) -> tuple[int, str]:
    with st.sidebar:
        st.header("Controls")
        detector.threshold = st.slider(
            "Flagging threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(detector.threshold),
            step=0.05,
        )
        block_size = st.slider("Transactions per block", min_value=1, max_value=10, value=3)
        scenario = st.selectbox("Sample scenario", list(SAMPLE_SCENARIOS))

        if st.button("Reset session blockchain", width="stretch"):
            st.session_state.blockchain = Blockchain(block_size=block_size)
            st.session_state.processed_transactions = []
            st.session_state.last_result = None
            st.rerun()

        st.caption("The model is trained once per app session using synthetic labeled transactions.")
    return block_size, scenario


def render_monitor_tab(detector: FraudDetectionModel, blockchain: Blockchain, scenario: str) -> None:
    st.subheader("Transaction Screening")
    sample = SAMPLE_SCENARIOS[scenario]

    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        with st.form("transaction_form", clear_on_submit=False):
            sender = st.text_input("Sender wallet", value=sample["sender"])
            receiver = st.text_input("Receiver wallet", value=sample["receiver"])
            amount = st.number_input("Amount", min_value=0.0, value=float(sample["amount"]), step=50.0)
            tx_count_sender = st.number_input(
                "Sender transaction count",
                min_value=0,
                value=int(sample["tx_count_sender"]),
                step=1,
            )
            tx_count_receiver = st.number_input(
                "Receiver transaction count",
                min_value=0,
                value=int(sample["tx_count_receiver"]),
                step=1,
            )
            submitted = st.form_submit_button("Score transaction", width="stretch")

        if submitted:
            if not sender.strip() or not receiver.strip():
                st.error("Sender and receiver wallet IDs are required.")
            elif sender.strip() == receiver.strip():
                st.error("Sender and receiver must be different wallets.")
            else:
                result = score_and_add_transaction(
                    blockchain,
                    detector,
                    sender=sender,
                    receiver=receiver,
                    amount=amount,
                    tx_count_sender=tx_count_sender,
                    tx_count_receiver=tx_count_receiver,
                )
                if result["status"] == "FLAGGED":
                    st.error("Alert: suspicious transaction flagged.")
                else:
                    st.success("Transaction approved.")

    with right:
        st.subheader("Latest Result")
        if st.session_state.last_result:
            risk_card(st.session_state.last_result)
        else:
            st.info("Score a transaction to see fraud probability, risk, and status.")

    st.subheader("Recent Transactions")
    if st.session_state.processed_transactions:
        recent = pd.DataFrame(st.session_state.processed_transactions)
        st.dataframe(
            recent[
                [
                    "transaction_id",
                    "sender",
                    "receiver",
                    "amount",
                    "fraud_probability",
                    "risk",
                    "status",
                    "mined_block",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("No transactions processed in this dashboard session yet.")


def render_model_tab(metrics: dict[str, float], training_data: pd.DataFrame, importance: pd.DataFrame) -> None:
    st.subheader("Model Performance")
    cols = st.columns(4)
    for col, key in zip(cols, ["accuracy", "precision", "recall", "f1"]):
        col.metric(key.title(), f"{metrics[key]:.3f}")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Training Labels")
        label_counts = (
            training_data["label"]
            .map({0: "Legitimate", 1: "Fraud"})
            .value_counts()
            .rename_axis("label")
            .reset_index(name="count")
        )
        st.bar_chart(label_counts, x="label", y="count", width="stretch")

    with right:
        st.subheader("Feature Importance")
        chart_data = importance.head(10).sort_values("importance")
        st.bar_chart(chart_data, x="feature", y="importance", horizontal=True, width="stretch")

    st.subheader("Engineered Features")
    st.dataframe(importance, width="stretch", hide_index=True)


def render_blockchain_tab(blockchain: Blockchain) -> None:
    st.subheader("Blockchain State")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Blocks", len(blockchain.chain))
    col2.metric("Mined blocks", max(len(blockchain.chain) - 1, 0))
    col3.metric("Pending transactions", len(blockchain.pending_transactions))
    col4.metric("Chain valid", "Yes" if blockchain.is_chain_valid() else "No")

    ledger_json = json.dumps(blockchain.to_dict(), indent=2)
    save_col, download_col = st.columns([1, 1])
    with save_col:
        if st.button("Save ledger JSON", width="stretch"):
            blockchain.save_to_json(LEDGER_PATH)
            st.success(f"Saved to {LEDGER_PATH.name}")
    with download_col:
        st.download_button(
            "Download ledger JSON",
            data=ledger_json,
            file_name="blockchain_ledger.json",
            mime="application/json",
            width="stretch",
        )

    if blockchain.pending_transactions:
        st.subheader("Pending Transactions")
        st.dataframe(pd.DataFrame(blockchain.pending_transactions), width="stretch", hide_index=True)

    st.subheader("Blocks")
    for block in reversed(blockchain.chain):
        label = f"Block #{block.index} | {len(block.transactions)} tx | {block.hash[:14]}..."
        with st.expander(label, expanded=block.index == len(blockchain.chain) - 1):
            st.markdown(
                f"""
                <span class="chain-pill">Previous {block.previous_hash[:14]}...</span>
                <span class="chain-pill">Hash {block.hash[:14]}...</span>
                <span class="chain-pill">Nonce {block.nonce}</span>
                """,
                unsafe_allow_html=True,
            )
            st.json(block.to_dict())


def main() -> None:
    configure_page()
    detector, training_data, metrics, importance = load_detector()
    block_size, scenario = render_sidebar(detector)
    init_session(block_size)
    blockchain = st.session_state.blockchain

    st.markdown('<div class="app-title">Blockchain Fraud Detection Monitor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-subtitle">Score wallet transfers with ML, flag risky behavior, and write screened transactions into a SHA-256 linked blockchain.</div>',
        unsafe_allow_html=True,
    )

    tabs = st.tabs(["Monitor", "Model", "Blockchain"])
    with tabs[0]:
        render_monitor_tab(detector, blockchain, scenario)
    with tabs[1]:
        render_model_tab(metrics, training_data, importance)
    with tabs[2]:
        render_blockchain_tab(blockchain)


if __name__ == "__main__":
    main()
