# Blockchain Fraud Detection Demo

Python demo that combines a simple SHA-256 linked blockchain with a machine learning fraud detector for transaction monitoring.

## Files

- `blockchain.py`: block, transaction, hash linking, chain validation, JSON persistence.
- `model.py`: feature engineering, Random Forest classifier, Isolation Forest anomaly signal, metrics, visualization.
- `main.py`: trains the model, scores new transactions, flags risky transfers, saves the ledger.
- `frontend.py`: Streamlit dashboard for scoring transactions, viewing model metrics, and inspecting blocks.

## Run

```bash
pip install -r requirements.txt
python main.py
```

## Run The Frontend

```bash
streamlit run frontend.py
```

## How The System Scales

For a real network such as Ethereum, the simulation layer would be replaced by ingestion from node RPC, archive providers, event logs, mempool streams, and indexers. Transactions can be enriched with wallet age, token transfers, contract call traces, gas behavior, known labels, graph features, velocity, counterparties, and historical balance changes. The model can run as a streaming risk service before settlement for mempool monitoring or after settlement for compliance workflows.

AI improves fraud detection because it learns behavior patterns instead of relying only on static rules. Supervised models catch known fraud signatures, while anomaly detection highlights new behavior such as transaction bursts, new wallets receiving large funds, unusual transfer timing, or sudden changes in sender frequency. In production, this should be paired with explainability, model monitoring, human review queues, and periodic retraining as attacker behavior changes.
