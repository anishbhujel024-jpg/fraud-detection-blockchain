"""Minimal blockchain simulation for transaction fraud monitoring."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


def _json_default(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _stable_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, default=_json_default, separators=(",", ":"))


@dataclass
class Transaction:
    sender: str
    receiver: str
    amount: float
    timestamp: datetime
    tx_count_sender: int
    tx_count_receiver: int
    transaction_id: str = field(default_factory=lambda: uuid4().hex)
    fraud_probability: float | None = None
    risk: str | None = None
    status: str = "PENDING"

    def to_dict(self) -> dict[str, Any]:
        return {
            "transaction_id": self.transaction_id,
            "sender": self.sender,
            "receiver": self.receiver,
            "amount": round(float(self.amount), 2),
            "timestamp": self.timestamp.isoformat(),
            "tx_count_sender": int(self.tx_count_sender),
            "tx_count_receiver": int(self.tx_count_receiver),
            "fraud_probability": self.fraud_probability,
            "risk": self.risk,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Transaction":
        timestamp = data.get("timestamp")
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp)
        return cls(
            sender=data["sender"],
            receiver=data["receiver"],
            amount=float(data["amount"]),
            timestamp=timestamp,
            tx_count_sender=int(data["tx_count_sender"]),
            tx_count_receiver=int(data["tx_count_receiver"]),
            transaction_id=data.get("transaction_id", uuid4().hex),
            fraud_probability=data.get("fraud_probability"),
            risk=data.get("risk"),
            status=data.get("status", "PENDING"),
        )


@dataclass
class Block:
    index: int
    transactions: list[dict[str, Any]]
    previous_hash: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    nonce: int = 0
    hash: str = ""

    def __post_init__(self) -> None:
        if not self.hash:
            self.hash = self.calculate_hash()

    def calculate_hash(self) -> str:
        block_payload = {
            "index": self.index,
            "timestamp": self.timestamp.isoformat(),
            "transactions": self.transactions,
            "previous_hash": self.previous_hash,
            "nonce": self.nonce,
        }
        return hashlib.sha256(_stable_json(block_payload).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "timestamp": self.timestamp.isoformat(),
            "transactions": self.transactions,
            "previous_hash": self.previous_hash,
            "nonce": self.nonce,
            "hash": self.hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Block":
        return cls(
            index=int(data["index"]),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            transactions=list(data["transactions"]),
            previous_hash=data["previous_hash"],
            nonce=int(data.get("nonce", 0)),
            hash=data["hash"],
        )


class Blockchain:
    """Simple SHA-256 linked blockchain with batched transaction blocks."""

    def __init__(self, block_size: int = 3) -> None:
        self.block_size = block_size
        self.chain: list[Block] = [self._create_genesis_block()]
        self.pending_transactions: list[dict[str, Any]] = []

    @staticmethod
    def _create_genesis_block() -> Block:
        return Block(index=0, transactions=[], previous_hash="0")

    @property
    def latest_block(self) -> Block:
        return self.chain[-1]

    def add_transaction(self, transaction: Transaction | dict[str, Any]) -> dict[str, Any]:
        tx = transaction.to_dict() if isinstance(transaction, Transaction) else dict(transaction)
        tx.setdefault("transaction_id", uuid4().hex)
        self.pending_transactions.append(tx)

        mined_block = None
        if len(self.pending_transactions) >= self.block_size:
            mined_block = self.mine_pending_transactions()

        return {"transaction": tx, "mined_block": mined_block.to_dict() if mined_block else None}

    def mine_pending_transactions(self) -> Block | None:
        if not self.pending_transactions:
            return None

        block = Block(
            index=len(self.chain),
            transactions=self.pending_transactions.copy(),
            previous_hash=self.latest_block.hash,
        )
        self.chain.append(block)
        self.pending_transactions.clear()
        return block

    def is_chain_valid(self) -> bool:
        for i in range(1, len(self.chain)):
            current = self.chain[i]
            previous = self.chain[i - 1]
            if current.hash != current.calculate_hash():
                return False
            if current.previous_hash != previous.hash:
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain": [block.to_dict() for block in self.chain],
            "pending_transactions": self.pending_transactions,
            "is_valid": self.is_chain_valid(),
        }

    def save_to_json(self, file_path: str | Path) -> Path:
        path = Path(file_path)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load_from_json(cls, file_path: str | Path) -> "Blockchain":
        payload = json.loads(Path(file_path).read_text(encoding="utf-8"))
        blockchain = cls()
        blockchain.chain = [Block.from_dict(block) for block in payload["chain"]]
        blockchain.pending_transactions = payload.get("pending_transactions", [])
        if not blockchain.is_chain_valid():
            raise ValueError("Loaded blockchain failed hash validation")
        return blockchain
