"""Shared detector contract, implemented by the rule, ML, LLM, and agent approaches.

Every approach implements score(record) -> Decision on a flat split record, so the
benchmark harness can run them the same way.
"""

from dataclasses import asdict, dataclass


@dataclass
class Decision:
    orderId: str
    isFraud: bool
    confidence: float
    reason: str
    detector: str

    def toDict(self) -> dict:
        return asdict(self)


class Detector:
    name: str = "base"

    def score(self, record: dict) -> Decision:
        raise NotImplementedError

    def metrics(self, decisions: dict, labels: dict) -> dict:
        """Extra metrics this approach reports, merged into its benchmark row.

        decisions maps order_id to the Decision returned by score. Override to add
        metrics only your approach has. Default none.
        """
        return {}
