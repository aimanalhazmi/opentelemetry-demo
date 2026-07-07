from fraud_detection_rule_based.rules import build_rule_based_verdict

__all__ = ["build_rule_based_verdict"]


if __name__ == "__main__":
    import json

    print(json.dumps(build_rule_based_verdict({}), separators=(",", ": ")))
