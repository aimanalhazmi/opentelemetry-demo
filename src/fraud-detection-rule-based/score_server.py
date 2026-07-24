from fraud_shared.serve import run

from fraud_detection_rule_based.detector import RuleBasedDetector

if __name__ == "__main__":
    run(RuleBasedDetector())
