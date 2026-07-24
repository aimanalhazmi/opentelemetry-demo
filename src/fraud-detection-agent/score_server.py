from fraud_shared.serve import run

from fraud_detection_agent.detector import AgentDetector

if __name__ == "__main__":
    run(AgentDetector())
