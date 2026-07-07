FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rule-based worker and the pre-compiled protobuf module.
COPY demo_pb2.py .
COPY rule_based_agent.py .
COPY rule_based_service.py .

CMD ["python", "-u", "rule_based_service.py"]
