FROM python:3.11-slim

WORKDIR /app

# data/ (-> /app/data) is the mount point for the PersistentVolume holding
# reference.db -- built once, offline, by build_reference_db.py from the
# training split. The agent mounts it read-only; nothing writes to it at
# runtime. This path must match build_reference_db.py's --db default and
# agent.py's REFERENCE_DB_PATH default (both resolve to /app/data/reference.db
# -- one level above the fraud_detection_agent/ package directory).
RUN mkdir -p data

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

<<<<<<< HEAD:src/fraud-detection-agent/Dockerfile
# fraud_detection_agent/ package -- only the modules agent.py's Kafka runtime
# actually needs (run_local.py, inject_capture.py, build_reference_db.py,
# detector.py etc. are dev/eval tooling, not part of this image).
#
# Protobuf generated code. Regenerate with:
#   python -m grpc_tools.protoc -I../../pb --python_out=fraud_detection_agent --grpc_python_out=fraud_detection_agent ../../pb/demo.proto
COPY fraud_detection_agent/__init__.py fraud_detection_agent/
COPY fraud_detection_agent/demo_pb2.py fraud_detection_agent/
COPY fraud_detection_agent/risk_bands.py fraud_detection_agent/
COPY fraud_detection_agent/tools.py fraud_detection_agent/
COPY fraud_detection_agent/llm_backends.py fraud_detection_agent/
COPY fraud_detection_agent/agent.py fraud_detection_agent/

# The agent consumes the Kafka orders topic, evaluates each order's
# fraud-signal fields against reference.db via its four tools, and calls
# the configured LLM provider for each order (LLM_PROVIDER=gemini, default,
# or deepinfra -- see llm_backends.py). No SQLite writes happen at runtime.
# Run as a module (not a bare script path) so fraud_detection_agent's
# absolute imports resolve with /app on sys.path.
CMD ["python", "-u", "-m", "fraud_detection_agent.agent"]
=======
# Copy your python script AND the pre-compiled demo_pb2.py file
COPY src/ ./src/
COPY main.py .

CMD ["python", "-u", "main.py"]
>>>>>>> LLM-baseline:src/fraud-detection-llm/Dockerfile
