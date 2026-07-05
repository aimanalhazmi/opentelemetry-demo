FROM python:3.11-slim

WORKDIR /app

# data/ (-> /app/data) is the mount point for the PersistentVolume holding
# reference.db -- built once, offline, by build_reference_db.py from the
# training split. The agent mounts it read-only; nothing writes to it at
# runtime. This path must match build_reference_db.py's --db default and
# agent.py's REFERENCE_DB_PATH default (both "data/reference.db").
RUN mkdir -p data

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Protobuf generated code. Regenerate with:
#   python -m grpc_tools.protoc -I../../pb --python_out=. --grpc_python_out=. ../../pb/demo.proto
COPY demo_pb2.py .

# Application modules
COPY risk_bands.py .
COPY tools.py .
COPY agent.py .

# The agent consumes the Kafka orders topic, evaluates each order's
# fraud-signal fields against reference.db via its four tools, and calls
# Gemini for each order. No SQLite writes happen at runtime.
CMD ["python", "-u", "agent.py"]
