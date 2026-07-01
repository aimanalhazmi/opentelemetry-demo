FROM python:3.11-slim

WORKDIR /app

# /data is the mount point for the shared PersistentVolume that both
# dataprovider (writer) and agent (reader) pods use for the SQLite DB.
RUN mkdir -p /data

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Protobuf + gRPC generated code
# demo_pb2_grpc.py: copy from src/product-reviews/ or regenerate with:
#   python -m grpc_tools.protoc -I../../pb --python_out=. --grpc_python_out=. ../../pb/demo.proto
COPY demo_pb2.py .
COPY demo_pb2_grpc.py .

# Application modules
COPY dataprovider.py .
COPY tools.py .
COPY agent.py .

# The agent runs the Kafka consumer loop, persists orders to SQLite,
# and calls Gemini for each order. dataprovider.py can still be run
# standalone (e.g. python dataprovider.py) to pre-seed the DB.
CMD ["python", "-u", "agent.py"]
