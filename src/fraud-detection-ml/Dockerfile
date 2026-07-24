FROM python:3.11-slim

WORKDIR /app

COPY . /app/

RUN pip install --no-cache-dir grpcio-tools \
 && python -m grpc_tools.protoc -I fraud_detection/proto \
        --python_out=fraud_detection/proto fraud_detection/proto/demo.proto

# Install the package with serving extras (confluent-kafka, protobuf).
RUN pip install --no-cache-dir ".[serve,api]"

# Model path / feature mode / broker are supplied via env (see docker-compose).
CMD ["python", "-m", "fraud_detection.serve.app"]
