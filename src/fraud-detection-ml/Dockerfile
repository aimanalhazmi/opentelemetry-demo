FROM python:3.11-slim

WORKDIR /app


COPY fraud-shared /app/fraud-shared
RUN pip install --no-cache-dir ./fraud-shared

COPY fraud-detection-ml /app/fraud-detection-ml
WORKDIR /app/fraud-detection-ml

RUN pip install --no-cache-dir grpcio-tools \
 && python -m grpc_tools.protoc -I fraud_detection/proto \
        --python_out=fraud_detection/proto fraud_detection/proto/demo.proto


RUN pip install --no-cache-dir ".[serve,api]"

# Model path / feature mode / broker are supplied via env (see docker-compose).
CMD ["python", "-m", "fraud_detection.serve.app"]
