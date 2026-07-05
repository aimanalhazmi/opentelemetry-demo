# fraud-detection-ml: ML fraud detector that consumes the `orders` topic.
# Build context is this directory (src/fraud-detection-ml).
#
# Prerequisite: train a model first so model_<mode>.joblib exists here
#   uv run python -m fraud_detection.ml_detector.train --features matched
# The .joblib is git-ignored but is copied into the image at build time.
FROM python:3.11-slim

WORKDIR /app

# Package sources + the vendored proto contract (.dockerignore keeps out .venv,
# caches, and the raw CSV).
COPY . /app/

# Regenerate the proto stub with THIS image's toolchain so the generated code
# and the protobuf runtime versions always match.
RUN pip install --no-cache-dir grpcio-tools \
 && python -m grpc_tools.protoc -I fraud_detection/proto \
        --python_out=fraud_detection/proto fraud_detection/proto/demo.proto

# Install the package with serving extras (confluent-kafka, protobuf).
RUN pip install --no-cache-dir ".[serve]"

# Model path / feature mode / broker are supplied via env (see docker-compose).
CMD ["python", "-m", "fraud_detection.serve.app"]
