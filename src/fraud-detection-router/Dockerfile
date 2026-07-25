FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir confluent-kafka protobuf \
    opentelemetry-sdk opentelemetry-exporter-otlp-proto-http
COPY main.py demo_pb2.py demo_order.py ./
CMD ["python", "-u", "main.py"]
