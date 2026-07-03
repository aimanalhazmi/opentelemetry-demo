FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your python script AND the pre-compiled demo_pb2.py file
COPY src/ ./src/
COPY main.py .

CMD ["python", "-u", "main.py"]