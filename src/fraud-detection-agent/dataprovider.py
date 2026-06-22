import sys
import os
import time
from confluent_kafka import Consumer, KafkaError
from google.protobuf.json_format import MessageToJson

# Import the generated Protobuf class (Make sure you ran the protoc command first!)
try:
    import demo_pb2
except ImportError:
    print("Error: Could not import demo_pb2.py.", flush=True)
    print("Please run the 'python -m grpc_tools.protoc...' command first!", flush=True)
    sys.exit(1)

def fetch_all_orders():
    """
    Connects to Kafka, fetches all historical messages from the 'orders' topic,
    and decodes them from Protobuf into readable JSON.
    """
    
    # Configure the Kafka Consumer
    # We use an environment variable so Docker Compose can inject the broker address.
    # Fallback is "kafka:9092" for the internal Docker network.
    kafka_broker = os.environ.get("KAFKA_BROKER", "kafka:9092")
    
    conf = {
        'bootstrap.servers': kafka_broker,
        'group.id': 'order-history-reader',   # Consumer group ID
        'auto.offset.reset': 'earliest',      # 'earliest' forces it to read from the very beginning of time
        'enable.auto.commit': False           # Don't commit offsets, so we can re-read if we restart the script
    }

    consumer = Consumer(conf)
    consumer.subscribe(['orders'])
    
    print(f"Connecting to Kafka broker at {kafka_broker} and fetching all processed orders...", flush=True)
    print("Press Ctrl+C to stop.\n", flush=True)
    print("Working ...")
    
    try:
            
        while True:
            # Poll for new messages
            msg = consumer.poll(timeout=1.0)
            
            if msg is None:
                continue
                
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    # Reached the end of the topic history, but keep listening for new ones
                    continue
                elif msg.error().code() == KafkaError.UNKNOWN_TOPIC_OR_PART:
                    print("Waiting for 'orders' topic to be created...", flush=True)
                    time.sleep(3)
                    continue
                else:
                    print(f"Kafka Error: {msg.error()}", flush=True)
            
            # 1. Get the raw binary payload
            raw_bytes = msg.value()
            
            # 2. Create an empty Protobuf OrderResult object
            order_result = demo_pb2.OrderResult()
            
            try:
                # 3. Parse the binary data into the object
                order_result.ParseFromString(raw_bytes)
                
                # 4. Convert the Protobuf object into a clean, formatted JSON string
                order_json = MessageToJson(order_result, preserving_proto_field_name=True, indent=2)
                
                print("-" * 50, flush=True)
                print(f"ORDER RECEIVED (Offset: {msg.offset()})", flush=True)
                print("-" * 50, flush=True)
                print(order_json, flush=True)
                print("\n", flush=True)
                
            except Exception as e:
                print(f"Failed to decode message at offset {msg.offset()}: {e}", flush=True)

    except KeyboardInterrupt:
        print("\nStopping consumer...", flush=True)
    finally:
        # Close down consumer to commit final offsets.
        consumer.close()

if __name__ == "__main__":
    fetch_all_orders()