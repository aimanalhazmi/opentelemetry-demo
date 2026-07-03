import sys
import os
import time
from confluent_kafka import Consumer, KafkaError
from google.protobuf.json_format import MessageToJson


def fetch_all_orders():
    """
    Connects to Kafka, fetches all historical messages from the 'orders' topic,
    and decodes them from Protobuf into readable JSON.
    """
    try:
        import demo_pb2
    except ImportError:
        print("Error: Could not import demo_pb2.py.", flush=True)
        print("Please run the 'python -m grpc_tools.protoc...' command first!", flush=True)
        sys.exit(1)

    # Configuration of Kafka Consumer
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

    try:
            
        while True:
            print("...")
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
            
            # Get the raw binary payload
            raw_bytes = msg.value()
            
            # Create an empty Protobuf OrderResult object
            order_result = demo_pb2.OrderResult()
            
            try:
                # Parse the binary data into the object
                order_result.ParseFromString(raw_bytes)
                
                # Convert the Protobuf object into a clean, formatted JSON string
                order_json = MessageToJson(order_result, preserving_proto_field_name=True, indent=2)
                tracking_id = None
                print(order_json['order_id'])
                # print("-" * 50, flush=True)
                # print(f"ORDER RECEIVED (Offset: {msg.offset()})", flush=True)
                # print("-" * 50, flush=True)
                # print(order_json, flush=True)
                # print("\n", flush=True)
                return order_json, tracking_id
                
            except Exception as e:
                print(f"Failed to decode message at offset {msg.offset()}: {e}", flush=True)

    except KeyboardInterrupt:
        print("\nStopping consumer...", flush=True)
    finally:
        consumer.close()

if __name__ == "__main__":
    fetch_all_orders()