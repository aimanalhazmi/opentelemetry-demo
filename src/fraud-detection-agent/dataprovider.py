import sys
import os
from confluent_kafka import Consumer, KafkaError
from google.protobuf.json_format import MessageToJson

# Import the generated Protobuf class (Make sure you ran the protoc command first!)
try:
    import demo_pb2
except ImportError:
    print("Error: Could not import demo_pb2.py.")
    print("Please run the 'python -m grpc_tools.protoc...' command first!")
    sys.exit(1)

def fetch_all_orders():
    """
    Connects to Kafka, fetches all historical messages from the 'orders' topic,
    and decodes them from Protobuf into readable JSON.
    """
    
    # Configure the Kafka Consumer
    # 'localhost:9092' assumes you are running this script on your host machine 
    # outside of the Docker network. Docker-compose exposes port 9092 to your host.
    conf = {
        'bootstrap.servers': os.environ.get("KAFKA_BROKER", ... ),
        'group.id': 'order-history-reader',   # Consumer group ID
        'auto.offset.reset': 'earliest',      # 'earliest' forces it to read from the very beginning of time
        'enable.auto.commit': False           # Don't commit offsets, so we can re-read if we restart the script
    }

    consumer = Consumer(conf)
    consumer.subscribe(['orders'])
    
    print("Connecting to Kafka and fetching all processed orders...")
    print("Press Ctrl+C to stop.\n")
    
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
                else:
                    print(f"Kafka Error: {msg.error()}")
                    break
            
            # 1. Get the raw binary payload
            raw_bytes = msg.value()
            
            # 2. Create an empty Protobuf OrderResult object
            order_result = demo_pb2.OrderResult()
            
            try:
                # 3. Parse the binary data into the object
                order_result.ParseFromString(raw_bytes)
                
                # 4. Convert the Protobuf object into a clean, formatted JSON string
                order_json = MessageToJson(order_result, preserving_proto_field_name=True, indent=2)
                
                print("-" * 50)
                print(f"ORDER RECEIVED (Offset: {msg.offset()})")
                print("-" * 50)
                print(order_json)
                print("\n")
                
            except Exception as e:
                print(f"Failed to decode message at offset {msg.offset()}: {e}")

    except KeyboardInterrupt:
        print("\nStopping consumer...")
    finally:
        # Close down consumer to commit final offsets.
        consumer.close()

if __name__ == "__main__":
    fetch_all_orders()