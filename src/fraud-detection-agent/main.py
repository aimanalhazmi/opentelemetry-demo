# Custom Imports
from src.trace_fetcher import fetch_checkout_traces
from src.agent import call_agent
import src.demo_pb2 as demo_pb2

#Library Imports
from confluent_kafka import Consumer, KafkaError
from google.protobuf.json_format import MessageToDict
import os
import time
import sys
import concurrent.futures




def process_single_order(order_details, order_id):    
    try:
        # Fetch traces from Jaeger
        traces = fetch_checkout_traces(order_id)
        # Call the Gemini Agent
        decision = call_agent(traces, order_details)
        return decision
    except Exception as e:
        print(f"[{order_id}] ❌ Error processing order: {e}", flush=True)

def main():
    ####### Kafka Consumer Configuration #######
    kafka_broker = os.environ.get("KAFKA_BROKER", "kafka:9092")
    conf = {
        'bootstrap.servers': kafka_broker,
        'group.id': 'fraud-agent-group',
        'auto.offset.reset': 'earliest',
        'enable.auto.commit': True
    }
    consumer = Consumer(conf)
    consumer.subscribe(['orders'])
    ####### Kafka Consumer Configuration END #######

    
    print(f"Connecting to Kafka broker at {kafka_broker} and listening for orders...", flush=True)

    ####### MAIN LOOP #######
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        try:
            while True:
                msg = consumer.poll(timeout=1.0)
                if msg is None:
                    continue
                ####### Kafka Messages Error Handling #######
                if msg.error():
                    if msg.error().code() == KafkaError._PARTITION_EOF:
                        continue
                    elif msg.error().code() == KafkaError.UNKNOWN_TOPIC_OR_PART:
                        print("Waiting for 'orders' topic to be created...", flush=True)
                        time.sleep(3)
                        continue
                    else:
                        print(f"Fatal Kafka Error: {msg.error()}", flush=True)
                        continue
                ####### Kafka Messages Error Handling END #######

                ####### Extract and decode the Protobuf message and handover to Thread #######
                raw_bytes = msg.value()
                order_result = demo_pb2.OrderResult()
                
                try:
                    order_result.ParseFromString(raw_bytes)
                    print(order_result)
                    order_dict = MessageToDict(order_result, preserving_proto_field_name=True)
                    order_id = order_dict.get("order", {}).get("order_id", "UNKNOWN_ID")
                    executor.submit(process_single_order, order_dict, order_id)
                    
                except Exception as e:
                    print(f"Error in Message decrypting or in Thread Handover {msg.offset()}: {e}", flush=True)
                ####### Extract and decode the Protobuf message and handover to Thread #######
                
        except KeyboardInterrupt:
            print("\nShutting down gracefully...", flush=True)
        finally:
            consumer.close()
        
    ####### MAIN LOOP END #######


if __name__=='__main__':
    print("Hello world")