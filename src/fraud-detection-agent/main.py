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

def process_single_order(order_details, trace_id):    
    try: 
        # Fetch traces from Jaeger
        traces = fetch_checkout_traces(trace_id)
        if traces == None:
            print("Traces not found")
        # Call the Gemini Agent
        decision = call_agent(traces, order_details)
        return decision
    except Exception as e:
        print(f"[{trace_id}] ❌ Error processing order: {e}", flush=True)

def return_llm_decision(future):
    result = future.result()
    if result["status"] == "SUCCESS":
            print(result)
    else:
        print(result['message'], flush=True)
        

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
                msg = consumer.poll(timeout=10.0)
                if msg is None:
                    time.sleep(1)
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
                    order_dict = MessageToDict(order_result, preserving_proto_field_name=True)
                    print(msg.headers())
                    headers = msg.headers()
                    for (a,b) in headers:
                        if a=='traceparent':
                            trace = b.decode('utf-8').split('-')
                            trace_id = trace[1]
                    result = executor.submit(process_single_order, order_dict, trace_id)
                    result.add_done_callback(return_llm_decision)
                    
                except Exception as e:
                    print(f"Error in Message decrypting or in Thread Handover {msg.offset()}: {e}", flush=True)
                
        except KeyboardInterrupt:
            print("\nShutting down gracefully...", flush=True)
        finally:
            consumer.close()
        
    ####### MAIN LOOP END #######


if __name__=='__main__':
    print("hello world.")
    main()