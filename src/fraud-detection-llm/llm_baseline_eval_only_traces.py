"""
Importing the test datasplit from fraud_shared and running the evaluation using DeepInfra. To run this, run the opentelemetry shop in full mode. and simply run this script.
Output: input test datasplit with an additional column 'verdict' containing the LLM's prediction and additional column traces
"""

from dotenv import load_dotenv, find_dotenv
import os
import concurrent.futures
from openai import OpenAI
import pandas as pd 
from pydantic import BaseModel
import time
import requests
import json
import secrets
from src.trace_fetcher import fetch_checkout_traces

# Move the class definition outside the function (Best practice for Pydantic)
class FraudResult(BaseModel):
    verdict: bool

def _run():
    def evaluate_single_trace(row_dict):
        """Sends an entire row to Llama to check for fraud."""
        try:
            # Convert the dictionary into a formatted string for the LLM
            row_text = str(row_dict)
            
            response = client.beta.chat.completions.parse(
                model=MODEL_NAME,
                response_format=FraudResult,
                messages=[
                    {
                        "role": "system", 
                        "content": """You are an expert cybersecurity and anti-fraud AI analyzer. Your task is to evaluate a single row of user order data for payment fraud or system abuse.
                            To be noted, the shipping addresses and country have been anonymsed for privacy reason. But you can assume that they are real. 
                            Pay strict attention to these specific relationships in the provided data:
                            - Behavioral Anomalies: Compare `m_account_age_days` and `m_customer_age` against the `amount` and `quantity`. Is a brand new account making a massive purchase?
                            - Timing: Is the `transaction_hour` highly unusual for the user's timezone/country?
                            - Device/Payment: Are they using high-risk payment methods combined with unusual devices?

                           Follow the strict Output structure of:
                           {
                            "isFraud": boolean, // true if fraudulent, false if legitimate
                            "confidence": float, // A value between 0.0 and 1.0 indicating your certainty
                            "reason": string // A concise, 2-to-3 sentence explanation of the specific behavioral anomalies (or lack thereof) that led to your decision.
                            }
                            
                            """
                    },
                    {
                        "role": "user", 
                        # Feed the full row string to the LLM
                        "content": f"Order Details:\n{row_text}" 
                    }
                ],
                temperature=0.0, 
                max_tokens=20     
            )
            final_result = response.choices[0].message.parsed
            return final_result.verdict
            
        except Exception as e:
            return f"ERROR: {str(e)}"
    
    def process_single_trace(order_row):
        def _generate_w3c_traceparent():
            """
            Generates a valid W3C OpenTelemetry traceparent header.
            Format: 00-<32-char-hex-trace-id>-<16-char-hex-span-id>-01
            """
            trace_id = secrets.token_hex(16)
            span_id = secrets.token_hex(8)
            traceparent = f"00-{trace_id}-{span_id}-01"
            return traceparent, trace_id
        
        def _buildpayload(order_row):
            
            payload_checkout = {"userId":str(order_row['m_customer_id']),
                    "email":"someone@example.com",
                    "address": {
                            "streetAddress": str(order_row['streetaddress']),
                            "state": str(order_row['state']),
                            "country": str(order_row['country']),
                            "city": str(order_row['city']),
                            "zipCode": str(order_row['zipcode'])
                        },
                    "userCurrency":"EUR",
                    "creditCard":{
                            "creditCardCvv":672,
                            "creditCardExpirationMonth":1,
                            "creditCardExpirationYear":2030,
                            "creditCardNumber":"4432-8015-6152-0454"}
                    }
            payload_cart = {"item":{"productId":"6E92ZMYYFZ","quantity":order_row['quantity']},"userId":str(order_row['m_customer_id'])}
            return payload_checkout, payload_cart
        
        def _sendrequest(payload_checkout,payload_cart,traceparent_header):
            """
            Sending a Post request to the Cart and then to the Checkout service, which then kicks of the traces
            """
            headers = {
                "traceparent": traceparent_header,
                "Content-Type": "application/json"
            }
            try:
                # Send the payload as JSON
                response = requests.post("http://localhost:8080/api/cart?currencyCode=EUR", json=payload_cart,headers=headers, timeout=(2,20))
            except requests.exceptions.RequestException as e:
                print(f"\n❌ Connection Failed: {e}")
                print("Make sure your OpenTelemetry shop is actively running and the API_URL is correct.")
            time.sleep(1)
            try:
                # Send the payload as JSON
                response = requests.post("http://localhost:8080/api/checkout?checkout?currencyCode=EUR", json=payload_checkout,headers=headers, timeout=(2,20))
            except requests.exceptions.RequestException as e:
                print(f"\n❌ Connection Failed: {e}")
                print("Make sure your OpenTelemetry shop is actively running and the API_URL is correct.")

        payload_checkout, payload_cart = _buildpayload(order_row)
        traceparent_header, trace_id = _generate_w3c_traceparent()
        _sendrequest(payload_checkout, payload_cart, traceparent_header)
        return trace_id
      
    def fetch_single_trace(trace_id):
        try:
            return fetch_checkout_traces(trace_id)
        except Exception as e:
            return None
    
    env_path = find_dotenv(filename='.env.LLM_baseline')
    load_dotenv(dotenv_path=env_path, override=True)

    # 1. Initialize the client pointing to DeepInfra
    client = OpenAI(
        api_key="3afpagaKpmoHDpaciHBVycTlbddcgyXy",#os.getenv("DEEPINFRA_API_KEY"),
        base_url="https://api.deepinfra.com/v1/openai"
    )
    
    # 2. Define the model
    MODEL_NAME = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    
    # 3. Do Datapreparation
    test_with_groundtruth_df = pd.read_json('../fraud-shared/dataset/splits/test.jsonl', lines=True)
    test_with_groundtruth_df = test_with_groundtruth_df.sample(frac=1, random_state=42).head(1000)
    test_df = test_with_groundtruth_df.drop(columns=["label","order_id"])
    test_df['zipcode'] = test_df['shipping_address'].str.split(' ').str[-1]
    test_df['state'] = test_df['shipping_address'].str.split(' ').str[-2]
    test_df['streetaddress'] = test_df['shipping_address'].str.split('\n').str[0]
    test_df['city'] = test_df['shipping_address'].str.split('\n').str[1].str.split(',').str[0]
    print(f"Starting evaluation of {len(test_df)} traces...")
    start = time.time()

    #4. Sending Requests
    row_dictionaries = test_df.to_dict('records')
    with concurrent.futures.ThreadPoolExecutor(max_workers=40) as executor:
            trace_ids = list(executor.map(process_single_trace, row_dictionaries))
    print("Requests send.")
    time.sleep(15)
    print("Fetching traces")
    # 5. Fetching Traces
    with concurrent.futures.ThreadPoolExecutor(max_workers=40) as executor:
        flattened_traces = list(executor.map(fetch_single_trace, trace_ids))
    print("Fetching complete!")
    test_df['traces']=flattened_traces
    print(time.time()-start)
    
    results = []
    start = time.time()
    # 6. LLM Evaluation
    with concurrent.futures.ThreadPoolExecutor(max_workers=40) as executor:
        row_dictionaries = test_df.to_dict('records')
        futures = executor.map(evaluate_single_trace, row_dictionaries) 
        
        for i, result in enumerate(futures):
            results.append(result)
    
    print("Evaluation complete!")
    test_df['LLM_evaluation'] = results
    test_df['ground_truth'] = test_with_groundtruth_df['label']
    test_df['order_id'] = test_with_groundtruth_df['order_id']
    test_df.to_json('llm_results_with_traces.jsonl', orient='records', lines=True)
    print(time.time()-start)
    
if __name__ == "__main__":
    _run()



