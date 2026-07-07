"""
Importing the test datasplit from fraud_shared and running the evaluation using DeepInfra.
Output: input test datasplit with an additional column 'verdict' containing the LLM's prediction
"""

from dotenv import load_dotenv, find_dotenv
import os
import concurrent.futures
from openai import OpenAI
import pandas as pd 
from pydantic import BaseModel
import time

# Move the class definition outside the function (Best practice for Pydantic)
class FraudResult(BaseModel):
    verdict: bool

def _run():
    env_path = find_dotenv(filename='.env.LLM_baseline')
    load_dotenv(dotenv_path=env_path, override=True)

    # 1. Initialize the client pointing to DeepInfra
    client = OpenAI(
        api_key=os.getenv("DEEPINFRA_API_KEY"),
        base_url="https://api.deepinfra.com/v1/openai"
    )
    
    # 2. Define the model
    MODEL_NAME = "meta-llama/Meta-Llama-3.1-8B-Instruct"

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

                            Pay strict attention to these specific relationships in the provided data:
                            - Location Mismatches: Does the `country` or `shipping_address` conflict with the `m_billing_address` or `m_ip_address`?
                            - Behavioral Anomalies: Compare `m_account_age_days` and `m_customer_age` against the `amount` and `quantity`. Is a brand new account making a massive purchase?
                            - Timing: Is the `transaction_hour` highly unusual for the user's timezone/country?
                            - Device/Payment: Are they using high-risk payment methods combined with unusual devices?

                            Analyze the signals step-by-step in your reasoning, then output your final boolean verdict.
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
        
    test_with_groundtruth_df = pd.read_json('../fraud_shared/dataset/splits/test.jsonl', lines=True)
    test_df = test_with_groundtruth_df.drop(columns=["label","order_id"])
    print(f"Starting evaluation of {len(test_df)} traces...")
    results = []
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=40) as executor:
        row_dictionaries = test_df.to_dict('records')
        futures = executor.map(evaluate_single_trace, row_dictionaries) 
        
        for i, result in enumerate(futures):
            results.append(result)
            if i % 10000 == 0:
                print(f"Processed {i}/{len(test_df)} requests. Latest result: {result}")
                
    print("Evaluation complete!")
    test_df['LLM_evaluation'] = results
    test_df.to_json('llm_results.jsonl', orient='records', lines=True)
    print(time.time()-start)

if __name__ == "__main__":
    _run()