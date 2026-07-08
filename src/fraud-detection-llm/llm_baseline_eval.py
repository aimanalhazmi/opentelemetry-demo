"""
Importing the test datasplit from fraud_shared and running the evaluation using DeepInfra. This works by simply running this script
Output: input test datasplit with an additional column 'verdict' containing the LLM's prediction
"""

from dotenv import load_dotenv, find_dotenv
import os
import concurrent.futures
from openai import OpenAI
import pandas as pd 
from pydantic import BaseModel
import time
import numpy as np
import json
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# Move the class definition outside the function (Best practice for Pydantic)
class FraudResult(BaseModel):
    isFraud: bool
    confidence: float
    reason: str
    
def _run():
    env_path = find_dotenv(filename='.env.LLM_baseline')
    load_dotenv(dotenv_path=env_path, override=True)

    # 1. Initialize the client pointing to DeepInfra
    client = OpenAI(
        api_key="3afpagaKpmoHDpaciHBVycTlbddcgyXy",#os.getenv("DEEPINFRA_API_KEY"),
        base_url="https://api.deepinfra.com/v1/openai"
    )
    
    # 2. Define the model
    MODEL_NAME = "meta-llama/Meta-Llama-3.1-70B-Instruct"

    def evaluate_single_trace(record:dict):
        """Sends an entire row to Llama to check for fraud."""
        try:
            # Convert the dictionary into a formatted string for the LLM
            row_text = str(record)
            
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
                            "reason": string // A 1 sentence explanation that led to your decision.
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
                max_tokens=1000     
            )
            raw_test = response.choices[0].message.parsed
            return {
                "is_fraud": raw_test.isFraud,
                "confidence": raw_test.confidence,
                "reason": raw_test.reason
            }
                    
        except Exception as e:
            return f"ERROR: {str(e)}"
        
    test_with_groundtruth_df = pd.read_json('../fraud-shared/dataset/splits/test.jsonl', lines=True)
    test_with_groundtruth_df = test_with_groundtruth_df.sample(frac=1, random_state=42).head(1000)
    test_df = test_with_groundtruth_df.drop(columns=["label","order_id"])
    sample = test_df.head(1).to_dict()
    result = evaluate_single_trace(sample)
    print(result)
    
    
    return
    
    print(f"Starting evaluation of {len(test_df)} traces...")
    results = []
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=40) as executor:
        row_dictionaries = test_df.to_dict('records')
        futures = executor.map(evaluate_single_trace, row_dictionaries) 
        
        for i, result in enumerate(futures):
            results.append(result)
            if i % 5000 == 0:
                print(f"Processed {i}/{len(test_df)} requests in {time.time()-start}. Latest result: {result}")
                
    print("Evaluation complete!")
    test_df['LLM_evaluation'] = results
    test_df['ground_truth'] = test_with_groundtruth_df['label']
    test_df['order_id'] = test_with_groundtruth_df['order_id']
    test_df.to_json('llm_results.jsonl', orient='records', lines=True)
    print(time.time()-start)

def _analyze_results():
    df = pd.read_json("llm_results.jsonl", lines=True)
    df['ground_truth']=np.where(df['ground_truth']=='legit',False,True)
    y_true = df["ground_truth"]
    y_pred = df['LLM_evaluation']
    print("y_true unique values:", y_true.unique(), "DataType:", y_true.dtype)
    print("y_pred unique values:", y_pred.unique(), "DataType:", y_pred.dtype)

    print("=== CLASSIFICATION REPORT ===")
    print(classification_report(y_true, y_pred))

    # ==========================================
    # APPROACH 2: The Confusion Matrix Breakdown
    # ==========================================
    print("=== CONFUSION MATRIX ===")
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    print(f"True Negatives (TN):  {tn}")
    print(f"False Positives (FP): {fp}  <- (Type I Error)")
    print(f"False Negatives (FN): {fn}  <- (Type II Error)")
    print(f"True Positives (TP):  {tp}\n")

    # ==========================================
    # APPROACH 3: Extract Individual Metrics as Variables
    # ==========================================
    accuracy  = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall    = recall_score(y_true, y_pred)
    f1        = f1_score(y_true, y_pred)

    print("=== INDIVIDUAL METRICS ===")
    print(f"Accuracy:  {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1-Score:  {f1:.2%}")
    
    
if __name__ == "__main__":
    _run()