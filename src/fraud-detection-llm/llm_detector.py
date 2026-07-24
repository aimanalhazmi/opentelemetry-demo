from fraud_shared.contracts import Decision, Detector
from dotenv import load_dotenv, find_dotenv
from openai import OpenAI
from pydantic import BaseModel
import json
import os

class FraudResult(BaseModel):
    isFraud: bool
    confidence: float
    reason: str
    
class LLMDetector(Detector):
    name = "llm-based"

    
    def score(self, record: dict) -> Decision:
        env_path = find_dotenv(filename='.env.LLM_baseline')
        load_dotenv(dotenv_path=env_path, override=True)

        # 1. Initialize the client pointing to DeepInfra
        client = OpenAI(
            api_key=os.getenv("DEEPINFRA_API_KEY"),
            base_url="https://api.deepinfra.com/v1/openai"
        )
        
        # 2. Define the model
        MODEL_NAME = "meta-llama/Llama-3.3-70B-Instruct"
        record.pop('label', None)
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
        
            return Decision(
                orderID=record['order_id'],
                isFraud=raw_test.isFraud,
                confidence=raw_test.confidence,
                reason=raw_test.reason,
                detector=self.name,
            )
                    
        except Exception as e:
            return f"ERROR: {str(e)}"
