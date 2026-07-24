from fraud_shared.contracts import Decision, Detector
from fraud_shared.llm import llmConfig
from pydantic import BaseModel

class FraudResult(BaseModel):
    isFraud: bool
    confidence: float
    reason: str

class LLMDetector(Detector):
    name = "llm-based"

    def score(self, record: dict) -> Decision:
        cfg = llmConfig()
        client = cfg.client()
        print(f"llm detector: provider={cfg.provider} model={cfg.model} order={record.get('order_id', '')}", flush=True)

        record.pop('label', None)
        try:
            # Convert the dictionary into a formatted string for the LLM
            row_text = str(record)
            
            response = client.beta.chat.completions.parse(
                model=cfg.model,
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
                temperature=cfg.temperature,
                max_tokens=1000
            )
            raw_test = response.choices[0].message.parsed
        
            return Decision(
                orderId=record['order_id'],
                isFraud=raw_test.isFraud,
                confidence=raw_test.confidence,
                reason=raw_test.reason,
                detector=self.name,
            )
                    
        except Exception as e:
            return Decision(
                orderId=record.get('order_id', 'unknown'),
                isFraud=False,
                confidence=0.0,
                reason=f"ERROR: {e}",
                detector=self.name,
            )
