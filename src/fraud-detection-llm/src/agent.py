import os
import time
from google import genai
from google.genai import types, errors
from dotenv import load_dotenv


def call_agent(trace_data:str, order_details:str):
    load_dotenv()
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    system_prompt = """
    You are a strict security and fraud detection analyzer. 
    Review the provided user order details and traces. Return a JSON response with two keys:
    1. "is_fraudulent": (boolean) true if the behavior is suspicious.
    2. "reason": (string) a concise explanation of why.
    """
    max_retries=4
    order_details_to_str = str(order_details)
    data = order_details_to_str + ' ' + trace_data
    #print(data)
    for attempt in range(max_retries):
        try:
            print("Querying LLM ...")
            response = client.models.generate_content(
                model="gemini-3.5-flash",
                contents=data,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.0,
                    response_mime_type="application/json"
                )
            )
            return {
                'status':'SUCCESS',
                'message': response.text 
            }
        
        # Raise an error if max_retries is hit
        except errors.ServerError as e:
            if attempt == max_retries - 1:
                print("Max retries reached. The server is completely overloaded.")
                return {'status':'FAILED',
                        'message':'max retries reached. '}
            
            # Exponential Waiting
            wait_time = 2 ** attempt
            print(f"Server overloaded (503). Retrying in {wait_time} seconds... (Attempt {attempt + 1} of {max_retries})")
            time.sleep(wait_time)