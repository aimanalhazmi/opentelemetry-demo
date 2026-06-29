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
    Review the provided user traces and order details. Return a JSON response with two keys:
    1. "is_fraudulent": (boolean) true if the behavior is suspicious.
    2. "reason": (string) a concise explanation of why.
    """
    trace_data = """
    Timestamp: 2026-06-19T13:01:00Z
    Account_ID: usr_9942x
    Trace: 
    - Login attempt failed (Invalid Password)
    - Login attempt failed (Invalid Password)
    - 48 more rapid failed attempts in 2 seconds.
    - Password reset requested.
    - Location masked via proxy node.
    """
    order_details = ""
    max_retries=4
    data = order_details+trace_data
    for attempt in range(max_retries):
        try:
            print("Querying agent ...")
            response = client.models.generate_content(
                model="gemini-3.5-flash",
                contents=data,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.0,
                    response_mime_type="application/json"
                )
            )
            return response.text 
        
        # Raise an error if max_retries is hit
        except errors.ServerError as e:
            if attempt == max_retries - 1:
                print("Max retries reached. The server is completely overloaded.")
                raise e
            
            # Exponential Waiting
            wait_time = 2 ** attempt
            print(f"Server overloaded (503). Retrying in {wait_time} seconds... (Attempt {attempt + 1} of {max_retries})")
            time.sleep(wait_time)


try:
    result = call_agent("","")
    print("Final Result:")
    print(result)
except Exception as e:
    print(f"Failed to process trace: {e}")