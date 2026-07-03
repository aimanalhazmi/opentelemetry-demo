import os
import sys
import requests
from dotenv import load_dotenv
import time

def fetch_checkout_traces(trace_id):
    """
    Fetches the trace from Jaeger based on a target-order-ID.
    Strips away boilerplate and keeps vital Information. 
    """
    load_dotenv()
    jaeger_base_url = os.environ.get("JAEGER_API_URL", "http://jaeger:16686")
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json" 
        }
    services = None
    delay = 2
    max_retries = 4
    back_off = 1.5
    for attempt in range(max_retries):
        try:
            resp = requests.get(
                f"{jaeger_base_url}/jaeger/ui/api/traces/{trace_id}",
                timeout=5,
                headers=headers)
            if resp.status_code == 404:
                print(f"[{trace_id}] Not found yet (attempt {attempt+1}/{max_retries}), retrying in {delay}s...")
            else:
                resp.raise_for_status()
                data = resp.json().get("data")
                if data:
                    services = data
                    break
                print(f"[{trace_id}] Empty trace data (attempt {attempt+1}/{max_retries}), retrying in {delay}s...")
        except requests.exceptions.RequestException as e:
            print(f"[{trace_id}] Request error (attempt {attempt+1}/{max_retries}): {e}")

        time.sleep(delay)
        delay *= back_off  # exponential backoff

    if not services:
        print(f"[{trace_id}] Trace not found after {max_retries} attempts.")
        return None
    KEEP_PREFIXES = ('app.', 'enduser.')
    KEEP_EXACT = ('http.response.status_code', 'error', 'user_agent.original')
    FLATTENED_TRACE = ""

    # Creates a mapping for the process to Service 
    processmap = {}
    for key in services[0]['processes'].keys():
        processmap[key]=services[0]['processes'][key]['serviceName']
    
    print("tracefetcher.py: Process map created.")
    # Filtering for relevant information
    time_0= 1783073101432104
    for span in services[0]['spans']:
        #logs = None if span['logs']==None else span['logs'] # For now disregard logs as its too bloated and doesnt offer much value
        operation_name = span['operationName']                                      
        duration = span['duration']
        processID = processmap[span['processID']]
        starttime = (int(span['startTime'])-time_0)/1000000

        # Filters through the tags and keeps the ones defined in KEEP_PREFIXES and KEEP_EXACT
        tags = span['tags']
        clean_tags = {}
        for tag in tags:
            key = tag.get('key','')
            value = tag.get('value')
            if (key.startswith(KEEP_PREFIXES) or key in KEEP_EXACT )and value!='':
                clean_key = key.replace('app.', '').replace('http.response.', '')
                clean_tags[clean_key] = value

        # Aggregates to a whole String to return
        FLATTENED_TRACE+= f"[{processID}]:{operation_name} | started: {starttime}, took: {int(duration/1000)}ms | Details: {clean_tags} \n"
    return FLATTENED_TRACE
