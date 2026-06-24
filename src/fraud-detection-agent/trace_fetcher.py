import os
import sys
import requests
from datetime import datetime

def fetch_checkout_traces(target_order_id):
    """
    Fetches the trace from Jaeger based on a target-order-ID.
    Strips away boilerplate and keeps vital Information. 
    """
    jaeger_base_url = os.environ.get("JAEGER_API_URL", "http://localhost:8080")

    print("=" * 60)
    print(f"Fetching ordering trace")
    print("=" * 60)

    # GET Request to Jaeger
    try:
        services_resp = requests.get(f"{jaeger_base_url}/jaeger/ui/api/traces?service=checkout&app.order.id={target_order_id}&limit=1", timeout=5)
        services_resp.raise_for_status()
        services = services_resp.json().get("data", [])
    except Exception as e:
        print(f"Error: Unable to connect to Jaeger API. Details: {e}")
        sys.exit(1)
    
    KEEP_PREFIXES = ('app.', 'enduser.')
    KEEP_EXACT = ('http.response.status_code', 'error', 'user_agent.original')
    FLATTENED_TRACE = ""

    # Creates a mapping for the process to Service 
    processmap = {}
    for key in services[0]['processes'].keys():
        processmap[key]=services[0]['processes'][key]['serviceName']

    # Filtering for relevant information
    for span in services[0]['spans']:
        #logs = None if span['logs']==None else span['logs'] # For now disregard logs as its too bloated and doesnt offer much value
        operation_name = span['operationName']                                      
        duration = span['duration']
        processID = processmap[span['processID']]
        starttime = span['startTime']
        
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

if __name__ == "__main__":
    target = "5af80dd2-6f06-11f1-a967-a2d9b3b1a8b8"
    result = fetch_checkout_traces(target_order_id=target)
    print(result)