import requests
import json
import time

API_URL = "http://localhost:8000/generate-rule"

def run_test(name, prompt):
    print(f"\n--- Running Test: {name} ---")
    print(f"Prompt: {prompt}")
    
    payload = {"prompt": prompt}
    
    try:
        start_time = time.time()
        response = requests.post(API_URL, json=payload)
        duration = time.time() - start_time
        
        if response.status_code == 200:
            data = response.json()
            print(f"Status: Success ({duration:.2f}s)")
            print("Explanation:", data.get("explanation"))
            print("Used Keys:", data.get("used_keys"))
            print("Confidence Score:", data.get("confidence_score"))
            print("Key Mappings:")
            print(json.dumps(data.get("key_mappings"), indent=2))
            print("JSON Logic:")
            print(json.dumps(data.get("json_logic"), indent=2))
        else:
            print(f"Status: Error {response.status_code}")
            print(response.text)
    except Exception as e:
        print(f"Exception: {e}")
        print("Is the server running? (python -m app.main)")

def main():
    examples = [
        (
            "Example 1", 
            "Approve if bureau score > 700 and business vintage at least 3 years and applicant age between 25 and 60."
        ),
        (
            "Example 2",
            "Flag as high risk if wilful default is true OR overdue amount > 50000 OR bureau.dpd >= 90."
        ),
        (
            "Example 3",
            "Prefer applicants with tag ‘veteran’ OR with monthly_income > 1,00,000."
        ),
        (
            "Example 4 (Unknown Field)",
            "Approve if loan amount > 50000." 
        )
    ]

    print("Make sure the API server is running in another terminal!")
    for name, prompt in examples:
        run_test(name, prompt)
        print("............................")
        time.sleep(1)

if __name__ == "__main__":
    main()
