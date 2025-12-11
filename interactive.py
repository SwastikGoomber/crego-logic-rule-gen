import requests
import json
import time

API_URL = "http://localhost:8000/generate-rule"

def generate_rule(prompt):
    print(f"\nSending request...")
    start_time = time.time()
    try:
        response = requests.post(API_URL, json={"prompt": prompt})
        duration = time.time() - start_time
        
        if response.status_code == 200:
            data = response.json()
            print(f"\n--- Success ({duration:.2f}s) ---")
            print(f"Explanation: {data.get('explanation')}\n")
            
            print("JSON Logic:")
            print(json.dumps(data.get("json_logic"), indent=2))
            
            print("\nKey Mappings:")
            print(json.dumps(data.get("key_mappings"), indent=2))
            
            print(f"\nConfidence Score: {data.get('confidence_score')}")
        else:
            print(f"\nError {response.status_code}:")
            print(response.text)
            
    except Exception as e:
        print(f"\nRequest failed: {e}")
        print("Ensure the server is running at http://localhost:8000")

def main():
    print("=== JSON Logic Generator Interactive CLI ===")
    print("Ensure the API server is running in another terminal.")
    print("Type 'exit' or 'quit' to stop.\n")
    
    while True:
        try:
            prompt = input("Enter your rule prompt: ").strip()
            if not prompt:
                continue
            
            if prompt.lower() in ['exit', 'quit']:
                print("Goodbye!")
                break
                
            generate_rule(prompt)
            print("-" * 50 + "\n")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break

if __name__ == "__main__":
    main()

