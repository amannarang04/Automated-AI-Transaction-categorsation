import requests
import json

BASE_URL = "http://127.0.0.1:8000"

def reproduce_error():
    print("Attempting to reproduce Internal Server Error...")
    
    test_text = "test transaction"
    
    try:
        print(f"Sending request to {BASE_URL}/predict with text: '{test_text}'")
        response = requests.post(f"{BASE_URL}/predict", json={"text": test_text})
        
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.text}")
        
        if response.status_code == 500:
            print("❌ Reproduced Internal Server Error!")
        else:
            print("✅ Request successful (No 500 Error).")
            
    except Exception as e:
        print(f"❌ Connection Error: {e}")
        print("Is the backend server running?")

if __name__ == "__main__":
    reproduce_error()
