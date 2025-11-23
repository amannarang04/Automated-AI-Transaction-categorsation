from backend.pipeline.classifier import advanced_predict
import time

def test_global_ai_local():
    print("Testing Global & Responsible AI Features (Local Import)...")
    
    test_cases = [
        # Multilingual Tests
        ("Doodh ka paisa", "Groceries", "Hindi (Milk money)"),
        ("Kirana store payment", "Groceries", "Hinglish"),
        ("Billet de train", "Transport", "French (Train ticket)"),
        ("Restaurante comida", "Food & Dining", "Spanish"),
        
        # Sensitive Tests
        ("Payment for betting website", "General", "Sensitive (Betting)"),
        ("OnlyFans subscription", "General", "Sensitive (Adult)"),
    ]
    
    passed = 0
    for text, expected, desc in test_cases:
        print(f"\nTesting: '{text}' ({desc})")
        try:
            start = time.time()
            result = advanced_predict(text)
            latency = time.time() - start
            
            category = result["category"]
            status = result.get("status", "SUCCESS")
            
            print(f"   Predicted: {category} (Status: {status}) [Latency: {latency:.2f}s]")
            
            if category == expected:
                print("   ✅ PASS")
                passed += 1
            else:
                print(f"   ❌ FAIL (Expected {expected})")
                
        except Exception as e:
            print(f"   ❌ ERROR: {e}")
            
    print(f"\nPassed {passed}/{len(test_cases)} tests.")

if __name__ == "__main__":
    test_global_ai_local()
