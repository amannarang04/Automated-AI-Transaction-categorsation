import json
import os
import sqlite3
from backend.pipeline.classifier import reload_config, CONFIG_PATH

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "feedback.db")

def retrain_model():
    """
    Reads feedback from the database and updates taxonomy.json.
    This is a 'Self-Learning Stub' that improves the rule-based mapping.
    """
    print("Starting retraining process...")
    
    try:
        # 1. Read Feedback
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT text, correct_label FROM feedback")
        feedback_data = c.fetchall()
        conn.close()
        
        if not feedback_data:
            print("No feedback found to learn from.")
            return {"status": "no_data", "message": "No feedback data found."}
            
        # 2. Load Current Config
        with open(CONFIG_PATH, "r") as f:
            config = json.load(f)
            
        concept_mapping = config.get("concept_mapping", {})
        original_count = len(concept_mapping)
        
        # 3. Update Mappings
        new_mappings_count = 0
        for text, label in feedback_data:
            # Simple logic: If user corrected it, map the exact phrase to the label
            # In a real system, we might want more complex logic or thresholding
            clean_text = text.lower().strip()
            
            if clean_text not in concept_mapping or concept_mapping[clean_text] != label:
                concept_mapping[clean_text] = label
                new_mappings_count += 1
                
        # 4. Save Config
        if new_mappings_count > 0:
            config["concept_mapping"] = concept_mapping
            with open(CONFIG_PATH, "w") as f:
                json.dump(config, f, indent=4)
                
            # 5. Reload Classifier
            reload_config()
            print(f"Retraining complete. Added {new_mappings_count} new mappings.")
            return {"status": "success", "message": f"Learned {new_mappings_count} new patterns."}
        else:
            print("No new patterns to learn.")
            return {"status": "success", "message": "No new patterns to learn."}
            
    except Exception as e:
        print(f"Retraining failed: {e}")
        return {"status": "error", "message": str(e)}
