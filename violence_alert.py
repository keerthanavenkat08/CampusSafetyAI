import os
import json
from datetime import datetime


ALERT_FOLDER = "alerts"


def create_violence_alert(confidence):

    # Create alerts folder if it doesn't exist
    os.makedirs(ALERT_FOLDER, exist_ok=True)

    timestamp = datetime.now()

    alert_data = {
        "alert_type": "VIOLENCE DETECTED",
        "confidence": f"{confidence:.2f}%",
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S")
    }

    # Create unique alert filename
    filename = timestamp.strftime(
        "violence_alert_%Y%m%d_%H%M%S.json"
    )

    filepath = os.path.join(
        ALERT_FOLDER,
        filename
    )

    # Save alert
    with open(filepath, "w") as file:
        json.dump(
            alert_data,
            file,
            indent=4
        )

    print("\n🚨" * 10)
    print("🚨 VIOLENCE ALERT DETECTED! 🚨")
    print("Confidence:", f"{confidence:.2f}%")
    print("Alert saved:", filepath)
    print("🚨" * 10)


# Test
if __name__ == "__main__":
    create_violence_alert(87.23)
