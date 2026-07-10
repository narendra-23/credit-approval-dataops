from __future__ import annotations

import json
from urllib.request import urlopen


def get_json(url: str) -> dict:
    with urlopen(url) as response:  # nosec B310 - local API call for assignment use
        return json.loads(response.read().decode("utf-8"))


if __name__ == "__main__":
    base_url = "http://127.0.0.1:8001"
    payload = get_json(f"{base_url}/application/details")
    details = payload.get("application_details", {})

    print("Retrieved API details:")
    print(f"1. App Name: {details.get('app_name')}")
    print(f"2. Latest Data Run ID: {details.get('latest_data_run_id')}")
    print(f"3. Latest ML Run ID: {details.get('latest_ml_run_id')}")
    print(f"4. Best Model: {details.get('best_model')}")
    print(f"5. Accuracy: {details.get('best_model_accuracy')}")
    print(f"6. F1 Score: {details.get('best_model_f1')}")
    print(f"7. API Docs: {base_url}{details.get('docs_url')}")
