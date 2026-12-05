import csv
import json
import urllib.request
import urllib.error
import time
import os

INPUT_FILE = "manual_labels_50.csv"
OUTPUT_FILE = "llm_predictions_50.csv"

MODEL = "qwen2.5:0.5b"
API_URL = "http://localhost:11434/api/generate"

ASPECTS = [
    "food",
    "service",
    "price_value",
    "atmosphere",
    "wait_time"
]

VALID_VALUES = {-1, 0, 1, 2}


def analyze_review(review_text):
    prompt = f"""
Analyze the restaurant review below.

Classify the sentiment for these five aspects:
- food
- service
- price_value
- atmosphere
- wait_time

Use these labels:
1 = positive sentiment
-1 = negative sentiment
2 = neutral or unclear sentiment
0 = aspect is not mentioned

Return ONLY a JSON object with exactly these five keys.

Example:
{{
  "food": 1,
  "service": -1,
  "price_value": 0,
  "atmosphere": 0,
  "wait_time": 0
}}

Review:
{review_text}
"""

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0
        }
    }

    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))

    prediction = json.loads(result["response"])

    if set(prediction.keys()) != set(ASPECTS):
        raise ValueError("Unexpected JSON keys")

    for aspect in ASPECTS:
        if prediction[aspect] not in VALID_VALUES:
            raise ValueError(f"Invalid label for {aspect}")

    return prediction


def save_results(results):
    fieldnames = [
        "review_id",
        "rating",
        "text"
    ] + ASPECTS + ["status", "error"]

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


with open(INPUT_FILE, newline="", encoding="utf-8-sig") as f:
    reviews = list(csv.DictReader(f))

results = []

print(f"Starting LLM analysis of {len(reviews)} reviews.")
print(f"Model: {MODEL}\n")

for index, review in enumerate(reviews, start=1):

    result_row = {
        "review_id": index,
        "rating": review["rating"],
        "text": review["text"],
        "status": "error",
        "error": ""
    }

    try:
        prediction = analyze_review(review["text"])

        result_row.update(prediction)
        result_row["status"] = "success"

        print(f"[{index}/{len(reviews)}] Completed")

    except Exception as e:
        result_row["error"] = str(e)
        print(f"[{index}/{len(reviews)}] Error: {e}")

    results.append(result_row)

    # Save progress after every review.
    save_results(results)

print("\nAnalysis finished.")
print(f"Results saved to {OUTPUT_FILE}")

successful = sum(r["status"] == "success" for r in results)
failed = len(results) - successful

print(f"Successful predictions: {successful}")
print(f"Failed predictions: {failed}")
