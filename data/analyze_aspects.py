import gzip
import json
import re
from collections import Counter

DATASET = "restaurant_reviews_for_analysis.jsonl.gz"

ASPECTS = {
    "food": [
        "food", "taste", "tasty", "delicious", "flavor", "flavour",
        "fresh", "bland", "salty", "overcooked", "undercooked",
        "menu", "dish", "meal", "portion", "cuisine"
    ],
    "service": [
        "service", "server", "waiter", "waitress", "staff",
        "employee", "manager", "friendly", "rude", "attentive",
        "unprofessional", "customer service"
    ],
    "price_value": [
        "price", "prices", "expensive", "cheap", "affordable",
        "overpriced", "value", "cost", "worth", "money",
        "bill", "portion size"
    ],
    "atmosphere": [
        "atmosphere", "ambience", "ambiance", "environment",
        "interior", "decor", "decoration", "cozy", "crowded",
        "noise", "noisy", "music", "seating", "cleanliness"
    ],
    "wait_time": [
        "wait", "waited", "waiting", "slow service", "long line",
        "long wait", "quick service", "promptly", "reservation",
        "takeout", "takeout time"
    ]
}

patterns = {
    aspect: re.compile(
        r"\b(?:" + "|".join(
            re.escape(word) for word in sorted(words, key=len, reverse=True)
        ) + r")\b",
        re.IGNORECASE
    )
    for aspect, words in ASPECTS.items()
}

review_counts = Counter()
rating_totals = {aspect: Counter() for aspect in ASPECTS}
total = 0

with gzip.open(DATASET, "rt", encoding="utf-8") as f:
    for line in f:
        review = json.loads(line)
        text = review["text"]
        rating = review["rating"]
        total += 1

        for aspect, pattern in patterns.items():
            if pattern.search(text):
                review_counts[aspect] += 1
                rating_totals[aspect][rating] += 1

        if total % 500000 == 0:
            print(f"Processed {total:,} reviews...", flush=True)

print("\n--- INITIAL ASPECT-MINING RESULTS ---")
print(f"Total reviews analyzed: {total:,}")

for aspect in ASPECTS:
    count = review_counts[aspect]
    print(f"\n{aspect.replace('_', ' ').title()}")
    print(f"  Reviews mentioning aspect: {count:,} ({count / total:.1%})")
    print("  Rating distribution:")

    for rating in range(1, 6):
        rating_count = rating_totals[aspect][rating]
        print(
            f"    {rating} stars: {rating_count:,} "
            f"({rating_count / count:.1%})"
            if count else f"    {rating} stars: 0"
        )

print("\nNote: Keyword matches are preliminary and may be imperfect.")
