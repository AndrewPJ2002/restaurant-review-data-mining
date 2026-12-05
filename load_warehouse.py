import csv
import gzip
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import psycopg2
from psycopg2.extras import execute_values

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

BUSINESS_FILE = DATA_DIR / "atlanta_restaurants_clean.csv"
REVIEW_FILE = DATA_DIR / "restaurant_reviews_for_analysis.jsonl.gz"

DB_CONFIG = {
    "dbname": "restaurant_reviews",
    "user": "postgres",
    "host": "/var/run/postgresql",
    "port": 5432,
}

BATCH_SIZE = 5000


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def generate_review_id(review):
    """
    Generate a deterministic ID from the review's business,
    rating, timestamp, and text.

    This allows the same source record to retain its ID
    when the loader is rerun.
    """
    raw = json.dumps(
        [
            review["gmap_id"],
            review["rating"],
            review["time"],
            review["text"],
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def parse_date(timestamp_ms):
    """Convert a millisecond Unix timestamp into a UTC date."""
    if timestamp_ms is None:
        return None

    return datetime.fromtimestamp(
        timestamp_ms / 1000,
        tz=timezone.utc
    ).date()


def make_date_key(date_value):
    """Convert YYYY-MM-DD into an integer YYYYMMDD."""
    return int(date_value.strftime("%Y%m%d"))


# ============================================================
# DATABASE CONNECTION
# ============================================================

def connect_database():
    connection = psycopg2.connect(**DB_CONFIG)
    connection.autocommit = False
    return connection


# ============================================================
# LOAD RESTAURANTS
# ============================================================

def load_businesses(cursor):
    print("\nLoading restaurant dimension...")

    rows = []

    with open(
        BUSINESS_FILE,
        newline="",
        encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            rows.append((
                row["gmap_id"],
                row["name"],
                row.get("address") or None,
                row.get("city_match") or None,
                "GA",
                row.get("categories") or None,
                float(row["latitude"]) if row.get("latitude") else None,
                float(row["longitude"]) if row.get("longitude") else None,
            ))

    execute_values(
        cursor,
        """
        INSERT INTO dim_business (
            gmap_id,
            business_name,
            address,
            city,
            state,
            category,
            latitude,
            longitude
        )
        VALUES %s
        ON CONFLICT (gmap_id) DO NOTHING
        """,
        rows,
        page_size=1000,
    )

    print(f"Restaurant records processed: {len(rows):,}")


# ============================================================
# LOAD DATE DIMENSION
# ============================================================

def load_date(cursor, date_value):
    date_key = make_date_key(date_value)

    cursor.execute(
        """
        INSERT INTO dim_date (
            date_key,
            full_date,
            day_of_month,
            month_number,
            month_name,
            quarter_number,
            year_number,
            day_of_week
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (date_key) DO NOTHING
        """,
        (
            date_key,
            date_value,
            date_value.day,
            date_value.month,
            date_value.strftime("%B"),
            (date_value.month - 1) // 3 + 1,
            date_value.year,
            date_value.isoweekday(),
        ),
    )

    return date_key


# ============================================================
# LOAD REVIEW FACT TABLE
# ============================================================

def load_reviews(cursor):
    print("\nLoading restaurant reviews...")
    print(f"Batch size: {BATCH_SIZE:,}")

    batch = []
    processed = 0
    skipped = 0

    with gzip.open(
        REVIEW_FILE,
        "rt",
        encoding="utf-8"
    ) as file:

        for line in file:
            review = json.loads(line)

            business_id = review.get("gmap_id")
            rating = review.get("rating")
            review_text = review.get("text")
            timestamp_ms = review.get("time")

            # PostgreSQL TEXT cannot contain null characters.
            review_text = review_text.replace("\x00", "")

            if not business_id or not review_text:
                skipped += 1
                continue

            if rating not in (1, 2, 3, 4, 5):
                skipped += 1
                continue

            cursor.execute(
                """
                SELECT business_key
                FROM dim_business
                WHERE gmap_id = %s
                """,
                (business_id,),
            )

            result = cursor.fetchone()

            if result is None:
                skipped += 1
                continue

            business_key = result[0]

            date_value = parse_date(timestamp_ms)

            if date_value:
                date_key = load_date(cursor, date_value)
            else:
                date_key = None

            review_id = generate_review_id(review)

            batch.append((
                review_id,
                business_key,
                date_key,
                rating,
                review_text,
                timestamp_ms,
            ))

            if len(batch) >= BATCH_SIZE:
                insert_review_batch(cursor, batch)
                processed += len(batch)
                batch.clear()

                print(
                    f"Processed {processed:,} reviews...",
                    flush=True
                )

    if batch:
        insert_review_batch(cursor, batch)
        processed += len(batch)

    print("\nReview loading finished.")
    print(f"Review records processed: {processed:,}")
    print(f"Records skipped: {skipped:,}")


def insert_review_batch(cursor, batch):
    execute_values(
        cursor,
        """
        INSERT INTO fact_reviews (
            source_review_id,
            business_key,
            date_key,
            rating_key,
            review_text,
            review_time_epoch
        )
        VALUES %s
        ON CONFLICT (source_review_id) DO NOTHING
        """,
        batch,
        page_size=1000,
    )


# ============================================================
# VERIFY LOADED DATA
# ============================================================

def verify_data(cursor):
    print("\n=== WAREHOUSE SUMMARY ===")

    for table in (
        "dim_business",
        "dim_date",
        "dim_rating",
        "dim_aspect",
        "dim_method",
        "fact_reviews",
        "fact_review_aspects",
    ):
        cursor.execute(f"SELECT COUNT(*) FROM {table}")
        count = cursor.fetchone()[0]

        print(f"{table}: {count:,}")


# ============================================================
# MAIN
# ============================================================

def main():
    if not BUSINESS_FILE.exists():
        raise FileNotFoundError(BUSINESS_FILE)

    if not REVIEW_FILE.exists():
        raise FileNotFoundError(REVIEW_FILE)

    connection = connect_database()
    cursor = connection.cursor()

    try:
        load_businesses(cursor)
        connection.commit()

        load_reviews(cursor)
        connection.commit()

        verify_data(cursor)
        connection.commit()

        print("\nWarehouse loading completed successfully!")

    except Exception:
        connection.rollback()
        print("\nAn error occurred. The current transaction was rolled back.")
        raise

    finally:
        cursor.close()
        connection.close()


if __name__ == "__main__":
    main()
