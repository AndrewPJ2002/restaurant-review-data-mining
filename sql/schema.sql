BEGIN;

-- =========================================================
-- 1. DIMENSION TABLES
-- =========================================================

-- Restaurant information
CREATE TABLE IF NOT EXISTS dim_business (
    business_key BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    gmap_id TEXT NOT NULL UNIQUE,
    business_name TEXT NOT NULL,
    address TEXT,
    city TEXT,
    state TEXT,
    category TEXT,
    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION
);

-- Calendar information
CREATE TABLE IF NOT EXISTS dim_date (
    date_key INTEGER PRIMARY KEY,
    full_date DATE NOT NULL UNIQUE,
    day_of_month SMALLINT NOT NULL,
    month_number SMALLINT NOT NULL,
    month_name TEXT NOT NULL,
    quarter_number SMALLINT NOT NULL,
    year_number SMALLINT NOT NULL,
    day_of_week SMALLINT NOT NULL
);

-- Star rating information
CREATE TABLE IF NOT EXISTS dim_rating (
    rating_key SMALLINT PRIMARY KEY,
    rating_label TEXT NOT NULL
);

-- Restaurant review aspects
CREATE TABLE IF NOT EXISTS dim_aspect (
    aspect_key SMALLINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    aspect_name TEXT NOT NULL UNIQUE,
    aspect_description TEXT
);

-- Extraction method and model information
CREATE TABLE IF NOT EXISTS dim_method (
    method_key SMALLINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    method_code TEXT NOT NULL UNIQUE,
    method_name TEXT NOT NULL,
    model_name TEXT,
    model_version TEXT,
    hardware_type TEXT,
    prompt_version TEXT
);


-- =========================================================
-- 2. FACT TABLE: RESTAURANT REVIEWS
-- Grain: One row per unique source review
-- =========================================================

CREATE TABLE IF NOT EXISTS fact_reviews (
    review_key BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    -- Stable ID generated during data preparation
    source_review_id TEXT NOT NULL UNIQUE,

    business_key BIGINT NOT NULL
        REFERENCES dim_business(business_key),

    date_key INTEGER
        REFERENCES dim_date(date_key),

    rating_key SMALLINT NOT NULL
        REFERENCES dim_rating(rating_key),

    review_text TEXT NOT NULL,
    review_time_epoch BIGINT,

    source_dataset TEXT DEFAULT 'Google Local Reviews',
    loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);


-- =========================================================
-- 3. FACT TABLE: ASPECT-LEVEL SENTIMENT
-- Grain: One review + one aspect + one extraction method
-- =========================================================

CREATE TABLE IF NOT EXISTS fact_review_aspects (
    aspect_fact_key BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    review_key BIGINT NOT NULL
        REFERENCES fact_reviews(review_key),

    aspect_key SMALLINT NOT NULL
        REFERENCES dim_aspect(aspect_key),

    method_key SMALLINT NOT NULL
        REFERENCES dim_method(method_key),

    -- Label definitions:
    -- -1 = Negative
    --  0 = Aspect not mentioned
    --  1 = Positive
    --  2 = Neutral or unclear

    sentiment_label SMALLINT NOT NULL
        CHECK (sentiment_label IN (-1, 0, 1, 2)),

    is_mentioned BOOLEAN GENERATED ALWAYS AS
        (sentiment_label <> 0) STORED,

    confidence NUMERIC(5,4)
        CHECK (confidence IS NULL OR confidence BETWEEN 0 AND 1),

    extracted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    -- Prevent duplicate predictions for the same review,
    -- aspect, and extraction method.
    UNIQUE (review_key, aspect_key, method_key)
);


-- =========================================================
-- 4. INDEXES
-- =========================================================

CREATE INDEX IF NOT EXISTS idx_reviews_business
    ON fact_reviews(business_key);

CREATE INDEX IF NOT EXISTS idx_reviews_date
    ON fact_reviews(date_key);

CREATE INDEX IF NOT EXISTS idx_reviews_rating
    ON fact_reviews(rating_key);

CREATE INDEX IF NOT EXISTS idx_aspects_review
    ON fact_review_aspects(review_key);

CREATE INDEX IF NOT EXISTS idx_aspects_aspect
    ON fact_review_aspects(aspect_key);

CREATE INDEX IF NOT EXISTS idx_aspects_method
    ON fact_review_aspects(method_key);

CREATE INDEX IF NOT EXISTS idx_aspects_sentiment
    ON fact_review_aspects(sentiment_label);


-- =========================================================
-- 5. INITIAL DIMENSION DATA
-- =========================================================

INSERT INTO dim_rating (rating_key, rating_label)
VALUES
    (1, '1 Star'),
    (2, '2 Stars'),
    (3, '3 Stars'),
    (4, '4 Stars'),
    (5, '5 Stars')
ON CONFLICT (rating_key) DO NOTHING;


INSERT INTO dim_aspect (aspect_name, aspect_description)
VALUES
    ('food', 'Food quality, taste, freshness, and portions'),
    ('service', 'Staff behavior and customer service'),
    ('price_value', 'Pricing, affordability, and perceived value'),
    ('atmosphere', 'Restaurant environment, cleanliness, and ambiance'),
    ('wait_time', 'Waiting time and speed of service')
ON CONFLICT (aspect_name) DO NOTHING;


INSERT INTO dim_method
    (method_code, method_name, model_name, hardware_type)
VALUES
    (
        'CPU_KEYWORD',
        'Traditional CPU Keyword Baseline',
        NULL,
        'CPU'
    ),
    (
        'LOCAL_OLLAMA',
        'Local Open-Source LLM',
        'qwen2.5:0.5b',
        'CPU'
    ),
    (
        'GPU_PROMPTING',
        'GPU-Accelerated Open-Source LLM',
        NULL,
        'GPU'
    )
ON CONFLICT (method_code) DO NOTHING;


COMMIT;


-- =========================================================
-- 6. VERIFY THE WAREHOUSE STRUCTURE
-- =========================================================

SELECT
    table_name
FROM information_schema.tables
WHERE table_schema = 'public'
  AND table_type = 'BASE TABLE'
ORDER BY table_name;
