-- ============================================================
-- CS7050: RESTAURANT REVIEW DATA WAREHOUSE ANALYSIS
-- Database: restaurant_reviews
-- Purpose: Reproducible analytical queries for the project
-- ============================================================


-- 1. OVERALL STAR RATING DISTRIBUTION

SELECT
    r.rating_key AS star_rating,
    COUNT(*) AS review_count,
    ROUND(
        100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
        2
    ) AS percentage
FROM fact_reviews f
JOIN dim_rating r
    ON f.rating_key = r.rating_key
GROUP BY r.rating_key
ORDER BY r.rating_key;


-- 2. REVIEW VOLUME AND AVERAGE RATING BY CITY

SELECT
    b.city,
    COUNT(*) AS review_count,
    ROUND(AVG(r.rating_key), 2) AS average_rating
FROM fact_reviews f
JOIN dim_business b
    ON f.business_key = b.business_key
JOIN dim_rating r
    ON f.rating_key = r.rating_key
WHERE b.city IS NOT NULL
GROUP BY b.city
ORDER BY review_count DESC
LIMIT 20;


-- 3. YEARLY REVIEW TRENDS

SELECT
    d.year_number,
    COUNT(*) AS review_count,
    ROUND(AVG(r.rating_key), 2) AS average_rating
FROM fact_reviews f
JOIN dim_date d
    ON f.date_key = d.date_key
JOIN dim_rating r
    ON f.rating_key = r.rating_key
GROUP BY d.year_number
ORDER BY d.year_number;


-- 4. MONTHLY REVIEW TRENDS

SELECT
    d.month_number,
    d.month_name,
    COUNT(*) AS review_count,
    ROUND(AVG(r.rating_key), 2) AS average_rating
FROM fact_reviews f
JOIN dim_date d
    ON f.date_key = d.date_key
JOIN dim_rating r
    ON f.rating_key = r.rating_key
GROUP BY d.month_number, d.month_name
ORDER BY d.month_number;


-- 5. REVIEW PATTERNS BY DAY OF WEEK
-- ISO weekday: Monday = 1, Sunday = 7

SELECT
    d.day_of_week,
    CASE d.day_of_week
        WHEN 1 THEN 'Monday'
        WHEN 2 THEN 'Tuesday'
        WHEN 3 THEN 'Wednesday'
        WHEN 4 THEN 'Thursday'
        WHEN 5 THEN 'Friday'
        WHEN 6 THEN 'Saturday'
        WHEN 7 THEN 'Sunday'
    END AS weekday_name,
    COUNT(*) AS review_count,
    ROUND(AVG(r.rating_key), 2) AS average_rating
FROM fact_reviews f
JOIN dim_date d
    ON f.date_key = d.date_key
JOIN dim_rating r
    ON f.rating_key = r.rating_key
GROUP BY d.day_of_week
ORDER BY d.day_of_week;


-- 6. MOST-REVIEWED RESTAURANTS

SELECT
    b.business_name,
    b.city,
    COUNT(*) AS review_count,
    ROUND(AVG(r.rating_key), 2) AS average_rating
FROM fact_reviews f
JOIN dim_business b
    ON f.business_key = b.business_key
JOIN dim_rating r
    ON f.rating_key = r.rating_key
GROUP BY b.business_key, b.business_name, b.city
ORDER BY review_count DESC
LIMIT 20;


-- 7. LOW- AND HIGH-RATING SHARES BY CITY
-- Low ratings: 1-2 stars
-- High ratings: 4-5 stars
-- Three-star reviews are excluded from both percentages.

SELECT
    b.city,
    COUNT(*) AS total_reviews,
    COUNT(*) FILTER (
        WHERE r.rating_key IN (1, 2)
    ) AS low_rating_reviews,
    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE r.rating_key IN (1, 2)
        ) / COUNT(*),
        2
    ) AS low_rating_percentage,
    COUNT(*) FILTER (
        WHERE r.rating_key IN (4, 5)
    ) AS high_rating_reviews,
    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE r.rating_key IN (4, 5)
        ) / COUNT(*),
        2
    ) AS high_rating_percentage
FROM fact_reviews f
JOIN dim_business b
    ON f.business_key = b.business_key
JOIN dim_rating r
    ON f.rating_key = r.rating_key
WHERE b.city IS NOT NULL
GROUP BY b.city
HAVING COUNT(*) >= 10000
ORDER BY total_reviews DESC;


-- 8. REVIEW COUNTS AND AVERAGE RATINGS BY RESTAURANT CATEGORY
-- Category values are the original source strings and may contain
-- multiple categories separated by semicolons.

SELECT
    b.category,
    COUNT(DISTINCT b.business_key) AS restaurant_count,
    COUNT(*) AS review_count,
    ROUND(AVG(r.rating_key), 2) AS average_rating
FROM fact_reviews f
JOIN dim_business b
    ON f.business_key = b.business_key
JOIN dim_rating r
    ON f.rating_key = r.rating_key
WHERE b.category IS NOT NULL
GROUP BY b.category
ORDER BY review_count DESC
LIMIT 20;
