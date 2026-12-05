# Beyond Star Ratings: Data Warehousing and Semantic Mining of Restaurant Reviews in Atlanta

## Project Overview

This project was developed for CS7050: Data Warehousing and Data Mining.

It analyzes Google Local restaurant reviews from the Atlanta metropolitan area using a combination of data warehousing, SQL analytics, natural language processing, and machine learning.

### Research Question

Can semantic text analysis identify meaningful patterns in restaurant reviews, and how are those patterns associated with customer satisfaction ratings compared with a traditional TF-IDF clustering approach?

### Technologies

- Python
- PostgreSQL
- SQL
- pandas and NumPy
- scikit-learn
- SentenceTransformers
- Qwen2.5-0.5B through Ollama
- PyTorch and CUDA
- Jupyter Notebook

## Project Components

1. Data preparation and ETL.
2. PostgreSQL dimensional data warehouse.
3. SQL-based analytical queries.
4. Rule-based restaurant review aspect detection.
5. Exploratory LLM-based aspect sentiment classification.
6. Semantic review clustering using MiniLM embeddings.
7. TF-IDF clustering baseline.
8. Statistical comparison of clustering results.

## Dataset

The project uses the Google Local Reviews dataset distributed by the UCSD McAuley Lab.

The prepared Atlanta-area dataset contains:

- 2,273,004 valid reviews.
- 9,094 restaurants.
- Review dates from March 30, 2005 to September 5, 2021.

A reproducible sample of 50,000 reviews was used for the machine-learning experiments.

Large source datasets and review-level files are excluded from this repository.


## Data Warehouse Architecture

The project uses a PostgreSQL dimensional warehouse with five dimension tables and two fact tables.

### Dimension Tables

| Table | Description |
|---|---|
| dim_business | Restaurant names, locations, and categories |
| dim_date | Calendar dates and date attributes |
| dim_rating | One- through five-star ratings |
| dim_aspect | Food, service, price/value, atmosphere, and wait time |
| dim_method | Metadata about analytical methods and models |

### Fact Tables

| Table | Description |
|---|---|
| fact_reviews | One record per unique restaurant review |
| fact_review_aspects | Designed to store aspect-level sentiment predictions |

### ETL Process

The Python warehouse loader:

1. Reads cleaned restaurant information from CSV.
2. Loads restaurant records into the business dimension.
3. Reads compressed review JSONL data.
4. Converts Unix millisecond timestamps into UTC dates.
5. Generates deterministic SHA-256 review identifiers.
6. Removes null characters from review text.
7. Validates review ratings and required fields.
8. Loads reviews in batches of 5,000 records.
9. Uses PostgreSQL conflict handling to prevent duplicate records.

### Warehouse Results

| Table | Row Count |
|---|---:|
| dim_business | 9,094 |
| dim_date | 4,273 |
| dim_rating | 5 |
| dim_aspect | 5 |
| dim_method | 3 |
| fact_reviews | 2,273,004 |
| fact_review_aspects | 0 |

**Implementation note:** The aspect-level fact table was designed in the schema but was not populated. The keyword and LLM aspect experiments were performed separately from the warehouse loading process.


## Machine-Learning Methodology

Two clustering approaches were evaluated using the same reproducible sample of 50,000 restaurant reviews.

### Semantic Clustering

The semantic approach used the SentenceTransformers model:

`all-MiniLM-L6-v2`

Configuration:

- Embedding size: 384 dimensions.
- Maximum sequence length: 256 tokens.
- Embeddings normalized before clustering.
- Batch size: 64 for embedding generation.
- GPU acceleration using PyTorch and CUDA.

### TF-IDF Baseline

The traditional text representation used `TfidfVectorizer` with:

- Maximum features: 15,000.
- English stop-word removal.
- Unigrams and bigrams.
- Minimum document frequency: 5.
- Maximum document frequency: 0.95.

### Clustering Configuration

Both approaches used MiniBatch K-Means with:

- Number of clusters: 8.
- Random state: 42.
- Batch size: 2,048.
- Number of initializations: 10.

### Evaluation

The comparison included:

- Cluster sizes and average star ratings.
- Percentage of one- and two-star reviews.
- Silhouette score using a 5,000-review sample.
- Adjusted Rand Index (ARI).
- Normalized Mutual Information (NMI).
- Kruskal-Wallis statistical testing.
- Chi-square testing.
- Epsilon-squared and Cramér's V effect sizes.

### Machine-Learning Results

| Metric | Semantic MiniLM | TF-IDF |
|---|---:|---:|
| Silhouette score | 0.0203 | 0.0171 |
| Kruskal-Wallis H | 14,753.1339 | 4,450.8007 |
| Epsilon-squared | 0.2950 | 0.0889 |
| Chi-square | 20,151.7839 | 6,055.2917 |
| Cramér's V | 0.3174 | 0.1740 |

Both approaches showed statistically significant associations between cluster membership and star ratings (p < 0.001).

The semantic approach had larger rating-association effect sizes and a slightly higher silhouette score in this experiment. However, both silhouette scores were low, indicating weak cluster separation.

The two approaches also showed limited agreement:

- Adjusted Rand Index: 0.0437.
- Normalized Mutual Information: 0.1111.

These findings suggest that semantic and TF-IDF representations organize reviews differently. They do not establish that semantic clustering is universally superior or that cluster membership causes customer satisfaction.


## Aspect-Based Review Analysis

Two exploratory approaches were used to examine five restaurant-review aspects:

- Food
- Service
- Price/value
- Atmosphere
- Wait time

### Rule-Based Keyword Detection

The script `data/analyze_aspects.py` uses regular expressions and predefined keyword dictionaries to identify reviews mentioning each aspect.

It counts aspect mentions and summarizes the star-rating distributions of reviews containing those mentions.

This approach detects whether an aspect is mentioned. It does not determine whether the sentiment toward that aspect is positive or negative.

### LLM-Based Aspect Classification

The script `data/analyze_with_llm.py` uses the open-source Qwen2.5-0.5B model through a locally running Ollama service.

Each review is classified using four labels:

| Label | Meaning |
|---:|---|
| -1 | Negative sentiment |
| 0 | Aspect not mentioned |
| 1 | Positive sentiment |
| 2 | Neutral or unclear sentiment |

The model was tested on 50 manually labeled reviews. All 50 predictions completed successfully.

### Exploratory Evaluation

The model's predictions were compared with the manually assigned reference labels.

| Aspect | Exact Agreement |
|---|---:|
| Food | 50% |
| Service | 30% |
| Price/value | 80% |
| Atmosphere | 70% |
| Wait time | 40% |
| **Overall** | **54%** |

Overall, the model matched 27 of the 50 manually assigned aspect labels.

This small experiment provides an initial assessment of LLM-based aspect classification. It is not a generalizable accuracy benchmark because the evaluation used only 10 reference labels per aspect, and the manual labels were not independently validated.

## Repository Artifacts

The repository contains the source code, SQL schema, original machine-learning notebook, and aggregate experiment visualizations.

The four machine-learning charts are:

- `ml/semantic_average_ratings.png`
- `ml/semantic_low_rating_share.png`
- `ml/tfidf_average_ratings.png`
- `ml/tfidf_low_rating_share.png`

Large source datasets, review-level experiment outputs, and embedding arrays are excluded because of their size and because they contain individual review data.
