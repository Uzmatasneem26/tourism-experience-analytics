# 🧭 Wanderlytics: Tourism Experience Analytics

Predict attraction ratings and visit modes, segment travellers and recommend attractions, all in one Streamlit app.

**🚀 Live app:** https://tourism-experience-analytics-5jkcfg6wxr64rmaqekdbas.streamlit.app/

`Python` · `scikit-learn` · `LightGBM` · `SQLite` · `Plotly` · `Streamlit`

---

## Contents

- [Problem statement](#-problem-statement)
- [Business objectives](#-business-objectives)
- [Business use cases](#-business-use-cases)
- [App features](#-app-features)
- [Quick start](#-quick-start)
- [Project structure](#-project-structure)
- [Data](#-data)
- [Methodology](#-methodology)
- [Results](#-results)
- [Key insights](#-key-insights)
- [Recommendations](#-recommendations)
- [Limitations](#-limitations)

---

## 📌 Problem Statement

Tourism agencies and travel platforms hold large amounts of data on who travels, where they go and how they rate their experiences, but much of it goes unused. As a result, they struggle to:

- predict whether a traveller will be satisfied with an attraction
- tell what kind of trip a user is planning (business, couples, family, friends or solo)
- show each traveller the attractions that suit them

This leads to generic marketing, poor resource planning and weaker engagement and repeat business. This project combines user demographics, visit details and attraction features to address these gaps with machine learning.

---

## 🎯 Business Objectives

1. **Predict satisfaction:** estimate the rating a user is likely to give an attraction.
2. **Understand visitor intent:** predict the visit mode so offers can be tailored to it.
3. **Personalise discovery:** recommend attractions from past visits and similar users.
4. **Segment travellers:** group users by travel behaviour for targeted promotions.
5. **Surface insights:** identify popular attractions, seasonal trends and highly rated hidden gems.
6. **Make it usable:** give non-technical stakeholders a simple dashboard.

---

## 💼 Business Use Cases

| Use case | How the project supports it | Who benefits |
|----------|-----------------------------|--------------|
| Personalised recommendations | Suggests attractions from visit history and similar users | Travel platforms, travellers |
| Tourism analytics | Shows popular attractions, destinations, seasonality and ratings | Tourism boards, attraction operators |
| Customer segmentation | Groups users into personas by behaviour | Marketing teams |
| Customer retention | Uses relevant suggestions to encourage repeat bookings | Travel platforms |
| Quality improvement | Highlights low-rated attractions for review | Attraction managers |
| Targeted marketing | Matches packages to the predicted visit mode | Marketing and sales |
| Resource planning | Uses season and visitor type to plan staffing and amenities | Hotels, event organisers |
| Destination management | Finds highly rated places that could be promoted | Destination organisations |

---

## 🖥️ App Features

| Page | What you can do |
|------|-----------------|
| 🏠 **Overview** | View headline KPIs, a world map of visits by destination country, a continent → visit mode → attraction type sunburst, a seasonality heatmap, top-rated attractions and visit-mode trends |
| 🎯 **Trip Planner** | Enter your origin, destination, travel date and preferences to get a predicted visit mode with probabilities, plus up to 10 recommended attractions with predicted ratings |
| 🔎 **Explorer** | Filter attractions by type and city, spot hidden gems (high rating, few visits) and find similar attractions, balancing visitor behaviour against type and city similarity |
| 👥 **Segments** | Choose 2 to 8 traveller segments, view them in a 2-D PCA projection, compare visit-mode mixes and get a marketing suggestion per persona |
| 🧪 **Model Lab** | Compare model metrics, feature importance, actual vs predicted ratings, the confusion matrix and recommender ranking quality |

**Good to know**

- The sidebar year filter applies to the Overview page and the Explorer's Browse tab.
- In the Trip Planner, pick at least one attraction you enjoyed to use the Hybrid, Collaborative or Content-based engine. With none selected, you get popular attractions in the destination city.

---

## ⚡ Quick Start

### 1. Install

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Build the data and models

The raw Excel files go in `data/raw/`. Run these from the project root:

```bash
python src/prepare_data.py     # clean, merge and load into SQLite
python src/eda.py              # charts and statistical tests
python src/train_models.py     # train, compare and save models
```

`src/make_sample_data.py` can generate synthetic data with the same schema if the real files are not available.

### 3. Run the app

```bash
streamlit run app.py
```

---

## 🗂️ Project Structure

```text
.
├── app.py                      # Streamlit app (5 pages)
├── requirements.txt
├── .streamlit/config.toml      # Dark theme colours
├── data/
│   ├── raw/                    # Source Excel files
│   └── processed/              # master.csv, tourism.db
├── models/                     # regressor, classifier, recommender, lookups (.joblib)
├── reports/                    # Model comparison, importances, predictions, EDA output
└── src/
    ├── prepare_data.py         # Cleaning, joins, feature engineering, SQLite load
    ├── eda.py                  # Visualisations, chi-square and ANOVA tests
    ├── train_models.py         # Model training and evaluation
    ├── recommender.py          # Item-based CF, content-based, hybrid, popularity
    └── make_sample_data.py     # Synthetic data generator
```

---

## 📊 Data

| Table | Rows | Notes |
|-------|------|-------|
| Transaction | 52,930 | 49,208 visits after removing 3,722 repeat records (2013–2022) |
| User | 33,530 | Continent, region, country, city |
| Item | 30 | Attractions in Bali, Yogyakarta and Malang (Indonesia) |
| Lookups | | City, country, region, continent, attraction type, visit mode |

**Cleaning steps**

- Removed 3,722 repeat records (identical apart from `TransactionId`), and checked ratings, text and dates.
- Treated `-` placeholder rows (ID 0) as missing, and labelled missing user geography (23 users) `Unknown`.
- Remapped `AttractionCityId` values 1, 2 and 3 in `Item.xlsx`, which pointed to unrelated cities, to Bali (3013), Malang (3156) and Yogyakarta (3296).
- Left `UserCity` (about 5,500 mostly rare values) out of the model features to reduce noise.

**SQL access:** `data/processed/tourism.db` has the tables `transactions`, `users`, `attractions` and `master`.

```sql
SELECT AttractionCity, COUNT(*) AS visits, AVG(Rating) AS avg_rating
FROM master
GROUP BY AttractionCity
ORDER BY visits DESC;
```

---

## 🧠 Methodology

- **Regression and classification:** Linear, Random Forest and LightGBM models are trained and compared (Logistic Regression is the linear classifier).
- **Recommendation:** item-based collaborative filtering, content-based similarity and a hybrid of the two, with popularity as the cold-start fallback.
- **Segmentation:** K-Means on each user's visit-mode shares, attraction-type shares, average rating, visit count and domestic travel share.
- **Leakage control:** average ratings and visit-mode shares come from the training split only, using leave-one-out for training rows.
- **Metrics:**
  - Regression: R², MSE, RMSE, MAE
  - Classification: accuracy, precision, recall, F1
  - Recommendation: RMSE, Precision@10, Recall@10, MAP@10 (relevant means a held-out rating of 4 or higher)

---

## 🏆 Results

Evaluated on a 20% hold-out test set.

| Task | Best model | Key metrics | Context |
|------|------------|-------------|---------|
| Rating regression | LightGBM | R² 0.137, RMSE 0.90, MAE 0.70 | 79% of ratings are 4 or 5 |
| Visit-mode classification | Logistic Regression | Accuracy 0.58, weighted F1 0.56 | Always guessing "Couples" gives 0.41 accuracy |
| Recommendation | Content-based / Hybrid | Recall@10 0.71, MAP@10 0.26 | Only 30 items, and most users have one visit |

The full comparison is in `reports/model_comparison.csv` and on the **Model Lab** page.

---

## 💡 Key Insights

- **Bali dominates** with 87.5% of visits (Yogyakarta 10.8%, Malang 1.7%). Sacred Monkey Forest Sanctuary alone has 12,369.
- **Top source market** is Australia (25.8% of visits), followed by the UK (12.8%), USA (11.6%), Indonesia (9.0%), Singapore and India.
- **Visit modes:** Couples 41%, Family 29%, Friends 21%, Solo 8%, Business 1%.
- **Best rated:** Mount Semeru Volcano (4.70, 83 visits), Waterbom Bali (4.65) and Bromo Tengger Semeru National Park (4.61).
- **Needs attention:** Kuta Beach (3.41), Yogyakarta Palace (3.50) and Seminyak Beach (3.81) sit well below the 4.16 average.
- **Visit mode by attraction type:** couples make up 45–48% of beach and nature visits. Spas draw the most solo travellers (43%), but from only 28 visits.
- **Seasonality:** July to October is the peak and February is the low.

---

## ✅ Recommendations

These are suggested actions based on the insights above. They have not been tested, so trial them and measure the effect.

| Priority | Recommendation | Based on | How to measure |
|----------|----------------|----------|----------------|
| High | Review visitor feedback and site conditions at Kuta Beach, Yogyakarta Palace and Seminyak Beach to find the causes of low ratings | Ratings below the 4.16 average | Average rating per attraction |
| High | Build couples and family packages first | Together they make up 70% of visits | Package bookings |
| High | Plan staffing and capacity for July to October, and run offers around February | Peak and low seasons | Monthly visits |
| Medium | Promote Yogyakarta and Malang alongside Bali, for example with multi-city itineraries | Bali holds 87.5% of visits | Share of visits outside Bali |
| Medium | Feature highly rated places such as Mount Semeru, Bromo Tengger Semeru and Jomblang Cave | Ratings of 4.50 and above | Visits to featured places |
| Medium | Target campaigns at Australia first, then the UK and USA | Largest source markets | Visits by user country |
| Low | Test solo-friendly spa packages | 43% of spa visits are solo (only 28 visits) | Solo spa bookings |
| Low | Collect more data, such as review text, price, trip length and more attractions | Modest model accuracy, only 30 attractions | R², F1 and MAP@10 |

---

## ⚠️ Limitations

- Rating prediction is modest (R² about 0.14), so treat predicted ratings as a ranking signal rather than an exact score.
- With only 30 attractions and a median of one visit per user, collaborative filtering has little to learn from.
- Business trips are only 1% of visits and are rarely predicted correctly.
