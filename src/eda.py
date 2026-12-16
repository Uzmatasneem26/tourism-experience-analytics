"""Step 2 - EDA. Saves PNG charts + a text summary to reports/.   Run: python src/eda.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "eda"; OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(ROOT / "data" / "processed" / "master.csv")
sns.set_theme(style="whitegrid")


def save(name):
    plt.tight_layout(); plt.savefig(OUT / f"{name}.png", dpi=130); plt.close()


df.drop_duplicates("UserId").UserContinent.value_counts().plot.bar(title="Users by continent"); save("users_by_continent")
df.drop_duplicates("UserId").UserCountry.value_counts().head(10).plot.barh(title="Top 10 user countries").invert_yaxis(); save("users_by_country")
sns.countplot(data=df, x="Rating", color="steelblue").set_title("Rating distribution"); save("rating_dist")
df.groupby("AttractionType").Rating.agg(["mean", "count"]).sort_values("count").plot.barh(
    y="count", title="Visits per attraction type", legend=False); save("type_popularity")
df.groupby("AttractionType").Rating.mean().sort_values().plot.barh(title="Avg rating by attraction type"); save("type_rating")
df.groupby("Attraction").agg(n=("Rating", "size"), avg=("Rating", "mean")).query("n>=20").nlargest(10, "avg").avg.sort_values().plot.barh(
    title="Top 10 attractions by avg rating (>=20 visits)"); save("top_attractions")
df.groupby("AttractionCity").size().sort_values().plot.barh(title="Visits by attraction city (hotspots)"); save("city_hotspots")
pd.crosstab(df.UserContinent, df.VisitMode, normalize="index").plot.bar(stacked=True, title="Visit mode share by user continent"); save("mode_by_continent")
plt.figure(figsize=(8, 5)); sns.heatmap(pd.crosstab(df.AttractionType, df.VisitMode, normalize="index"), annot=True, fmt=".2f", cmap="YlGnBu")
plt.title("Visit mode share by attraction type"); save("mode_by_type")
df.groupby("VisitMonth").size().plot(marker="o", title="Visits per month (seasonality)"); save("monthly_trend")
sns.boxplot(data=df, x="VisitMode", y="Rating").set_title("Rating by visit mode"); save("rating_by_mode")

from scipy.stats import chi2_contingency, f_oneway
chi = chi2_contingency(pd.crosstab(df.UserContinent, df.VisitMode))
anova = f_oneway(*[g.Rating.values for _, g in df.groupby("AttractionType")])
summary = f"""Rows: {len(df)}  Users: {df.UserId.nunique()}  Attractions: {df.AttractionId.nunique()}
Mean rating: {df.Rating.mean():.2f}
Chi-square (UserContinent vs VisitMode): chi2={chi[0]:.1f}, p={chi[1]:.4f}
ANOVA (Rating across AttractionType): F={anova.statistic:.1f}, p={anova.pvalue:.4f}
Most visited city: {df.AttractionCity.value_counts().idxmax()}
Most common visit mode: {df.VisitMode.value_counts().idxmax()}
Best rated type: {df.groupby('AttractionType').Rating.mean().idxmax()}
"""
(ROOT / "reports" / "eda_summary.txt").write_text(summary); print(summary)
