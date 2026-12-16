"""Tourism Experience Analytics - Streamlit app.   Run: streamlit run app.py"""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # needed to unpickle Recommender

st.set_page_config(page_title="Wanderlytics", page_icon="🧭", layout="wide")

TEAL, VIOLET, AMBER, ROSE, SKY = "#2dd4bf", "#a78bfa", "#fbbf24", "#fb7185", "#38bdf8"
PALETTE = [TEAL, VIOLET, AMBER, ROSE, SKY, "#34d399", "#f97316", "#e879f9"]

st.markdown(f"""
<style>
.block-container {{padding-top: 1.4rem; max-width: 1300px;}}
.hero {{background: radial-gradient(1200px 300px at 10% -20%, rgba(45,212,191,.35), transparent),
        radial-gradient(900px 300px at 100% 0%, rgba(167,139,250,.35), transparent), #101a2e;
        border: 1px solid rgba(255,255,255,.08); border-radius: 20px; padding: 28px 34px; margin-bottom: 18px;}}
.hero h1 {{font-size: 2.3rem; margin: 0; background: linear-gradient(90deg,{TEAL},{VIOLET});
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;}}
.hero p {{margin: 6px 0 0; color: #a9b8d0; font-size: 1.02rem;}}
.kpi {{background: linear-gradient(160deg,#16213a,#101a2e); border: 1px solid rgba(255,255,255,.07);
      border-radius: 16px; padding: 16px 18px;}}
.kpi .l {{color:#8fa3c2; font-size:.78rem; letter-spacing:.08em; text-transform:uppercase;}}
.kpi .v {{font-size:1.9rem; font-weight:700; margin-top:2px;}}
.kpi .s {{color:#6f84a6; font-size:.8rem;}}
.pill {{display:inline-block; padding:3px 12px; border-radius:999px; font-size:.78rem; margin-right:6px;
       background:rgba(45,212,191,.14); color:{TEAL}; border:1px solid rgba(45,212,191,.35);}}
.card {{background:#101a2e; border:1px solid rgba(255,255,255,.07); border-radius:16px; padding:18px 20px; margin-bottom:12px;}}
.big {{font-size:2.4rem; font-weight:800; background: linear-gradient(90deg,{AMBER},{ROSE});
      -webkit-background-clip:text; -webkit-text-fill-color:transparent;}}
section[data-testid="stSidebar"] {{border-right: 1px solid rgba(255,255,255,.06);}}
h2, h3 {{letter-spacing: -.01em;}}
</style>""", unsafe_allow_html=True)


def style(fig, h=380):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=h, margin=dict(l=10, r=10, t=50, b=10), colorway=PALETTE,
                      font=dict(family="Inter, sans-serif"), title_font_size=16)
    return fig


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


# ----------------------------------------------------------------- loading
@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "data" / "processed" / "master.csv")


@st.cache_resource
def load_models():
    m = ROOT / "models"
    return (joblib.load(m / "regressor.joblib"), joblib.load(m / "classifier.joblib"),
            joblib.load(m / "recommender.joblib"), joblib.load(m / "lookups.joblib"))


@st.cache_data
def read_report(name):
    p = ROOT / "reports" / name
    return pd.read_csv(p, index_col=0) if name == "confusion_matrix.csv" else pd.read_csv(p)


@st.cache_data
def user_profiles(_df):
    d = _df
    g = d.groupby("UserId")
    prof = pd.DataFrame({"Visits": g.size(), "AvgRating": g.Rating.mean(), "Domestic": g.IsDomestic.mean(),
                         "Country": g.UserCountry.first(), "Continent": g.UserContinent.first()})
    prof = prof.join(pd.crosstab(d.UserId, d.VisitMode, normalize="index").add_prefix("mode_"))
    prof = prof.join(pd.crosstab(d.UserId, d.AttractionType, normalize="index").add_prefix("type_"))
    return prof


if not (ROOT / "models" / "classifier.joblib").exists():
    st.error("Models not found. Run `python src/prepare_data.py` then `python src/train_models.py` first.")
    st.stop()

df = load_data()
reg, clf, rec, lk = load_models()


def build_row(country, city, a, year, month, hist):
    ref = df[df.UserCountry == country].iloc[0]
    season = ("Winter" if month in (12, 1, 2) else "Spring" if month in (3, 4, 5)
              else "Summer" if month in (6, 7, 8) else "Autumn")
    row = {"UserContinent": ref.UserContinent, "UserRegion": ref.UserRegion, "UserCountry": country, "UserCity": city,
           "AttractionType": a.AttractionType, "AttractionCity": a.AttractionCity,
           "AttractionCountry": a.AttractionCountry, "Season": season, "VisitYear": year, "VisitMonth": month,
           "IsDomestic": int(country == a.AttractionCountry),
           "AttrAvgRating": lk["attr_avg"].get(a.AttractionId, lk["global_mean"]),
           "AttrPopularity": lk["attr_pop"].get(a.AttractionId, 0), "UserAvgRating": lk["global_mean"]}
    row.update(hist)
    return pd.DataFrame([row])


def encode(b, X):
    X = X.copy()
    X[b["cat"]] = b["encoder"].transform(X[b["cat"]].astype(str))
    return X[b["features"]]


# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🧭 Wanderlytics")
    st.caption("Tourism experience analytics")
    page = st.radio("Navigate", ["🏠 Overview", "🎯 Trip Planner", "🔎 Explorer", "👥 Segments", "🧪 Model Lab"],
                    label_visibility="collapsed")
    st.divider()
    yr = st.slider("Filter years", int(df.VisitYear.min()), int(df.VisitYear.max()),
                   (int(df.VisitYear.min()), int(df.VisitYear.max())))
    fdf = df[df.VisitYear.between(*yr)]
    st.caption(f"{len(fdf):,} visits in range")

st.markdown("""<div class="hero"><h1>Wanderlytics</h1>
<p>Predict ratings and visit modes, segment travellers and recommend attractions - powered by ML.</p></div>""",
            unsafe_allow_html=True)

# ================================================================ OVERVIEW
if page == "🏠 Overview":
    c = st.columns(5)
    kpi(c[0], "Visits", f"{len(fdf):,}", "transactions")
    kpi(c[1], "Travellers", f"{fdf.UserId.nunique():,}", "unique users")
    kpi(c[2], "Attractions", fdf.AttractionId.nunique(), f"{fdf.AttractionCity.nunique()} cities")
    kpi(c[3], "Avg rating", f"{fdf.Rating.mean():.2f}", "out of 5")
    kpi(c[4], "Top mode", fdf.VisitMode.value_counts().idxmax(),
        f"{fdf.VisitMode.value_counts(normalize=True).max():.0%} of visits")
    st.write("")

    cnt = fdf.groupby("UserCountry").agg(Visits=("Rating", "size"), AvgRating=("Rating", "mean")).reset_index()
    fig = px.choropleth(cnt, locations="UserCountry", locationmode="country names", color="Visits",
                        hover_data={"AvgRating": ":.2f"}, color_continuous_scale="Tealgrn",
                        title="Where travellers come from (visits by home country)")
    fig.update_geos(bgcolor="rgba(0,0,0,0)", showframe=False, showcountries=True, countrycolor="#24324d",
                    landcolor="#131c2e", projection_type="natural earth")
    st.plotly_chart(style(fig, 460), width="stretch")

    a, b = st.columns(2)
    sb = fdf.groupby(["UserContinent", "VisitMode", "AttractionType"]).size().reset_index(name="n")
    a.plotly_chart(style(px.sunburst(sb, path=["UserContinent", "VisitMode", "AttractionType"], values="n",
                                     title="Continent → visit mode → attraction type",
                                     color_discrete_sequence=PALETTE), 440), width="stretch")
    hm = pd.crosstab(fdf.AttractionType, fdf.VisitMonth)
    b.plotly_chart(style(px.imshow(hm, aspect="auto", color_continuous_scale="Viridis",
                                   labels=dict(x="Month", y="", color="Visits"),
                                   title="Seasonality by attraction type"), 440), width="stretch")
    a, b = st.columns(2)
    top = (fdf.groupby(["Attraction", "AttractionCity"]).Rating.agg(["mean", "count"]).query("count>=15")
              .nlargest(10, "mean").reset_index())
    a.plotly_chart(style(px.bar(top.sort_values("mean"), x="mean", y="Attraction", color="AttractionCity",
                                orientation="h", title="Top-rated attractions (≥15 visits)",
                                labels={"mean": "Avg rating"}, range_x=[1, 5]), 400), width="stretch")
    mm = fdf.groupby(["VisitYear", "VisitMode"]).size().reset_index(name="Visits")
    b.plotly_chart(style(px.area(mm, x="VisitYear", y="Visits", color="VisitMode",
                                 title="Visit-mode trend over time"), 400), width="stretch")

# ================================================================ TRIP PLANNER
elif page == "🎯 Trip Planner":
    st.subheader("Plan a trip")
    # Outside the form so the city list refreshes as soon as the country changes
    c1, c2 = st.columns(2)
    country = c1.selectbox("Your country", sorted(df.UserCountry.dropna().unique()))
    city = c2.selectbox("Your city", sorted(df[df.UserCountry == country].UserCity.dropna().unique()))
    with st.form("trip"):
        c3 = st.container()
        dest_city = c3.selectbox("Destination city", sorted(df.AttractionCity.dropna().unique()))
        c4, c5, c6 = st.columns(3)
        year = c4.number_input("Visit year", 2015, 2035, 2026)
        month = c5.selectbox("Visit month", range(1, 13))
        pref_type = c6.selectbox("Preferred attraction type", ["Any"] + sorted(df.AttractionType.dropna().unique()))
        liked = st.multiselect("Attractions you enjoyed before (improves personalisation)",
                               sorted(df.Attraction.dropna().unique()))
        method = st.radio("Recommendation engine", ["hybrid", "cf", "content"], horizontal=True,
                          format_func={"hybrid": "Hybrid", "cf": "Collaborative", "content": "Content-based"}.get)
        go_btn = st.form_submit_button("✨ Generate my plan", type="primary")

    if go_btn:
        atype = None if pref_type == "Any" else pref_type
        pool = df[df.AttractionCity == dest_city].drop_duplicates("AttractionId")
        if atype and (pool.AttractionType == atype).any():
            pool = pool[pool.AttractionType == atype]
        uni = {f"Share_{m}": 1 / len(lk["modes"]) for m in lk["modes"]}
        probs = pd.Series(clf["model"].predict_proba(encode(clf, build_row(country, city, pool.iloc[0], year, month, uni)))[0],
                          index=clf["classes"]).sort_values(ascending=False)

        left, right = st.columns([1, 2])
        left.markdown(f'<div class="card"><div class="l" style="color:#8fa3c2">PREDICTED VISIT MODE</div>'
                      f'<div class="big">{probs.index[0]}</div>'
                      f'<span class="pill">{probs.iloc[0]:.0%} confidence</span></div>', unsafe_allow_html=True)
        pdf = probs.reset_index(); pdf.columns = ["Mode", "Probability"]
        fig = px.bar(pdf, x="Probability", y="Mode", orientation="h", color="Mode", title="Mode probabilities",
                     color_discrete_sequence=PALETTE)
        fig.update_layout(showlegend=False, yaxis=dict(autorange="reversed"), xaxis_tickformat=".0%")
        right.plotly_chart(style(fig, 260), width="stretch")

        ratings = pd.Series(np.nan, index=rec.item_ids)
        for a_id in rec.item_ids:
            if rec.items.loc[a_id, "Attraction"] in liked:
                ratings[a_id] = 5.0
        recs = (rec.recommend(ratings, 10, method, city=dest_city, att_type=atype) if ratings.notna().any()
                else rec.popular(10, city=dest_city, att_type=atype))
        if recs.empty:
            st.info("No attractions match those filters - try 'Any' type.")
        else:
            recs["PredictedRating"] = [float(np.clip(reg["model"].predict(
                encode(reg, build_row(country, city, r, year, month, {})))[0], 1, 5)) for _, r in recs.iterrows()]
            st.markdown(f"#### Top picks in {dest_city}")
            for i, (_, r) in enumerate(recs.head(3).iterrows(), 1):
                st.markdown(f'<div class="card"><b>#{i} {r.Attraction}</b> '
                            f'<span class="pill">{r.AttractionType}</span>'
                            f'<span class="pill">★ {r.PredictedRating:.2f} predicted</span></div>', unsafe_allow_html=True)
            st.dataframe(recs[["Attraction", "AttractionType", "Score", "PredictedRating"]], hide_index=True,
                         width="stretch",
                         column_config={"PredictedRating": st.column_config.ProgressColumn(
                             "Predicted rating", min_value=1, max_value=5, format="%.2f"),
                             "Score": st.column_config.NumberColumn("Match score", format="%.2f")})

# ================================================================ EXPLORER
elif page == "🔎 Explorer":
    t1, t2 = st.tabs(["Browse", "Find similar attractions"])
    with t1:
        f1, f2 = st.columns(2)
        sel_t = f1.multiselect("Attraction type", sorted(df.AttractionType.dropna().unique()))
        sel_c = f2.multiselect("City", sorted(df.AttractionCity.dropna().unique()))
        d = fdf
        if sel_t: d = d[d.AttractionType.isin(sel_t)]
        if sel_c: d = d[d.AttractionCity.isin(sel_c)]
        t = (d.groupby(["Attraction", "AttractionType", "AttractionCity"]).Rating
               .agg(AvgRating="mean", Visits="count").round(2).reset_index().sort_values("AvgRating", ascending=False))
        st.dataframe(t, hide_index=True, width="stretch", column_config={
            "AvgRating": st.column_config.ProgressColumn("Avg rating", min_value=1, max_value=5, format="%.2f"),
            "Visits": st.column_config.BarChartColumn("Visits") if False else st.column_config.NumberColumn("Visits")})
        fig = px.scatter(t, x="Visits", y="AvgRating", color="AttractionType", hover_name="Attraction",
                         title="Popularity vs satisfaction (find hidden gems: high rating, few visits)")
        st.plotly_chart(style(fig, 420), width="stretch")
    with t2:
        pick = st.selectbox("Pick an attraction", sorted(rec.items.Attraction))
        aid = rec.items.index[rec.items.Attraction == pick][0]
        w = st.slider("Weight on visitor behaviour (vs. type/city similarity)", 0.0, 1.0, 0.6)
        sim = w * rec.item_sim[aid].clip(lower=0) + (1 - w) * rec.content_sim[aid]
        out = rec.items.assign(Similarity=sim.round(3)).drop(index=aid).nlargest(8, "Similarity").reset_index()
        st.dataframe(out[["Attraction", "AttractionType", "AttractionCity", "Similarity"]], hide_index=True,
                     width="stretch", column_config={"Similarity": st.column_config.ProgressColumn(
                         "Similarity", min_value=0, max_value=float(max(out.Similarity.max(), .01)), format="%.3f")})

# ================================================================ SEGMENTS
elif page == "👥 Segments":
    st.subheader("Traveller segmentation (K-Means)")
    prof = user_profiles(df)
    feats = [c for c in prof.columns if c.startswith(("mode_", "type_"))] + ["AvgRating", "Visits", "Domestic"]
    k = st.slider("Number of segments", 2, 8, 4)
    Z = StandardScaler().fit_transform(prof[feats])
    km = KMeans(k, n_init=10, random_state=42).fit(Z)
    prof["Segment"] = km.labels_
    z = pd.DataFrame(Z, columns=feats, index=prof.index).groupby(prof.Segment).mean()
    names = {}
    for s in z.index:  # persona name = the strongest distinguishing trait
        f = z.loc[s].abs().idxmax()
        lab = f.replace("mode_", "").replace("type_", "") + (" lover" if f.startswith("type_") else " traveller")
        lab = lab if z.loc[s, f] > 0 else "Low " + f.replace("mode_", "").replace("type_", "")
        names[s] = f"{s + 1}. {lab}"
    prof["Persona"] = prof.Segment.map(names)
    xy = PCA(2, random_state=42).fit_transform(Z)
    prof["PC1"], prof["PC2"] = xy[:, 0], xy[:, 1]
    a, b = st.columns([3, 2])
    a.plotly_chart(style(px.scatter(prof, x="PC1", y="PC2", color="Persona", opacity=.7,
                                    title="Segments in 2-D (PCA projection)"), 440), width="stretch")
    summ = prof.groupby("Persona").agg(Travellers=("Visits", "size"), AvgVisits=("Visits", "mean"),
                                       AvgRating=("AvgRating", "mean")).round(2)
    b.markdown("##### Segment sizes")
    b.dataframe(summ, width="stretch")
    mode_cols = [c for c in prof.columns if c.startswith("mode_")]
    mp = prof.groupby("Persona")[mode_cols].mean().rename(columns=lambda c: c[5:])
    st.plotly_chart(style(px.imshow(mp, color_continuous_scale="Tealgrn", text_auto=".2f", aspect="auto",
                                    title="Visit-mode mix per segment → target promotions accordingly"), 360),
                    width="stretch")
    pick = st.selectbox("Marketing playbook for", list(summ.index))
    row = prof[prof.Persona == pick]
    top_mode = row[mode_cols].mean().idxmax()[5:]
    type_cols = [c for c in prof.columns if c.startswith("type_")]
    top_type = row[type_cols].mean().idxmax()[5:]
    st.markdown(f'<div class="card">💡 <b>{pick}</b>: mostly <b>{top_mode}</b> trips, favours <b>{top_type}</b>. '
                f'Promote {top_type.lower()} packages tailored to {top_mode.lower()} travel.</div>', unsafe_allow_html=True)

# ================================================================ MODEL LAB
else:
    st.subheader("Model lab")
    comp = read_report("model_comparison.csv")
    t1, t2, t3 = st.tabs(["Rating regression", "Visit-mode classification", "Recommenders"])
    with t1:
        r = comp[comp.Task == "Regression"].dropna(axis=1, how="all")
        c = st.columns(len(r))
        for col, (_, x) in zip(c, r.iterrows()):
            kpi(col, x.Model, f"R² {x.R2:.3f}", f"RMSE {x.RMSE:.3f} · MAE {x.MAE:.3f}")
        a, b = st.columns(2)
        imp = read_report("importance_regression.csv").head(10)
        a.plotly_chart(style(px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h",
                                    title="What drives predicted rating (permutation importance)"), 400), width="stretch")
        pr = read_report("regression_preds.csv")
        fig = px.density_heatmap(pr, x="actual", y="predicted", nbinsx=9, nbinsy=20, color_continuous_scale="Tealgrn",
                                 title="Actual vs predicted rating")
        b.plotly_chart(style(fig, 400), width="stretch")
    with t2:
        r = comp[comp.Task == "Classification"].dropna(axis=1, how="all")
        c = st.columns(len(r))
        for col, (_, x) in zip(c, r.iterrows()):
            kpi(col, x.Model, f"F1 {x.F1:.3f}", f"Acc {x.Accuracy:.3f} · P {x.Precision:.3f} · R {x.Recall:.3f}")
        a, b = st.columns(2)
        cm = read_report("confusion_matrix.csv")
        a.plotly_chart(style(px.imshow(cm.div(cm.sum(axis=1), axis=0), text_auto=".2f", color_continuous_scale="Tealgrn",
                                       labels=dict(x="Predicted", y="Actual"), title="Confusion matrix (row-normalised)"),
                             400), width="stretch")
        imp = read_report("importance_classification.csv").head(10)
        b.plotly_chart(style(px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h",
                                    title="What drives predicted visit mode"), 400), width="stretch")
    with t3:
        r = comp[comp.Task == "Recommendation"].dropna(axis=1, how="all").drop(columns="Task")
        st.dataframe(r.round(4), hide_index=True, width="stretch")
        m = r.melt("Model", ["Precision@10", "Recall@10", "MAP@10"])
        st.plotly_chart(style(px.bar(m, x="variable", y="value", color="Model", barmode="group",
                                     title="Ranking quality @10 (relevant = held-out rating ≥ 4)"), 380), width="stretch")