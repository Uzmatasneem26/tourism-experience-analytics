"""Step 3 - Train + evaluate regression, classification and recommendation models.

Run:  python src/train_models.py
Outputs: models/*.joblib, reports/metrics.json, reports/model_comparison.csv
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
except Exception:  # lightgbm optional
    LGBMClassifier = LGBMRegressor = None

from recommender import Recommender

ROOT = Path(__file__).resolve().parents[1]
MODELS, REPORTS = ROOT / "models", ROOT / "reports"
MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
SEED = 42

# UserCity (~9k levels, mostly 1-2 rows each) only adds noise/overfitting, so it is not used as a feature
CAT = ["UserContinent", "UserRegion", "UserCountry", "AttractionType",
       "AttractionCity", "AttractionCountry", "Season"]
NUM_BASE = ["VisitYear", "VisitMonth", "IsDomestic"]


# ---------------------------------------------------------------- features
def oof_mean(train, key, target, fallback, k=5):
    """Out-of-fold mean of `target` per `key`: each training row is encoded using only the OTHER folds.
    (Leave-one-out encoding leaks the row's own value in reverse and lets tree models decode it.)"""
    out = pd.Series(np.nan, index=train.index)
    for tr_idx, va_idx in KFold(k, shuffle=True, random_state=SEED).split(train):
        m = train.iloc[tr_idx].groupby(key)[target].mean()
        out.iloc[va_idx] = train.iloc[va_idx][key].map(m).values
    return out.fillna(fallback)


def add_history_features(train, test):
    """Aggregate user/attraction history from TRAIN only; out-of-fold for training rows."""
    train, test = train.copy(), test.copy()
    gm = train.Rating.mean()
    # regression history features
    train["AttrAvgRating"] = oof_mean(train, "AttractionId", "Rating", gm)
    train["UserAvgRating"] = oof_mean(train, "UserId", "Rating", gm)
    test["AttrAvgRating"] = test.AttractionId.map(train.groupby("AttractionId").Rating.mean()).fillna(gm)
    test["UserAvgRating"] = test.UserId.map(train.groupby("UserId").Rating.mean()).fillna(gm)
    train["AttrPopularity"] = train.AttractionId.map(train.AttractionId.value_counts())
    test["AttrPopularity"] = test.AttractionId.map(train.AttractionId.value_counts()).fillna(0)
    # classification history: user's share of each past visit mode (out-of-fold)
    modes = sorted(train.VisitMode.unique())
    for md in modes:
        train["_ind"] = (train.VisitMode == md).astype(float)
        train[f"Share_{md}"] = oof_mean(train, "UserId", "_ind", 1 / len(modes))
        sh = train.groupby("UserId")["_ind"].mean()
        test[f"Share_{md}"] = test.UserId.map(sh).fillna(1 / len(modes))
    train = train.drop(columns="_ind")
    return train, test, modes


def encode(train, test, cols):
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    train[cols] = enc.fit_transform(train[cols].astype(str))
    test[cols] = enc.transform(test[cols].astype(str))
    return enc


def main():
    df = pd.read_csv(ROOT / "data" / "processed" / "master.csv")
    metrics = {}

    # one shared split so all three tasks are evaluated on the same held-out rows
    train, test = train_test_split(df, test_size=0.2, random_state=SEED)
    train, test, modes = add_history_features(train, test)
    enc = encode(train, test, CAT)

    # ============================================================ REGRESSION
    reg_feats = CAT + NUM_BASE + ["AttrAvgRating", "UserAvgRating", "AttrPopularity"]
    regs = {"LinearRegression": LinearRegression(),
            "RandomForest": RandomForestRegressor(300, min_samples_leaf=40, max_features=0.5, n_jobs=-1, random_state=SEED)}
    if LGBMRegressor:
        regs["LightGBM"] = LGBMRegressor(n_estimators=300, learning_rate=0.02, num_leaves=15, min_child_samples=100,
                                         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5,
                                         random_state=SEED, verbose=-1)
    rows, best_reg, best_r2 = [], None, -9
    for name, mdl in regs.items():
        mdl.fit(train[reg_feats], train.Rating)
        p = np.clip(mdl.predict(test[reg_feats]), 1, 5)
        r = dict(Task="Regression", Model=name, R2=r2_score(test.Rating, p),
                 MSE=mean_squared_error(test.Rating, p), RMSE=mean_squared_error(test.Rating, p) ** .5,
                 MAE=mean_absolute_error(test.Rating, p))
        rows.append(r)
        if r["R2"] > best_r2:
            best_reg, best_r2, reg_name = mdl, r["R2"], name
    metrics["regression_best"] = reg_name
    sub = test.sample(min(2000, len(test)), random_state=SEED)
    pi = permutation_importance(best_reg, sub[reg_feats], sub.Rating, n_repeats=5, random_state=SEED, n_jobs=-1)
    pd.DataFrame({"feature": reg_feats, "importance": pi.importances_mean}).sort_values(
        "importance", ascending=False).to_csv(REPORTS / "importance_regression.csv", index=False)
    pd.DataFrame({"actual": sub.Rating.values, "predicted": np.clip(best_reg.predict(sub[reg_feats]), 1, 5)}).to_csv(
        REPORTS / "regression_preds.csv", index=False)

    # ======================================================== CLASSIFICATION
    share_cols = [f"Share_{m}" for m in modes]
    clf_feats = CAT + NUM_BASE + ["AttrAvgRating", "AttrPopularity"] + share_cols
    clfs = {"LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "RandomForest": RandomForestClassifier(300, min_samples_leaf=10, n_jobs=-1,
                                                   class_weight="balanced", random_state=SEED)}
    if LGBMClassifier:
        clfs["LightGBM"] = LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50, class_weight="balanced",
                                          random_state=SEED, verbose=-1)
    best_clf, best_f1 = None, -1
    for name, mdl in clfs.items():
        mdl.fit(train[clf_feats], train.VisitMode)
        p = mdl.predict(test[clf_feats])
        r = dict(Task="Classification", Model=name, Accuracy=accuracy_score(test.VisitMode, p),
                 Precision=precision_score(test.VisitMode, p, average="weighted", zero_division=0),
                 Recall=recall_score(test.VisitMode, p, average="weighted", zero_division=0),
                 F1=f1_score(test.VisitMode, p, average="weighted"))
        rows.append(r)
        if r["F1"] > best_f1:
            best_clf, best_f1, clf_name = mdl, r["F1"], name
    metrics["classification_best"] = clf_name
    pc = best_clf.predict(test[clf_feats])
    labels = sorted(df.VisitMode.unique())
    pd.DataFrame(confusion_matrix(test.VisitMode, pc, labels=labels), index=labels, columns=labels).to_csv(
        REPORTS / "confusion_matrix.csv")
    sub = test.sample(min(2000, len(test)), random_state=SEED)
    pi = permutation_importance(best_clf, sub[clf_feats], sub.VisitMode, n_repeats=5, random_state=SEED,
                                scoring="f1_weighted", n_jobs=-1)
    pd.DataFrame({"feature": clf_feats, "importance": pi.importances_mean}).sort_values(
        "importance", ascending=False).to_csv(REPORTS / "importance_classification.csv", index=False)

    # ====================================================== RECOMMENDATION
    full_train = df.loc[train.index]
    k = 10
    for method in ["cf", "content", "hybrid"]:
        rec = Recommender().fit(full_train)
        # RMSE on held-out ratings (item-based CF / hybrid scores)
        preds = []
        for uid, grp in test.groupby("UserId"):
            if uid not in rec.R.index:
                preds += [(rec.global_mean, r) for r in grp.Rating]; continue
            s = rec.score(rec.R.loc[uid], method)
            preds += [(s[a], r) for a, r in zip(grp.AttractionId, grp.Rating) if a in s.index]
        pr, tr = np.array(preds).T
        # Precision@K / MAP@K : relevant = held-out rating >= 4
        aps, precs, recs = [], [], []
        for uid, grp in test.groupby("UserId"):
            rel = set(grp.loc[grp.Rating >= 4, "AttractionId"])
            if not rel or uid not in rec.R.index:
                continue
            top = rec.recommend(rec.R.loc[uid], n=k, method=method)["AttractionId"].tolist()
            hits = np.cumsum([t in rel for t in top])
            aps.append(sum((hits[i] / (i + 1)) for i, t in enumerate(top) if t in rel) / min(len(rel), k))
            precs.append(hits[-1] / k); recs.append(hits[-1] / len(rel))
        rows.append(dict(Task="Recommendation", Model=f"{method}", RMSE=float(np.sqrt(np.mean((pr - tr) ** 2))),
                         **{f"Precision@{k}": float(np.mean(precs)), f"Recall@{k}": float(np.mean(recs)),
                            f"MAP@{k}": float(np.mean(aps))}))
    # final recommender trained on ALL data for the app
    final_rec = Recommender().fit(df)

    # ============================================ refit final models on ALL
    full_tr, full_te, _ = add_history_features(df, df.head(1))
    final_enc = encode(full_tr, full_te, CAT)
    best_reg.fit(full_tr[reg_feats], full_tr.Rating)
    best_clf.fit(full_tr[clf_feats], full_tr.VisitMode)
    clf_classes = list(best_clf.classes_)

    # lookup tables the app needs at inference time (history features for unseen rows)
    lookups = dict(
        attr_avg=df.groupby("AttractionId").Rating.mean(), attr_pop=df.AttractionId.value_counts(),
        user_avg=df.groupby("UserId").Rating.mean(), global_mean=df.Rating.mean(), modes=modes)

    joblib.dump(dict(model=best_reg, features=reg_feats, encoder=final_enc, cat=CAT), MODELS / "regressor.joblib")
    joblib.dump(dict(model=best_clf, features=clf_feats, encoder=final_enc, cat=CAT, classes=clf_classes),
                MODELS / "classifier.joblib")
    joblib.dump(final_rec, MODELS / "recommender.joblib")
    joblib.dump(lookups, MODELS / "lookups.joblib")

    comp = pd.DataFrame(rows)
    comp.to_csv(REPORTS / "model_comparison.csv", index=False)
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.set_option("display.width", 200)
    for t, g in comp.groupby("Task"):
        print(f"\n== {t} ==\n", g.dropna(axis=1, how="all").drop(columns="Task").round(4).to_string(index=False))
    print("\nBest:", metrics)


if __name__ == "__main__":
    main()
