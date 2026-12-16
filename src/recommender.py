"""Collaborative, content-based and hybrid attraction recommenders."""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class Recommender:
    def __init__(self, k_neighbors=30, alpha=0.6):
        self.k, self.alpha = k_neighbors, alpha  # alpha = weight of collaborative score in hybrid

    def fit(self, df):
        """df needs: UserId, AttractionId, Rating, AttractionType, AttractionCity"""
        self.items = (df.drop_duplicates("AttractionId")
                        .set_index("AttractionId")[["Attraction", "AttractionType", "AttractionCity", "AttractionCountry"]])
        self.global_mean = df.Rating.mean()
        r = df.groupby(["UserId", "AttractionId"]).Rating.mean().unstack()
        self.R = r
        self.item_ids = list(self.items.index)
        self.R = self.R.reindex(columns=self.item_ids)
        self.user_mean = self.R.mean(axis=1)
        centred = self.R.sub(self.user_mean, axis=0).fillna(0)
        self.item_sim = pd.DataFrame(cosine_similarity(centred.T.values),
                                     index=self.item_ids, columns=self.item_ids)
        # content features: one-hot type + city
        feat = pd.get_dummies(self.items[["AttractionType", "AttractionCity"]]).astype(float)
        self.content_sim = pd.DataFrame(cosine_similarity(feat.values), index=self.item_ids, columns=self.item_ids)
        self.item_pop = df.groupby("AttractionId").Rating.agg(["mean", "count"])
        return self

    # ---- scoring ------------------------------------------------------
    def _cf_scores(self, user_ratings: pd.Series) -> pd.Series:
        """Item-based CF: predicted rating from the user's rated items."""
        rated = user_ratings.dropna()
        if rated.empty:
            return pd.Series(self.global_mean, index=self.item_ids)
        mu = rated.mean()
        sims = self.item_sim.loc[:, rated.index]
        num = sims.values @ (rated.values - mu)
        den = np.abs(sims.values).sum(axis=1) + 1e-9
        return pd.Series(mu + num / den, index=self.item_ids).clip(1, 5)

    def _content_scores(self, user_ratings: pd.Series) -> pd.Series:
        rated = user_ratings.dropna()
        if rated.empty:
            return pd.Series(0.0, index=self.item_ids)
        w = (rated - rated.mean() + 1.0).clip(lower=0.1)  # liked items count more
        s = self.content_sim.loc[:, rated.index].values @ w.values / w.sum()
        return pd.Series(s, index=self.item_ids)

    def score(self, user_ratings: pd.Series, method="hybrid") -> pd.Series:
        cf = self._cf_scores(user_ratings)
        if method == "cf":
            return cf
        cb = self._content_scores(user_ratings)
        cb_scaled = 1 + 4 * cb  # put on a 1-5 scale
        if method == "content":
            return cb_scaled
        return self.alpha * cf + (1 - self.alpha) * cb_scaled

    def recommend(self, user_ratings: pd.Series, n=10, method="hybrid", city=None, att_type=None):
        s = self.score(user_ratings, method)
        s = s.drop(user_ratings.dropna().index, errors="ignore")
        out = self.items.loc[s.index].assign(Score=s.round(3))
        out.index.name = "AttractionId"
        if city:
            out = out[out.AttractionCity == city]
        if att_type:
            out = out[out.AttractionType == att_type]
        return out.sort_values("Score", ascending=False).head(n).reset_index()

    def recommend_for_user(self, user_id, n=10, method="hybrid", **kw):
        if user_id in self.R.index:
            return self.recommend(self.R.loc[user_id], n, method, **kw)
        return self.popular(n, **kw)

    def popular(self, n=10, city=None, att_type=None, min_count=5):
        """Cold-start fallback: Bayesian-ish popularity."""
        p = self.item_pop.copy()
        p["Score"] = (p["mean"] * p["count"] + self.global_mean * min_count) / (p["count"] + min_count)
        out = self.items.join(p["Score"]).reset_index()
        if city:
            out = out[out.AttractionCity == city]
        if att_type:
            out = out[out.AttractionType == att_type]
        return out.sort_values("Score", ascending=False).head(n).assign(Score=lambda d: d.Score.round(3))
