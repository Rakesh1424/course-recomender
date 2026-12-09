"""Hybrid course recommender: SVD collaborative filtering + content-based + popularity."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

ITEM = "course_name"
NUM = ["course_duration_hours", "course_price", "feedback_score",
       "time_spent_hours", "enrollment_numbers", "rating"]
LAMBDA = 5  # shrinkage for bias terms


def _z(a):
    a = np.asarray(a, dtype=float)
    return (a - a.mean()) / (a.std() + 1e-9)


@dataclass
class HybridRecommender:
    df: pd.DataFrame
    items: pd.Index
    gmean: float
    item_bias: np.ndarray
    comps: np.ndarray            # SVD components (k x n_items)
    pop: np.ndarray              # popularity (liked counts)
    content_sim: np.ndarray      # item-item content similarity
    user_rows: dict              # user_id -> {item_idx: rating}
    course_info: pd.DataFrame

    # ---------- fitting ----------
    @classmethod
    def fit(cls, df: pd.DataFrame, k: int = 8):
        df = df.drop_duplicates(["user_id", "course_id"]).copy()
        items = pd.Index(sorted(df[ITEM].unique()))
        iidx = {c: i for i, c in enumerate(items)}
        gmean = df.rating.mean()

        g = df.groupby(ITEM).rating.agg(["sum", "count"])
        ib = ((g["sum"] - gmean * g["count"]) / (LAMBDA + g["count"])).reindex(items).values

        # user x item rating matrix (mean if a user took the same course name twice)
        ui = df.groupby(["user_id", ITEM]).rating.mean().reset_index()
        users = pd.Index(sorted(ui.user_id.unique()))
        uidx = {u: i for i, u in enumerate(users)}
        r, c = ui.user_id.map(uidx).values, ui[ITEM].map(iidx).values
        resid = ui.rating.values - gmean - ib[c]
        cnt = np.bincount(r, minlength=len(users))
        ub = np.bincount(r, weights=resid, minlength=len(users)) / (LAMBDA + cnt)
        Rc = csr_matrix((resid - ub[r], (r, c)), shape=(len(users), len(items)))
        svd = TruncatedSVD(k, random_state=42).fit(Rc)

        pop = ui[ui.rating >= 4].groupby(ITEM).size().reindex(items).fillna(0).values

        info = df.groupby(ITEM).agg(
            avg_rating=("rating", "mean"), learners=("user_id", "nunique"),
            avg_price=("course_price", "mean"), avg_duration_h=("course_duration_hours", "mean"),
            avg_feedback=("feedback_score", "mean"),
            pct_certified=("certification_offered", lambda s: (s == "Yes").mean()),
            like_rate=("rating", lambda s: (s >= 4).mean()),
        ).reindex(items)

        prof = df.groupby(ITEM)[["course_duration_hours", "course_price", "feedback_score",
                                 "time_spent_hours", "rating"]].mean().reindex(items)
        prof_z = StandardScaler().fit_transform(prof)
        dif = pd.crosstab(df[ITEM], df.difficulty_level, normalize="index").reindex(items).values
        cert = info[["pct_certified"]].values
        content_sim = cosine_similarity(np.hstack([prof_z, dif * 3, cert * 3]))

        user_rows = {}
        for u, i, rt in zip(ui.user_id.values, c, ui.rating.values):
            user_rows.setdefault(u, {})[int(i)] = float(rt)

        return cls(df, items, gmean, ib, svd.components_, pop, content_sim, user_rows, info)

    # ---------- scoring ----------
    def _svd_scores(self, ratings: dict):
        n = len(self.items)
        if not ratings:
            return self.item_bias.copy()
        idx = np.array(list(ratings.keys())); val = np.array(list(ratings.values()))
        resid = val - self.gmean - self.item_bias[idx]
        ub = resid.sum() / (LAMBDA + len(idx))
        vec = np.zeros(n); vec[idx] = resid - ub
        return self.gmean + ub + self.item_bias + (vec @ self.comps.T) @ self.comps

    def _content_scores(self, ratings: dict):
        liked = [i for i, r in ratings.items() if r >= 4]
        if not liked:
            return np.zeros(len(self.items))
        return self.content_sim[liked].mean(0)

    def recommend(self, ratings: dict, top_n=5, w=(0.5, 0.3, 0.2)):
        """ratings: {item_idx: rating}. Returns DataFrame with hybrid score + components."""
        s = _z(self._svd_scores(ratings)); c = _z(self._content_scores(ratings)) if ratings else np.zeros(len(self.items))
        p = _z(self.pop)
        total = w[0] * s + w[1] * c + w[2] * p
        out = pd.DataFrame({"course": self.items, "hybrid_score": total,
                            "collaborative": w[0] * s, "content": w[1] * c, "popularity": w[2] * p})
        out = out[~out.index.isin(ratings.keys())].sort_values("hybrid_score", ascending=False).head(top_n)
        out = out.join(self.course_info, on="course")
        out["why"] = out[["collaborative", "content", "popularity"]].idxmax(axis=1).map(
            {"collaborative": "Learners with similar tastes liked it",
             "content": "Similar to courses you liked",
             "popularity": "Popular with learners overall"})
        return out.reset_index(drop=True)

    def ratings_for_user(self, user_id):
        return dict(self.user_rows.get(user_id, {}))

    def offerings(self, course, difficulty=None, max_price=None, certified=None, n=5):
        d = self.df[self.df[ITEM] == course]
        if difficulty: d = d[d.difficulty_level.isin(difficulty)]
        if max_price is not None: d = d[d.course_price <= max_price]
        if certified: d = d[d.certification_offered == "Yes"]
        d = d.assign(q=d.rating * 0.6 + d.feedback_score * 5 * 0.4).sort_values("q", ascending=False)
        return d[["course_id", "instructor", "difficulty_level", "course_duration_hours",
                  "course_price", "certification_offered", "rating", "feedback_score"]].head(n)
