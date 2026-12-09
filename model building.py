
import numpy as np, pandas as pd, warnings, time
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, roc_auc_score, f1_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
warnings.filterwarnings("ignore")
rng = 42

df = pd.read_excel("online_course_recommendation_v2 (1).xlsx").drop_duplicates(["user_id", "course_id"]).reset_index(drop=True)
df["liked"] = (df.rating >= 4).astype(int)
# NOTE: course_id is NOT a stable course (each id maps to ~8 different names), so the
# recommendable "item" used for collaborative / content models is course_name (20 items).
ITEM = "course_name"
train, test = train_test_split(df, test_size=0.2, random_state=rng)
print(f"rows={len(df):,} users={df.user_id.nunique():,} items={df[ITEM].nunique()}  train={len(train):,} test={len(test):,}")

results = []          # rating-prediction metrics
rank_results = []     # top-N recommendation metrics

def rate_eval(name, pred, y=test.rating.values):
    pred = np.clip(pred, 1, 5)
    results.append(dict(model=name, RMSE=np.sqrt(mean_squared_error(y, pred)), MAE=mean_absolute_error(y, pred)))

# ------------------------------------------------------------------ 2. BASELINES
gmean = train.rating.mean()
rate_eval("Global mean", np.full(len(test), gmean))

item_mean = train.groupby(ITEM).rating.mean()
rate_eval("Item (course) mean", test[ITEM].map(item_mean).fillna(gmean).values)

user_mean = train.groupby("user_id").rating.mean()
rate_eval("User mean", test.user_id.map(user_mean).fillna(gmean).values)

# bias model: global + item bias + user bias (shrunk)
def bias_model(train, lam=5):
    ib = (train.groupby(ITEM).rating.sum() - gmean*train.groupby(ITEM).size()) / (lam + train.groupby(ITEM).size())
    r = train.rating - gmean - train[ITEM].map(ib)
    ub = r.groupby(train.user_id).sum() / (lam + r.groupby(train.user_id).size())
    return ib, ub
ib, ub = bias_model(train)
rate_eval("Bias model (global+user+item)",
          gmean + test[ITEM].map(ib).fillna(0).values + test.user_id.map(ub).fillna(0).values)

# ------------------------------------------------------------------ 3. SUPERVISED (feature based)
num = ["course_duration_hours","enrollment_numbers","course_price","feedback_score","time_spent_hours","previous_courses_taken"]
cat = ["course_name","instructor","certification_offered","difficulty_level","study_material_available"]
def prep(scale=True):
    return ColumnTransformer([("n", StandardScaler() if scale else "passthrough", num),
                              ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
X_tr, X_te = train[num+cat], test[num+cat]

models = {
 "Ridge regression":            Pipeline([("p", prep()), ("m", Ridge(alpha=10))]),
 "Random Forest regressor":     Pipeline([("p", prep(False)), ("m", RandomForestRegressor(200, min_samples_leaf=30, n_jobs=-1, random_state=rng))]),
 "Gradient Boosting regressor": Pipeline([("p", prep(False)), ("m", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=rng))]),
}
fitted = {}
for n, m in models.items():
    m.fit(X_tr, train.rating); fitted[n] = m
    rate_eval(n, m.predict(X_te))

# classification view: will the learner like the course (rating >= 4)?
clf_results = []
for n, m in {"Logistic regression": Pipeline([("p", prep()), ("m", LogisticRegression(max_iter=500))]),
             "Gradient Boosting classifier": Pipeline([("p", prep(False)), ("m", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=rng))])}.items():
    m.fit(X_tr, train.liked); p = m.predict_proba(X_te)[:, 1]
    clf_results.append(dict(model=n, AUC=roc_auc_score(test.liked, p), F1=f1_score(test.liked, p > .5),
                            base_rate=test.liked.mean()))

# ------------------------------------------------------------------ 3b. USER x ITEM MATRIX
users = pd.Index(sorted(df.user_id.unique())); items = pd.Index(sorted(df[ITEM].unique()))
uidx = {u: i for i, u in enumerate(users)}; iidx = {c: i for i, c in enumerate(items)}
def build(frame):
    g = frame.groupby(["user_id", ITEM]).rating.mean().reset_index()
    return csr_matrix((g.rating, (g.user_id.map(uidx), g[ITEM].map(iidx))), shape=(len(users), len(items)))
R = build(train)
mask = R.copy(); mask.data[:] = 1
# centre ratings on the user/item bias model
Rc = R.copy().tolil()
rows, cols = R.nonzero()
bias_u = np.array([ub.get(u, 0) for u in users]); bias_i = np.array([ib.get(c, 0) for c in items])
Rc = csr_matrix(((np.asarray(R[rows, cols]).ravel() - gmean - bias_u[rows] - bias_i[cols]), (rows, cols)), shape=R.shape)

# ------------------------------------------------------------------ 4. COLLABORATIVE FILTERING
# 4a. Item-based KNN on residuals
sim = cosine_similarity(Rc.T); np.fill_diagonal(sim, 0)
def itemknn_predict(frame, k=5):
    out = []
    Rd = Rc.tocsr()
    for u, c in zip(frame.user_id.map(uidx), frame[ITEM].map(iidx)):
        row = Rd[u]; js = row.indices
        base = gmean + bias_u[u] + bias_i[c]
        if len(js) == 0: out.append(base); continue
        s = sim[c, js]; top = np.argsort(-np.abs(s))[:k]
        den = np.abs(s[top]).sum()
        out.append(base + (s[top] * row.data[top]).sum()/den if den > 0 else base)
    return np.array(out)
rate_eval("Item-item KNN CF", itemknn_predict(test))

# 4b. Matrix factorisation (truncated SVD on residuals)
for k in (3, 8):
    svd = TruncatedSVD(k, random_state=rng).fit(Rc)
    U = svd.transform(Rc); Rhat = U @ svd.components_
    pred = gmean + bias_u[test.user_id.map(uidx)] + bias_i[test[ITEM].map(iidx)] + Rhat[test.user_id.map(uidx), test[ITEM].map(iidx)]
    rate_eval(f"SVD matrix factorisation (k={k})", pred)

# ------------------------------------------------------------------ 5. CONTENT-BASED
# course profile = mean of attributes per course_name; user profile = rating-weighted mean of liked courses
prof_num = train.groupby(ITEM)[num].mean()
prof_cat = pd.get_dummies(train.groupby(ITEM)[["difficulty_level","certification_offered","study_material_available"]]
                          .agg(lambda s: s.mode()[0]))
prof_num_z = pd.DataFrame(StandardScaler().fit_transform(prof_num), index=prof_num.index, columns=num)
prof = pd.concat([prof_num_z, prof_cat.astype(float)], axis=1).reindex(items).fillna(0)
csim = cosine_similarity(prof.values)

# ------------------------------------------------------------------ 6. TOP-N RANKING EVALUATION
# For every test user with >=1 liked test course, hide it and see if the model ranks it in the top K among unseen courses.
K = 5
liked_test = test[test.liked == 1].groupby("user_id")[ITEM].apply(set)
seen_train = train.groupby("user_id")[ITEM].apply(set)
pop = train[train.liked == 1].groupby(ITEM).size().reindex(items).fillna(0).values
svd8 = TruncatedSVD(8, random_state=rng).fit(Rc); Uemb = svd8.transform(Rc); Rhat8 = Uemb @ svd8.components_ + bias_i[None, :]
hgb = fitted["Gradient Boosting regressor"]
rng_np = np.random.default_rng(rng)

def user_scores(u, how):
    ui = uidx[u]
    if how == "Random": return rng_np.random(len(items))
    if how == "Popularity (most liked)": return pop.copy()
    if how == "Content-based":
        liked_items = train[(train.user_id == u) & (train.liked == 1)][ITEM].map(iidx).values
        return csim[liked_items].mean(0) if len(liked_items) else pop / (pop.max() or 1)
    if how == "Item-item CF":
        row = Rc[ui]; return (sim[:, row.indices] * row.data).sum(1) + bias_i if row.nnz else bias_i.copy()
    if how == "SVD (k=8)": return Rhat8[ui]
    if how == "Hybrid (SVD + content + popularity)":
        z = lambda a: (a - a.mean()) / (a.std() + 1e-9)
        return 0.5*z(Rhat8[ui]) + 0.3*z(user_scores(u, "Content-based")) + 0.2*z(pop)

methods = ["Random","Popularity (most liked)","Content-based","Item-item CF","SVD (k=8)","Hybrid (SVD + content + popularity)"]
eval_users = [u for u in liked_test.index if u in seen_train.index][:6000]
for how in methods:
    hits, prec, rec = [], [], []
    for u in eval_users:
        s = user_scores(u, how).astype(float)
        for c in seen_train[u]: s[iidx[c]] = -np.inf
        top = set(items[np.argsort(-s)[:K]]); rel = liked_test[u] - seen_train[u]
        if not rel: continue
        h = len(top & rel); hits.append(h > 0); prec.append(h / K); rec.append(h / len(rel))
    rank_results.append(dict(model=how, **{f"HitRate@{K}": np.mean(hits), f"Precision@{K}": np.mean(prec), f"Recall@{K}": np.mean(rec)}, users=len(hits)))

# ------------------------------------------------------------------ 7. REPORT
pd.set_option("display.width", 200)
rt = pd.DataFrame(results).sort_values("RMSE"); ct = pd.DataFrame(clf_results); rk = pd.DataFrame(rank_results).sort_values(f"HitRate@{K}", ascending=False)
print("\n=== Rating prediction (lower is better) ===\n", rt.round(4).to_string(index=False))
print("\n=== 'Will like it' classification (rating>=4) ===\n", ct.round(4).to_string(index=False))
print(f"\n=== Top-{K} recommendation ranking ===\n", rk.round(4).to_string(index=False))

# feature importance (permutation) for the GB model
from sklearn.inspection import permutation_importance
sub = test.sample(8000, random_state=rng)
pi = permutation_importance(hgb, sub[num+cat], sub.rating, n_repeats=3, random_state=rng, scoring="neg_root_mean_squared_error")
fi = pd.Series(pi.importances_mean, index=num+cat).sort_values(ascending=False)
print("\n=== Permutation importance (GB regressor, RMSE increase) ===\n", fi.round(5).to_string())

import os

os.makedirs("outputs", exist_ok=True)

with pd.ExcelWriter("outputs/model_results.xlsx") as w:
    # Keep your existing Excel writing commands here
    rt.to_excel(w, sheet_name="Rating prediction", index=False); ct.to_excel(w, sheet_name="Classification", index=False)
    rk.to_excel(w, sheet_name="Top-N ranking", index=False); fi.rename("importance").to_frame().to_excel(w, sheet_name="Feature importance")

# sample recommendations
print("\n=== Sample recommendations (Hybrid, top 5) ===")
for u in eval_users[:3]:
    s = user_scores(u, "Hybrid (SVD + content + popularity)").astype(float)
    for c in seen_train[u]: s[iidx[c]] = -np.inf
    print(f"user {u} (already took: {sorted(seen_train[u])}) ->", list(items[np.argsort(-s)[:5]]))
