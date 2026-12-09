import os
import pandas as pd
import streamlit as st
from recommender import HybridRecommender, ITEM

st.set_page_config(page_title="Course Recommender", page_icon="🎓", layout="wide")
DATA = os.path.join(os.path.dirname(__file__), "data", "online_course_recommendation.csv")


def inr(x):
    """Format a number as Indian rupees with lakh/crore digit grouping, e.g. ₹1,23,456."""
    n = int(round(x)); d = str(abs(n))
    if len(d) > 3:
        head, tail, groups = d[:-3], d[-3:], []
        while len(head) > 2:
            groups.insert(0, head[-2:]); head = head[:-2]
        if head: groups.insert(0, head)
        d = ",".join(groups + [tail])
    return ("-" if n < 0 else "") + "₹" + d


@st.cache_data(show_spinner="Loading data…")
def load(path_or_file):
    if isinstance(path_or_file, str):
        return pd.read_csv(path_or_file)
    name = getattr(path_or_file, "name", "")
    return pd.read_excel(path_or_file) if name.endswith("xlsx") else pd.read_csv(path_or_file)


@st.cache_resource(show_spinner="Training hybrid model…")
def train(df, k):
    return HybridRecommender.fit(df, k=k)


# ------------------------------------------------------------ sidebar
st.sidebar.title("🎓 Course Recommender")
up = st.sidebar.file_uploader("Optional: upload your own data (csv/xlsx)", type=["csv", "xlsx"])
df = load(up if up else DATA)
k = st.sidebar.slider("SVD latent factors", 2, 15, 8)
model = train(df, k)

st.sidebar.subheader("Hybrid weights")
w_cf = st.sidebar.slider("Collaborative (SVD)", 0.0, 1.0, 0.5, 0.05)
w_ct = st.sidebar.slider("Content-based", 0.0, 1.0, 0.3, 0.05)
w_pop = st.sidebar.slider("Popularity", 0.0, 1.0, 0.2, 0.05)
tot = (w_cf + w_ct + w_pop) or 1.0
weights = (w_cf / tot, w_ct / tot, w_pop / tot)
st.sidebar.caption(f"Normalised: CF {weights[0]:.2f} · Content {weights[1]:.2f} · Pop {weights[2]:.2f}")
top_n = st.sidebar.slider("Number of recommendations", 3, 15, 5)

st.sidebar.subheader("Price and filters")
rate = st.sidebar.number_input("USD → INR rate (₹ per $1)", min_value=50.0, max_value=150.0, value=95.0, step=0.5,
                               help="Prices in the data are in US dollars and are converted at this rate.")
diff = st.sidebar.multiselect("Difficulty", ["Beginner", "Intermediate", "Advanced"])
max_price_inr = st.sidebar.slider("Max price (₹)", int(20 * rate), int(500 * rate), int(500 * rate), step=500, format="₹%d")
cert = st.sidebar.checkbox("Certification only")

# ------------------------------------------------------------ main
st.title("Hybrid Online Course Recommendation")
tab1, tab2, tab3 = st.tabs(["Recommend", "Course explorer", "About"])

with tab1:
    mode = st.radio("Who are we recommending for?", ["Existing learner", "New learner (cold start)"], horizontal=True)
    ratings = {}
    if mode == "Existing learner":
        uid = st.number_input("User ID", min_value=int(df.user_id.min()), max_value=int(df.user_id.max()),
                              value=int(df.user_id.iloc[0]), step=1)
        ratings = model.ratings_for_user(int(uid))
        if ratings:
            hist = pd.DataFrame({"course": [model.items[i] for i in ratings], "your rating": list(ratings.values())})
            st.write(f"**History for user {int(uid)}**"); st.dataframe(hist, hide_index=True, width="stretch")
        else:
            st.info("No history for this user, so recommendations fall back to popularity.")
    else:
        c1, c2 = st.columns(2)
        liked = c1.multiselect("Courses you liked (4–5 ★)", list(model.items))
        disliked = c2.multiselect("Courses you didn't like (2 ★)", [i for i in model.items if i not in liked])
        idx = {n: i for i, n in enumerate(model.items)}
        ratings = {idx[c]: 5.0 for c in liked} | {idx[c]: 2.0 for c in disliked}

    recs = model.recommend(ratings, top_n=top_n, w=weights)
    st.subheader("Top recommendations")
    for n, r in recs.iterrows():
        with st.container(border=True):
            a, b = st.columns([3, 2])
            a.markdown(f"### {n+1}. {r.course}")
            a.caption(f"💡 {r.why}")
            b.metric("Hybrid score", f"{r.hybrid_score:.2f}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Avg rating", f"{r.avg_rating:.2f}"); m2.metric("Like rate", f"{r.like_rate:.0%}")
            m3.metric("Avg price", inr(r.avg_price * rate)); m4.metric("Avg duration", f"{r.avg_duration_h:.0f} h")
            with st.expander("Best matching offerings (course IDs / instructors)"):
                off = model.offerings(r.course, diff or None, max_price_inr / rate, cert)
                off = off.assign(course_price=(off.course_price * rate).round(0)).rename(columns={"course_price": "course_price (₹)"})
                st.dataframe(off, hide_index=True, width="stretch")
    st.subheader("Why these scores? (hybrid components)")
    st.bar_chart(recs.set_index("course")[["collaborative", "content", "popularity"]])
    recs_out = recs.assign(avg_price=(recs.avg_price * rate).round(0)).rename(columns={"avg_price": "avg_price_inr"})
    st.download_button("Download recommendations (CSV)", recs_out.to_csv(index=False), "recommendations.csv")

with tab2:
    info = model.course_info.copy()
    info["avg_price"] = (info["avg_price"] * rate).round(0)
    st.dataframe(info.rename(columns={"avg_price": "avg_price (₹)"}).round(3), width="stretch")
    st.bar_chart(model.course_info["like_rate"])

with tab3:
    st.markdown("""
**How the hybrid works**  
`score = w₁·z(SVD collaborative) + w₂·z(content similarity) + w₃·z(popularity)`

* **Collaborative** – truncated SVD on a user × course matrix (bias-adjusted); new learners are folded in from the courses they select.
* **Content-based** – similarity between course profiles (price, duration, feedback, difficulty mix, certification) to courses the learner liked.
* **Popularity** – how often a course is rated ≥ 4; also the cold-start fallback.

**Prices** are stored in US dollars and shown in Indian rupees (₹) at the rate set in the sidebar.

**Items** are `course_name` (20 courses) because `course_id` maps to many different names in this dataset.

⚠️ **Honest caveat:** in offline tests on this dataset, ratings were almost uncorrelated with every feature, so all models performed about as well as random/popularity.
The app is fully functional, but expect small differences between recommendations until you use real interaction data.
""")
