# ============================================================================
# NORTHWIND AIRWAYS - PASSENGER DISSATISFACTION & CUSTOMER-CARE TOOL (Q1 to Q5)
# Roll No. 18 | R mod 5 = 3 | Sample size 9,000 passengers
# ============================================================================
import os, io, json, warnings
import numpy as np
import pandas as pd
import joblib
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix, silhouette_score)

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Northwind Airways Care Tool", page_icon="✈️", layout="wide")
BASE = os.path.dirname(os.path.abspath(__file__))
ART_DIR = os.path.join(BASE, "artifacts")
CACHE_VERSION = "1"

# ----------------------------------------------------------------------------
# 1. PERSONAL SETTINGS (Roll No. 18)
# ----------------------------------------------------------------------------
ROLL_NO = 18
SAMPLE_SIZE = 9000
RANDOM_STATE = 18

TARGET = "Satisfaction"
UNHAPPY_LABEL = "Neutral or Dissatisfied"   # the value we want to predict
HAPPY_LABEL = "Satisfied"
ID_COL = "ID"
GENDER_COL = "Gender"                        # NOT a model input; used only to check fairness

# Five ratings used ONLY for K-Means grouping (R mod 5 = 3)
CLUSTER_FEATURES = [
    "In-flight Wifi Service",
    "Ease of Online Booking",
    "Online Boarding",
    "In-flight Entertainment",
    "Seat Comfort",
]

RATING_COLS = [
    "Departure and Arrival Time Convenience", "Ease of Online Booking", "Check-in Service",
    "Online Boarding", "Gate Location", "On-board Service", "Seat Comfort", "Leg Room Service",
    "Cleanliness", "Food and Drink", "In-flight Service", "In-flight Wifi Service",
    "In-flight Entertainment", "Baggage Handling",
]
NUMERIC_COLS = ["Age", "Flight Distance", "Departure Delay", "Arrival Delay"]
CATEGORY_VALUES = {
    "Customer Type": ["First-time", "Returning"],
    "Type of Travel": ["Business", "Personal"],
    "Class": ["Business", "Economy", "Economy Plus"],
}
CATEGORICAL_COLS = list(CATEGORY_VALUES.keys())

# Model inputs (Satisfaction = target, ID and Gender are NOT inputs)
MODEL_FEATURES = NUMERIC_COLS + CATEGORICAL_COLS + RATING_COLS

# Sensible limits used for cleaning and for checking typed / uploaded data
DELAY_CAP = 180            # ~99th percentile of delays in train.csv; longer delays are capped
LIMITS = {"Age": (1, 120), "Flight Distance": (1, 20000),
          "Departure Delay": (0, 5000), "Arrival Delay": (0, 5000)}
UNKNOWN_TOKENS = {"", "unknown", "na", "n/a", "nan", "none", "null", "-", "?", "not sure"}

# Calling-policy settings used by training and the app
CAPACITY_MAX_PCT = 40      # assumption: care team can phone at most 40% of passengers
MEDIUM_EXTRA_PCT = 20      # Medium band = the next 20% of passengers below the call list
COST_MISSED_UNHAPPY = 3    # assumption: relative cost units of missing an unhappy passenger
COST_WASTED_CALL = 1       # assumption: relative cost units of phoning a happy passenger


# ----------------------------------------------------------------------------
# 2. LOADING
# ----------------------------------------------------------------------------
def find_train_csv(base_dir=None):
    base_dir = base_dir or BASE
    for p in [os.path.join(base_dir, "data", "train.csv"), os.path.join(base_dir, "train.csv")]:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("train.csv not found. Put it in the 'data' folder of the project.")


def load_raw(path=None):
    df = pd.read_csv(path or find_train_csv())
    df.columns = [c.strip() for c in df.columns]
    return df


# ----------------------------------------------------------------------------
# 3. CLEANING (same rules for training data AND new passengers)
# ----------------------------------------------------------------------------
def clean_values(df):
    """Fix impossible / unknown values. Unknown becomes NaN (never a made-up number).
    - Rating 0 means 'not rated / not applicable' in train.csv. It is KEPT as code 0 (a real answer),
      because it behaves very differently from an unknown value (e.g. Wi-Fi 0 -> only 0.3% unhappy).
    - A blank / unknown rating stays NaN and is later filled with the typical (median) value.
    - Ratings outside 0-5, age outside 1-120, distance <= 0, negative delays -> NaN
    - Text spelling/spacing in the three category columns is standardised."""
    out = df.copy()
    for c in RATING_COLS:
        if c in out:
            v = pd.to_numeric(out[c], errors="coerce")
            out[c] = v.where(v.between(0, 5))
    for c, (lo, hi) in LIMITS.items():
        if c in out:
            v = pd.to_numeric(out[c], errors="coerce")
            out[c] = v.where(v.between(lo, hi))
    for c, allowed in CATEGORY_VALUES.items():
        if c in out:
            lookup = {a.lower(): a for a in allowed}
            out[c] = out[c].astype("object").map(
                lambda x: lookup.get(str(x).strip().lower(), np.nan) if pd.notna(x) else np.nan)
    return out


def clean_training_data(raw):
    """Rows-level cleaning for train.csv only: duplicates and rows with no target label."""
    df = raw.drop_duplicates().copy()
    df = df[df[TARGET].isin([UNHAPPY_LABEL, HAPPY_LABEL])].copy()
    df = clean_values(df)
    df["Dissatisfied"] = (df[TARGET] == UNHAPPY_LABEL).astype(int)
    return df.reset_index(drop=True)


def prepare_features(df):
    """Turn cleaned passengers into the exact model-input table (MODEL_FEATURES).
    - Missing Arrival Delay is filled with the Departure Delay (they are 0.97 correlated)
    - Delays are capped at DELAY_CAP minutes, then log1p-transformed (reduces outlier power)
    - Everything else stays as is; imputing/scaling/encoding happens inside the pipeline."""
    x = clean_values(df)
    for c in MODEL_FEATURES:
        if c not in x:
            x[c] = np.nan
    x["Arrival Delay"] = x["Arrival Delay"].fillna(x["Departure Delay"])
    for c in ["Departure Delay", "Arrival Delay"]:
        x[c] = np.log1p(x[c].clip(upper=DELAY_CAP))
    return x[MODEL_FEATURES].copy()


def make_preprocessor():
    """Imputation + scaling + one-hot encoding. Fitted on training passengers only."""
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    # 0 = 'not rated' is a real code the model can learn from; blank = unknown -> median value
    rat = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(categories=[CATEGORY_VALUES[c] for c in CATEGORICAL_COLS],
                                         handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, NUMERIC_COLS),
                              ("cat", cat, CATEGORICAL_COLS),
                              ("rat", rat, RATING_COLS)])


def cluster_matrix(df):
    """The five grouping ratings. For grouping only, 0 (not rated) is treated as unknown,
    so a 'not rated' answer is never averaged in as if it were a score of zero."""
    return clean_values(df)[CLUSTER_FEATURES].replace(0, np.nan)


# ----------------------------------------------------------------------------
# 4. FAIR, REPRESENTATIVE SAMPLE OF EXACTLY 9,000 PASSENGERS
# ----------------------------------------------------------------------------
def take_sample(df, n=SAMPLE_SIZE, seed=RANDOM_STATE):
    """Stratified random sample: keeps the same mix of Satisfaction x Class x Type of Travel
    as the full file, so no group is over- or under-represented."""
    n = min(n, len(df))
    strata = (df[TARGET].astype(str) + "|" + df["Class"].astype(str) + "|" + df["Type of Travel"].astype(str))
    sample, _ = train_test_split(df, train_size=n, stratify=strata, random_state=seed)
    return sample.sort_index().reset_index(drop=True)


def split_sample(sample, seed=RANDOM_STATE):
    """60% train / 20% validation (choose method + calling rule) / 20% final test (touched once)."""
    y = sample["Dissatisfied"]
    dev, test = train_test_split(sample, test_size=0.20, stratify=y, random_state=seed)
    train, val = train_test_split(dev, test_size=0.25, stratify=dev["Dissatisfied"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def build_sample(path=None):
    raw = load_raw(path)
    clean = clean_training_data(raw)
    return raw, clean, take_sample(clean)


# ----------------------------------------------------------------------------
# 5. VALIDATION OF TYPED / UPLOADED PASSENGERS (friendly messages, no tracebacks)
# ----------------------------------------------------------------------------
def _is_blank(series):
    return series.isna() | series.astype(str).str.strip().str.lower().isin(UNKNOWN_TOKENS)


def validate_passengers(raw_df):
    """Returns (clean_df, problems_df, fatal_messages).
    - fatal_messages: file-level problems (empty file, missing columns). Nothing is scored.
    - problems_df: one row per bad value (Row, Column, Value, Problem). These rows are skipped.
    - clean_df: valid passengers in MODEL_FEATURES form (ID kept if given), unknown = NaN."""
    fatal, problems = [], []
    empty = pd.DataFrame(columns=MODEL_FEATURES)
    try:
        if raw_df is None or len(raw_df) == 0:
            return empty, pd.DataFrame(), ["The file has no passenger rows. Please add at least one passenger."]
        df = raw_df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        # match column names ignoring upper/lower case
        lower_map = {c.lower(): c for c in MODEL_FEATURES + [ID_COL, GENDER_COL]}
        df = df.rename(columns={c: lower_map[c.lower()] for c in df.columns if c.lower() in lower_map})
        missing = [c for c in MODEL_FEATURES if c not in df.columns]
        if missing:
            return empty, pd.DataFrame(), [
                "These required columns are missing from your file: " + ", ".join(missing) +
                ". Please download the CSV template and use its column names."]
        if len(df) > 20000:
            return empty, pd.DataFrame(), ["The file is too large (over 20,000 passengers). Please upload a smaller file."]

        bad_rows = set()

        def flag(mask, col, text):
            for i in df.index[mask]:
                problems.append({"Row": int(i) + 2, "Column": col, "Value": str(df.at[i, col]), "Problem": text})
                bad_rows.add(i)

        for c in NUMERIC_COLS + RATING_COLS:
            blank = _is_blank(df[c])
            num = pd.to_numeric(df[c].where(~blank), errors="coerce")
            flag(~blank & num.isna(), c, "Must be a number (or left blank if unknown)")
            ok = ~blank & num.notna()
            if c in RATING_COLS:
                flag(ok & ~num.isin([0, 1, 2, 3, 4, 5]), c, "Rating must be a whole number from 1 to 5 (0 or blank = not rated)")
            else:
                lo, hi = LIMITS[c]
                if c in ("Departure Delay", "Arrival Delay"):
                    flag(ok & (num < 0), c, "Delay minutes cannot be negative")
                elif c == "Flight Distance":
                    flag(ok & (num <= 0), c, "Flight distance must be more than 0")
                elif c == "Age":
                    flag(ok & (num < lo), c, "Age must be at least 1")
                flag(ok & (num > hi), c, f"Value is unrealistically large (maximum allowed {hi})")
            df[c] = num

        for c, allowed in CATEGORY_VALUES.items():
            blank = _is_blank(df[c])
            lookup = {a.lower(): a for a in allowed}
            mapped = df[c].astype(str).str.strip().str.lower().map(lookup)
            flag(~blank & mapped.isna(), c, "Must be one of: " + ", ".join(allowed) + " (or blank if unknown)")
            df[c] = mapped.where(~blank)

        keep = [i for i in df.index if i not in bad_rows]
        cols = MODEL_FEATURES + ([ID_COL] if ID_COL in df.columns else [])
        clean = df.loc[keep, cols].copy()
        if len(clean) == 0:
            fatal.append("None of the rows could be used. Please fix the problems listed below and upload again.")
        return clean, pd.DataFrame(problems), fatal
    except Exception:
        return empty, pd.DataFrame(), ["Sorry, this file could not be read. Please upload a valid CSV file made from the template."]


def known_share(df):
    """Share of the 21 model inputs that are known for each passenger (0 to 1)."""
    return df[MODEL_FEATURES].notna().mean(axis=1)


def csv_template():
    """A one-row example showing every column the bulk upload needs."""
    row = {"ID": 1, "Gender": "Female", "Age": 35, "Customer Type": "Returning", "Type of Travel": "Business",
           "Class": "Business", "Flight Distance": 1200, "Departure Delay": 10, "Arrival Delay": 12}
    for c in RATING_COLS:
        row[c] = 4
    return pd.DataFrame([row])


# ============================================================================
# EXPERIENCE-GROUP NAMING, SCORING AND REASONS
# ============================================================================


FRIENDLY = {
    "Departure and Arrival Time Convenience": "departure/arrival time convenience",
    "Ease of Online Booking": "online booking", "Check-in Service": "check-in service",
    "Online Boarding": "online boarding", "Gate Location": "gate location",
    "On-board Service": "on-board service", "Seat Comfort": "seat comfort",
    "Leg Room Service": "leg room", "Cleanliness": "cleanliness", "Food and Drink": "food and drink",
    "In-flight Service": "in-flight service", "In-flight Wifi Service": "Wi-Fi",
    "In-flight Entertainment": "entertainment", "Baggage Handling": "baggage handling",
}
SHORT = {"In-flight Wifi Service": "Wi-Fi", "Ease of Online Booking": "Online booking",
         "Online Boarding": "Online boarding", "In-flight Entertainment": "Entertainment",
         "Seat Comfort": "Seat comfort"}
DIGITAL = {"In-flight Wifi Service", "Ease of Online Booking", "Online Boarding"}


# ---------------------------------------------------------------- experience groups
def name_clusters(means, k):
    """means: DataFrame (cluster x 5 ratings) of average ratings. Names come from the data:
    overall level of ratings + the weakest / strongest rating."""
    overall = means.mean(axis=1)
    info = {}
    for cid in means.index:
        row = means.loc[cid]
        weak, strong = row.idxmin(), row.idxmax()
        spread = row.max() - row.min()
        digital, cabin = row[list(DIGITAL)].mean(), row[[c for c in CLUSTER_FEATURES if c not in DIGITAL]].mean()
        if overall[cid] >= 3.9 and spread < 1.5:
            name, level = "Delighted Flyers", "high"
        elif overall[cid] <= 2.6 and spread < 1.5:
            name, level = "Disappointed Flyers", "low"
        elif digital + 0.6 < cabin:
            name, level = "Cabin-Happy, Digital-Frustrated", "mid"
        elif cabin + 0.6 < digital:
            name, level = "Digital-Happy, Cabin-Frustrated", "mid"
        else:
            name, level = ("Comfortable Mid-Rated Flyers" if overall[cid] >= 3.2 else "Lukewarm Flyers"), "mid"
        info[int(cid)] = {"name": name, "level": level, "weak_area": SHORT[weak], "strong_area": SHORT[strong]}
    # make duplicate names unique by adding the weakest area
    names = [v["name"] for v in info.values()]
    for cid, v in info.items():
        if names.count(v["name"]) > 1:
            v["name"] = f'{v["name"]} ({v["weak_area"]} weakest)'
    return info


def assign_groups(bundle, df):
    """Group id and name for each passenger. If 3+ of the 5 grouping ratings are unknown,
    we do NOT guess a group."""
    x = cluster_matrix(df)
    known = x.notna().sum(axis=1).values
    raw = bundle["cluster_pipe"].predict(x)
    ids = bundle["label_map"][raw]
    names = [bundle["cluster_info"][int(i)]["name"] if kn >= 3 else "Not assigned (too many ratings unknown)"
             for i, kn in zip(ids, known)]
    ids = np.where(known >= 3, ids, -1)
    return ids, names


# ---------------------------------------------------------------- risk
def risk_band(score, bundle):
    b = bundle["bands"]
    return np.where(score >= b["high_cut"], "High", np.where(score >= b["medium_cut"], "Medium", "Low"))


def suggest_action(group_id, band, bundle):
    if group_id < 0:
        if band == "High":
            return "Call first with open questions (service ratings are unknown, so ask what went wrong)."
        return "Send a short feedback request to collect the missing service ratings." if band == "Medium" \
            else "No call needed. Send a routine thank-you message."
    g = bundle["cluster_info"][int(group_id)]
    weak, level = g["weak_area"], g["level"]
    fix = ("offer help with online check-in/booking or a Wi-Fi voucher"
           if weak in ("Wi-Fi", "Online booking", "Online boarding")
           else "offer a seat/entertainment upgrade or miles on the next flight")
    if band == "High":
        if level == "high":
            return "Call within 24 hours with open questions: ratings look good, so check delays, trip type or other service."
        if level == "low":
            return f"Call within 24 hours: apologise, ask about {weak.lower()}, and {fix}."
        return f"Call within 24 hours: listen first, focus on {weak.lower()}, then {fix}."
    if band == "Medium":
        if level == "low":
            return f"Send a personal apology message about {weak.lower()} and invite them to reply."
        return f"Send a short email/SMS survey about {weak.lower()}; call only if there is spare capacity."
    return "No call needed. Send a routine thank-you message."


# ---------------------------------------------------------------- reasons
def _describe(feature, value_raw, bundle):
    if feature in RATING_COLS:
        if value_raw == 0:
            return f"{FRIENDLY[feature].capitalize()} not rated"
        return f"{FRIENDLY[feature].capitalize()} rated {int(value_raw)}/5"
    if feature in ("Departure Delay", "Arrival Delay"):
        m = int(round(np.expm1(value_raw)))
        return f"{feature.lower()} of {m} min" if m > 0 else f"No {feature.lower()}"
    if feature == "Age":
        return f"Age {int(value_raw)}"
    if feature == "Flight Distance":
        return f"Flight distance {int(value_raw)} miles"
    if feature == "Type of Travel":
        return f"{value_raw} trip"
    if feature == "Class":
        return f"Travelling in {value_raw} class"
    return f"{value_raw} passenger"


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def score_and_explain(bundle, X, top=3):
    """X = prepare_features(...) output. Returns scores (0-1) and top reasons.
    Reason method (simple 'what-if'): swap ONE detail for the typical passenger's value and see how
    much the risk changes (measured on the log-odds scale so very high or very low scores still show
    which detail matters most). Unknown details are never used as reasons."""
    model = bundle["model"]
    base = model.predict_proba(X)[:, 1]
    deltas = np.zeros((len(X), len(MODEL_FEATURES)))
    for j, f in enumerate(MODEL_FEATURES):
        Xm = X.copy()
        Xm[f] = bundle["typical"][f]
        deltas[:, j] = _logit(base) - _logit(model.predict_proba(Xm)[:, 1])
        deltas[X[f].isna().values, j] = 0.0
    reasons = []
    for i in range(len(X)):
        order = np.argsort(-np.abs(deltas[i]))[:top]
        out = []
        for j in order:
            f = MODEL_FEATURES[j]
            d = deltas[i, j]
            if abs(d) < 0.2:
                continue
            strength = "strongly " if abs(d) >= 1.5 else ("" if abs(d) >= 0.6 else "slightly ")
            out.append(f"{_describe(f, X.iloc[i][f], bundle)} ({strength}{'raises' if d > 0 else 'lowers'} risk)")
        if not out:
            out = ["No single detail stands out; this passenger looks close to a typical passenger."]
        reasons.append(out)
    return base, reasons


def score_passengers(bundle, clean_df, top=3):
    """Full result table for validated passengers (output of validate_passengers)."""
    X = prepare_features(clean_df)
    score, reasons = score_and_explain(bundle, X, top)
    gid, gname = assign_groups(bundle, clean_df)
    band = risk_band(score, bundle)
    res = pd.DataFrame(index=clean_df.index)
    if ID_COL in clean_df.columns:
        res[ID_COL] = clean_df[ID_COL].values
    res["Risk score (%)"] = np.round(score * 100, 1)
    res["Risk band"] = band
    res["Experience group"] = gname
    res["Suggested action"] = [suggest_action(g, b, bundle) for g, b in zip(gid, band)]
    res["Main reasons"] = [" | ".join(r) for r in reasons]
    share = known_share(clean_df).values
    res["Confidence"] = np.where(share >= 0.6, "OK", "Low - many details unknown")
    res["_reasons"] = reasons
    return res.sort_values("Risk score (%)", ascending=False)




# ============================================================================
# CHARTS
# ============================================================================
sns.set_theme(style="whitegrid")
RED, BLUE, GREY = "#d9534f", "#2b6cb0", "#9aa5b1"


def _label_bars(ax, fmt="{:.0f}%"):
    for p in ax.patches:
        h = p.get_height()
        if np.isfinite(h) and h > 0:
            ax.annotate(fmt.format(h), (p.get_x() + p.get_width() / 2, h), ha="center", va="bottom", fontsize=9)


def fig_unhappy_by_class_travel(df):
    t = (df.groupby(["Class", "Type of Travel"])["Dissatisfied"].mean().mul(100).reset_index())
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=t, x="Class", y="Dissatisfied", hue="Type of Travel", palette=[BLUE, RED], ax=ax)
    ax.set_ylabel("Unhappy passengers (%)"); ax.set_ylim(0, 105)
    ax.set_title("Who is unhappy? Class and purpose of trip")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.0f%%", fontsize=9)
    fig.tight_layout()
    return fig


def fig_unhappy_by_rating(df, cols=("Online Boarding", "In-flight Wifi Service", "In-flight Entertainment", "Seat Comfort")):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for c in cols:
        r = df[c].fillna(-1).astype(int)
        s = df.groupby(r)["Dissatisfied"].mean().mul(100)
        ax.plot(s.index, s.values, marker="o", label=c)
    ax.set_xticks(range(0, 6)); ax.set_xticklabels(["Not rated", "1", "2", "3", "4", "5"])
    ax.set_xlabel("Rating given by passenger"); ax.set_ylabel("Unhappy passengers (%)")
    ax.set_title("Unhappiness drops sharply at ratings of 4 and 5"); ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_unhappy_by_delay(df):
    d = df["Arrival Delay"].fillna(df["Departure Delay"])
    bins = pd.cut(d, [-1, 0, 15, 60, 10000], labels=["On time", "1-15 min", "16-60 min", "Over 60 min"])
    s = df.groupby(bins, observed=True)["Dissatisfied"].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(s.index.astype(str), s["mean"] * 100, color=BLUE)
    for i, (m, n) in enumerate(zip(s["mean"], s["size"])):
        ax.text(i, m * 100 + 1, f"{m*100:.0f}%\n(n={n})", ha="center", fontsize=9)
    ax.set_ylim(0, 105); ax.set_ylabel("Unhappy passengers (%)"); ax.set_title("Delays matter, but less than service ratings")
    fig.tight_layout()
    return fig


def fig_unhappy_by_customer_age(df):
    a = pd.cut(df["Age"], [0, 24, 44, 64, 120], labels=["Under 25", "25-44", "45-64", "65+"])
    s = df.groupby(a, observed=True)["Dissatisfied"].mean().mul(100)
    c = df.groupby("Customer Type")["Dissatisfied"].mean().mul(100)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    axes[0].bar(s.index.astype(str), s.values, color=BLUE); axes[0].set_title("By age group")
    axes[1].bar(c.index.astype(str), c.values, color=RED); axes[1].set_title("First-time vs returning")
    for ax in axes:
        ax.set_ylim(0, 100); ax.set_ylabel("Unhappy (%)")
        _label_bars(ax)
    fig.tight_layout()
    return fig


def fig_groups(profile):
    p = profile.sort_values("Unhappy (%)")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(p["Group name"], p["Unhappy (%)"], color=RED)
    for i, (v, n) in enumerate(zip(p["Unhappy (%)"], p["Passengers"])):
        ax.text(v + 1, i, f"{v:.0f}%  (n={n})", va="center", fontsize=9)
    ax.set_xlim(0, 115); ax.set_xlabel("Unhappy passengers (%)"); ax.set_title("Unhappiness in each experience group")
    fig.tight_layout()
    return fig


def fig_gains(curve, marks=(10, 20, 30, 40), recommended=None):
    """curve: DataFrame with 'contact_pct' and 'reached_pct'."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(curve["contact_pct"], curve["reached_pct"], color=RED, lw=2.5, label="Call in model's ranked order")
    ax.plot([0, 100], [0, 100], color=GREY, ls="--", label="Call at random")
    for m in marks:
        y = float(np.interp(m, curve["contact_pct"], curve["reached_pct"]))
        ax.scatter([m], [y], color=RED, zorder=3); ax.annotate(f"{y:.0f}%", (m, y), textcoords="offset points", xytext=(4, -14), fontsize=9)
    if recommended is not None:
        ax.axvline(recommended, color=BLUE, ls=":", label=f"Recommended limit ({recommended:.0f}%)")
    ax.set_xlabel("Passengers phoned (% of all passengers)"); ax.set_ylabel("Unhappy passengers reached (%)")
    ax.set_title("Phoning in ranked order vs random"); ax.legend(fontsize=8); ax.set_xlim(0, 100); ax.set_ylim(0, 102)
    fig.tight_layout()
    return fig


def fig_k_selection(ktab):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].plot(ktab["k"], ktab["inertia"], marker="o", color=BLUE); axes[0].set_title("Elbow (lower = tighter groups)")
    axes[1].plot(ktab["k"], ktab["silhouette"], marker="o", color=RED); axes[1].set_title("Silhouette (higher = clearer groups)")
    for ax in axes: ax.set_xlabel("Number of groups (k)")
    fig.tight_layout()
    return fig


def fig_overfit(tab, title):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(tab["Setting"].astype(str), tab["Train AUC"], marker="o", label="Training passengers", color=BLUE)
    ax.plot(tab["Setting"].astype(str), tab["Validation AUC"], marker="o", label="Unseen passengers", color=RED)
    ax.set_xlabel("Tree depth"); ax.set_ylabel("ROC AUC"); ax.set_title(title); ax.legend()
    fig.tight_layout()
    return fig


def fig_fairness(tab):
    t = tab.copy(); t["label"] = t["Group"] + ": " + t["Value"].astype(str)
    fig, ax = plt.subplots(figsize=(7, max(3.5, 0.32 * len(t))))
    ax.barh(t["label"], t["Unhappy reached (recall %)"], color=BLUE)
    ax.axvline(t["Overall recall %"].iloc[0], color=RED, ls="--", label="Overall")
    ax.set_xlabel("Unhappy passengers on the call list (%)"); ax.legend(); ax.invert_yaxis()
    fig.tight_layout()
    return fig


# ============================================================================
# TRAINING PIPELINE (Q2-Q4) - runs once, then cached on disk
# ============================================================================

def run_analysis():
    """Q2-Q4 in one function: audit, sample, methods, groups, calling limit, fairness. Returns everything the pages need."""
    TABLES = {}
    SEED = RANDOM_STATE
    def save_fig(fig, name): plt.close(fig)
    def save_csv(df, name): TABLES[name] = df.copy()
    def show(title, df): pass
    raw = load_raw()
    n_raw = len(raw)
    audit = []
    audit.append(["Exact duplicate rows", "all", int(raw.duplicated().sum()), "Drop duplicates", "Same passenger would be counted twice"])
    audit.append(["Duplicate passenger IDs", "ID", int(raw[ID_COL].duplicated().sum()), "None needed", "Each ID is unique"])
    miss = raw.isna().sum()
    for c in miss[miss > 0].index:
        audit.append(["Missing values", c, int(miss[c]), "Fill with Departure Delay (corr = %.2f); flag stays visible" % raw[["Departure Delay", c]].corr().iloc[0, 1],
                      "Dropping rows would waste passengers; departure and arrival delay move together"])
    for c in RATING_COLS:
        z = int((raw[c] == 0).sum())
        if z:
            audit.append(["Rating = 0 (means 'not rated', not 'terrible')", c, z, "Keep as code 0 'not rated'; leave out of averages; unknown (blank) is kept separate",
                          "Treating 0 as a real score would make the average rating wrong"])
    for c in ["Departure Delay", "Arrival Delay"]:
        over = int((raw[c] > DELAY_CAP).sum())
        audit.append([f"Extreme delay (> {DELAY_CAP} min, max {int(raw[c].max())})", c, over, f"Cap at {DELAY_CAP} then log1p",
                      "A few very long delays should not dominate the model"])
    audit.append(["Impossible values (age outside 1-120, distance <= 0, negative delay, rating outside 0-5)", "Age/Distance/Delays/Ratings",
                  int(((raw.Age < 1) | (raw.Age > 120) | (raw["Flight Distance"] <= 0) | (raw["Departure Delay"] < 0) | (raw["Arrival Delay"] < 0)).sum()),
                  "Set to unknown if ever found", "None found in train.csv, but the same rule protects the app"])
    audit_df = pd.DataFrame(audit, columns=["Problem", "Column", "Rows affected", "Action taken", "Reason"])
    save_csv(audit_df, "q2_audit.csv"); show("Q2(a) AUDIT", audit_df[["Problem", "Column", "Rows affected"]])

    # misleading-but-normal-looking: Wi-Fi 0 and unhappiness
    tmp = raw.copy(); tmp["U"] = (tmp[TARGET] == UNHAPPY_LABEL).astype(int)
    mis = pd.DataFrame({
        "Wi-Fi rating": ["0 (not rated)", "1-3", "4", "5"],
        "Passengers": [int((tmp["In-flight Wifi Service"] == 0).sum()), int(tmp["In-flight Wifi Service"].between(1, 3).sum()),
                       int((tmp["In-flight Wifi Service"] == 4).sum()), int((tmp["In-flight Wifi Service"] == 5).sum())],
        "Unhappy (%)": [tmp.loc[tmp["In-flight Wifi Service"] == 0, "U"].mean() * 100, tmp.loc[tmp["In-flight Wifi Service"].between(1, 3), "U"].mean() * 100,
                        tmp.loc[tmp["In-flight Wifi Service"] == 4, "U"].mean() * 100, tmp.loc[tmp["In-flight Wifi Service"] == 5, "U"].mean() * 100]}).round(1)
    save_csv(mis, "q2_misleading_wifi_zero.csv"); show("Misleading pattern: Wi-Fi rating 0", mis)

    # before / after for the biggest fixes
    ba = pd.DataFrame([
        ["Wi-Fi: average rating", raw["In-flight Wifi Service"].mean(), raw["In-flight Wifi Service"].replace(0, np.nan).mean()],
        ["Online booking: average rating", raw["Ease of Online Booking"].mean(), raw["Ease of Online Booking"].replace(0, np.nan).mean()],
        ["Arrival delay: average minutes", raw["Arrival Delay"].mean(), raw["Arrival Delay"].fillna(raw["Departure Delay"]).clip(upper=DELAY_CAP).mean()],
        ["Arrival delay: rows with a value", raw["Arrival Delay"].notna().sum(), raw["Arrival Delay"].fillna(raw["Departure Delay"]).notna().sum()],
        ["Departure delay: largest value", raw["Departure Delay"].max(), min(raw["Departure Delay"].max(), DELAY_CAP)],
    ], columns=["Measure", "Before cleaning", "After cleaning"]).round(2)
    save_csv(ba, "q2_before_after.csv"); show("Before / after cleaning", ba)

    # =============================================================================
    # Q2(b) CLEAN + FAIR 9,000 SAMPLE
    # =============================================================================
    clean = clean_training_data(raw)
    sample = take_sample(clean)
    assert len(sample) == SAMPLE_SIZE, "Sample must contain exactly 9,000 passengers"
    fair_rows = []
    for col in [TARGET, "Class", "Type of Travel", "Customer Type", GENDER_COL]:
        a = clean[col].value_counts(normalize=True).mul(100); b = sample[col].value_counts(normalize=True).mul(100)
        for v in a.index:
            fair_rows.append([col, v, round(a[v], 2), round(b.get(v, 0), 2), round(b.get(v, 0) - a[v], 2)])
    for col in ["Age", "Flight Distance", "Arrival Delay"]:
        fair_rows.append([col + " (average)", "", round(clean[col].mean(), 2), round(sample[col].mean(), 2), round(sample[col].mean() - clean[col].mean(), 2)])
    fair = pd.DataFrame(fair_rows, columns=["Column", "Value", "Full file (%)", "Sample of 9,000 (%)", "Difference"])
    save_csv(fair, "q2_sample_fairness.csv"); show("Sample vs full file", fair)

    # =============================================================================
    # Split: 60% train / 20% validation / 20% final test (test used only at the very end)
    # =============================================================================
    train, val, test = split_sample(sample)
    Xtr, Xva, Xte = (prepare_features(d) for d in (train, val, test))
    ytr, yva, yte = train["Dissatisfied"].values, val["Dissatisfied"].values, test["Dissatisfied"].values
    print(f"\nSplit sizes: train={len(train)}, validation={len(val)}, test={len(test)}")


    def pipe(clf):
        return Pipeline([("prep", make_preprocessor()), ("clf", clf)])


    def top_reached(y, s, pct):
        k = int(round(len(y) * pct / 100)); idx = np.argsort(-s, kind="stable")[:k]
        return y[idx].sum() / y.sum() * 100


    # ---- Method 1: simple step-by-step points rule an agent can follow ----
    RULES = [("Trip is for Personal reasons", 2, lambda d: d["Type of Travel"].eq("Personal")),
             ("Class is Economy or Economy Plus", 1, lambda d: d["Class"].isin(["Economy", "Economy Plus"])),
             ("First-time customer", 1, lambda d: d["Customer Type"].eq("First-time")),
             ("Online boarding rated 1-3", 1, lambda d: d["Online Boarding"].between(1, 3)),
             ("Entertainment rated 1-3", 1, lambda d: d["In-flight Entertainment"].between(1, 3)),
             ("Seat comfort rated 1-3", 1, lambda d: d["Seat Comfort"].between(1, 3)),
             ("Wi-Fi rated 1-3", 1, lambda d: d["In-flight Wifi Service"].between(1, 3)),
             ("Leg room rated 1-3", 1, lambda d: d["Leg Room Service"].between(1, 3))]


    def rule_points(df):
        return sum(pts * f(df).astype(int) for _, pts, f in RULES).values


    pts_tr = rule_points(Xtr)
    rate_by_points = pd.Series(ytr).groupby(pts_tr).mean()          # learned on training passengers only
    rule_prob = lambda df: rate_by_points.reindex(rule_points(df)).fillna(rate_by_points.mean()).values
    save_csv(pd.DataFrame({"Points": rate_by_points.index, "Unhappy rate in training (%)": (rate_by_points.values * 100).round(1),
                  "Passengers": pd.Series(pts_tr).value_counts().sort_index().reindex(rate_by_points.index).values}), "q3_rule_points_table.csv")
    save_csv(pd.DataFrame([[n, p] for n, p, _ in RULES], columns=["Rule (add the points if true)", "Points"]), "q3_rule_list.csv")

    # ---- Methods 2-4 with settings ----
    candidates = {
        "Baseline (no passenger information)": ("prior", DummyClassifier(strategy="prior")),
        "Logistic Regression (C=1)": ("C=1", LogisticRegression(max_iter=2000)),
        "Random Forest (depth 10)": ("depth=10", RandomForestClassifier(n_estimators=250, max_depth=10, min_samples_leaf=3, random_state=SEED, n_jobs=-1)),
        "Gradient Boosting": ("default", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=SEED)),
    }


    def metrics(y, s, thr=0.5):
        pred = (s >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        auc = roc_auc_score(y, s) if np.ptp(s) > 0 else 0.5
        return {"ROC AUC": auc, "PR AUC": average_precision_score(y, s), "Unhappy reached in top 40% (%)": top_reached(y, s, 40) if np.ptp(s) > 0 else 40.0,
                "Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0), "Recall": recall_score(y, pred, zero_division=0),
                "F1": f1_score(y, pred, zero_division=0), "TN": tn, "FP": fp, "FN": fn, "TP": tp}


    rows, fitted, val_scores = [], {}, {}
    rows.append({"Method": "Simple points rule (8 rules)", "Setting": "fixed list", **metrics(yva, rule_prob(Xva))})
    val_scores["Simple points rule (8 rules)"] = rule_prob(Xva)
    for name, (setting, clf) in candidates.items():
        m = pipe(clf).fit(Xtr, ytr); fitted[name] = m
        s = m.predict_proba(Xva)[:, 1]; val_scores[name] = s
        rows.append({"Method": name, "Setting": setting, **metrics(yva, s)})
    compare = pd.DataFrame(rows).round(4)
    save_csv(compare, "q3_method_comparison_validation.csv"); show("Q3(a) METHODS ON UNSEEN VALIDATION PASSENGERS", compare[["Method", "ROC AUC", "PR AUC", "Unhappy reached in top 40% (%)", "Accuracy", "Precision", "Recall", "F1"]])
    show("Confusion matrices (validation, threshold 0.5)", compare[["Method", "TN", "FP", "FN", "TP"]])

    # ---- settings + overfitting evidence ----
    over_rows = []
    for d in [1, 2, 3, 5, 8, 12, 20, None]:
        m = pipe(DecisionTreeClassifier(max_depth=d, random_state=SEED)).fit(Xtr, ytr)
        over_rows.append(["Decision Tree", "None" if d is None else d, roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1]), roc_auc_score(yva, m.predict_proba(Xva)[:, 1])])
    for d in [2, 4, 6, 10, 16, None]:
        m = pipe(RandomForestClassifier(n_estimators=150, max_depth=d, min_samples_leaf=1, random_state=SEED, n_jobs=-1)).fit(Xtr, ytr)
        over_rows.append(["Random Forest", "None" if d is None else d, roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1]), roc_auc_score(yva, m.predict_proba(Xva)[:, 1])])
    for c in [0.001, 0.01, 0.1, 1, 10, 100]:
        m = pipe(LogisticRegression(C=c, max_iter=3000)).fit(Xtr, ytr)
        over_rows.append(["Logistic Regression (C)", c, roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1]), roc_auc_score(yva, m.predict_proba(Xva)[:, 1])])
    over = pd.DataFrame(over_rows, columns=["Model", "Setting", "Train AUC", "Validation AUC"]); over["Gap"] = over["Train AUC"] - over["Validation AUC"]
    over = over.round(4); save_csv(over, "q3_settings_and_overfitting.csv"); show("Settings and overfitting", over)
    dt = over[over.Model == "Decision Tree"]
    save_fig(fig_overfit(dt.rename(columns={"Setting": "Setting"}), "Decision tree: deeper = memorises training passengers"), "q3_overfitting_tree.png")

    # ---- choose best by validation (ROC AUC), tie-break simplicity ----
    real = compare[~compare.Method.str.startswith("Baseline") & ~compare.Method.str.startswith("Simple")].sort_values("ROC AUC", ascending=False)
    best_name = real.iloc[0]["Method"]
    print("\nBest method by validation AUC:", best_name)
    best_model = fitted[best_name]
    best_val = val_scores[best_name]
    best_test = best_model.predict_proba(Xte)[:, 1]

    # =============================================================================
    # Q3(b) PASSENGER EXPERIENCE GROUPS (K-Means, five ratings only, target never used)
    # =============================================================================
    cl_in = cluster_matrix(sample)
    def cl_pipe(k):
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("km", KMeans(n_clusters=k, n_init=20, random_state=SEED))])
    ktab = []
    for k in range(2, 9):
        p_ = cl_pipe(k).fit(cl_in); Z = p_[:-1].transform(cl_in); lab = p_.predict(cl_in)
        ktab.append([k, p_["km"].inertia_, silhouette_score(Z, lab, sample_size=5000, random_state=SEED), np.bincount(lab).min()])
    ktab = pd.DataFrame(ktab, columns=["k", "inertia", "silhouette", "smallest group size"]).round(4)
    save_csv(ktab, "q3_k_selection.csv"); show("Choosing k", ktab); save_fig(fig_k_selection(ktab), "q3_k_selection.png")
    usable = ktab[(ktab.k >= 3) & (ktab.k <= 6) & (ktab["smallest group size"] >= 0.05 * len(sample))]
    K = int(usable.sort_values("silhouette", ascending=False).iloc[0]["k"])
    print("Chosen k =", K, "(best silhouette among 3-6 groups where every group has at least 5% of passengers)")
    cp = cl_pipe(K).fit(cl_in)
    raw_lab = cp.predict(cl_in)
    means_raw = cl_in.reset_index(drop=True).groupby(raw_lab).mean()
    order = means_raw.mean(axis=1).sort_values().index.tolist()          # group 0 = lowest ratings
    label_map = np.zeros(K, dtype=int)
    for new, old in enumerate(order): label_map[old] = new
    sample["Group id"] = label_map[raw_lab]
    means = cluster_matrix(sample).groupby(sample["Group id"]).mean()
    cinfo = name_clusters(means, K)
    sample["Group name"] = sample["Group id"].map(lambda i: cinfo[i]["name"])
    prof = []
    for gid in range(K):
        d = sample[sample["Group id"] == gid]
        prof.append({"Group id": gid, "Group name": cinfo[gid]["name"], "Passengers": len(d),
                     **{SHORT[c]: round(d[c].replace(0, np.nan).mean(), 2) for c in CLUSTER_FEATURES},
                     "Unhappy (%)": round(d["Dissatisfied"].mean() * 100, 1),
                     "Usual class": f'{d["Class"].mode()[0]} ({d["Class"].value_counts(normalize=True).iloc[0]*100:.0f}%)',
                     "Usual trip": f'{d["Type of Travel"].mode()[0]} ({d["Type of Travel"].value_counts(normalize=True).iloc[0]*100:.0f}%)'})
        cinfo[gid].update({"size": len(d), "unhappy_pct": round(d["Dissatisfied"].mean() * 100, 1)})
    prof = pd.DataFrame(prof); save_csv(prof, "q3_group_profile.csv"); show("Q3(b) GROUPS", prof)
    save_fig(fig_groups(prof), "q3_groups_unhappy.png")
    print("Not-rated (0) counts inside the five grouping ratings:", {c: int((sample[c] == 0).sum()) for c in CLUSTER_FEATURES})

    # Q3(c) ranking vs groups: average model risk score (all sample, out-of-sample for test only) -> use validation+test
    vt = pd.concat([val, test]).reset_index(drop=True)
    vt_scores = np.concatenate([best_val, best_test])
    vt["score"] = vt_scores
    gid_vt, _ = assign_groups({"cluster_pipe": cp, "label_map": label_map, "cluster_info": cinfo}, vt)
    vt["Group name"] = [cinfo[g]["name"] if g >= 0 else "n/a" for g in gid_vt]
    agree = vt.groupby("Group name").agg(Passengers=("score", "size"), Avg_model_risk_pct=("score", lambda s: round(s.mean() * 100, 1)),
                                         Actually_unhappy_pct=("Dissatisfied", lambda s: round(s.mean() * 100, 1))).reset_index()
    save_csv(agree, "q3_ranking_vs_groups.csv"); show("Q3(c) Model risk vs experience groups (validation+test passengers)", agree)

    # =============================================================================
    # Q4(a) RANKING BENEFIT on the untouched test set
    # =============================================================================
    pcts = np.arange(0, 101, 1)
    curve_test = pd.DataFrame({"contact_pct": pcts, "reached_pct": [top_reached(yte, best_test, p) if p > 0 else 0 for p in pcts]})
    rows = []
    for p in [10, 20, 30, 40]:
        k = int(round(len(yte) * p / 100)); idx = np.argsort(-best_test, kind="stable")[:k]
        rows.append({"Phoned (% of passengers)": p, "Passengers phoned": k, "Unhappy reached (ranked order, %)": round(y := yte[idx].sum() / yte.sum() * 100, 1),
                     "Unhappy reached (random, expected %)": p, "Precision of calls (%)": round(yte[idx].mean() * 100, 1), "Times better than random": round(y / p, 2)})
    gain = pd.DataFrame(rows); save_csv(gain, "q4_ranking_benefit_test.csv"); show("Q4(a) RANKING BENEFIT (test set)", gain)

    # =============================================================================
    # Q4(b) CALLING LIMIT - chosen on VALIDATION only, then reported once on TEST
    # =============================================================================
    def cost_table(y, s, limits):
        rows = []
        for p in limits:
            k = int(round(len(y) * p / 100)); idx = np.argsort(-s, kind="stable")[:k]
            tp = int(y[idx].sum()); fp = k - tp; fn = int(y.sum() - tp)
            rows.append({"Phone %": p, "Phoned": k, "Unhappy reached": tp, "Happy phoned (wasted)": fp, "Unhappy missed": fn,
                         "Reached (%)": round(tp / y.sum() * 100, 1), "Precision (%)": round(tp / max(k, 1) * 100, 1),
                         "Relative cost": COST_MISSED_UNHAPPY * fn + COST_WASTED_CALL * fp})
        return pd.DataFrame(rows)

    limits = list(range(5, CAPACITY_MAX_PCT + 1, 5))
    val_cost = cost_table(yva, best_val, limits); save_csv(val_cost, "q4_contact_limit_validation.csv"); show("Q4(b) contact limit on VALIDATION", val_cost)
    CONTACT_PCT = int(val_cost.sort_values(["Relative cost", "Phone %"]).iloc[0]["Phone %"])
    print(f"\nChosen calling limit = {CONTACT_PCT}% = {CONTACT_PCT*10} per 1,000 passengers (lowest validation cost within the {CAPACITY_MAX_PCT}% capacity)")
    full_val_cost = cost_table(yva, best_val, [10, 20, 30, 40, 50, 56, 60, 70])
    show("Cost beyond the capacity limit (validation, for information)", full_val_cost)

    test_row = cost_table(yte, best_test, [CONTACT_PCT]); save_csv(test_row, "q4_final_test_result.csv"); show("Q4(b) FINAL TEST RESULT (touched once)", test_row)
    r = test_row.iloc[0]; per1000 = 1000 / len(yte)
    final_1000 = pd.DataFrame([{"Per 1,000 passengers": "Passengers phoned", "Value": round(r["Phoned"] * per1000)},
                               {"Per 1,000 passengers": "Unhappy passengers reached", "Value": round(r["Unhappy reached"] * per1000)},
                               {"Per 1,000 passengers": "Happy passengers phoned (wasted calls)", "Value": round(r["Happy phoned (wasted)"] * per1000)},
                               {"Per 1,000 passengers": "Unhappy passengers missed", "Value": round(r["Unhappy missed"] * per1000)},
                               {"Per 1,000 passengers": "Total unhappy passengers", "Value": round(yte.sum() * per1000)}])
    save_csv(final_1000, "q4_final_per_1000.csv"); show("Per 1,000", final_1000)

    # bands: High = call list, Medium = next 20%, Low = the rest (cutoffs from VALIDATION scores)
    high_cut = float(np.quantile(best_val, 1 - CONTACT_PCT / 100)); med_cut = float(np.quantile(best_val, 1 - (CONTACT_PCT + MEDIUM_EXTRA_PCT) / 100))
    bands = {"high_cut": high_cut, "medium_cut": med_cut, "contact_pct": CONTACT_PCT, "medium_pct": MEDIUM_EXTRA_PCT}
    tb = pd.DataFrame({"Risk band": risk_band(best_test, {"bands": bands}), "Unhappy": yte})
    band_tab = tb.groupby("Risk band").agg(Passengers=("Unhappy", "size"), Unhappy_pct=("Unhappy", lambda s: round(s.mean() * 100, 1))).reindex(["High", "Medium", "Low"]).reset_index()
    save_csv(band_tab, "q4_risk_bands_test.csv"); show("Risk bands on TEST set", band_tab)

    # slider curve: per 1,000 passengers, on TEST
    curve = []
    for per1000_ in range(0, 1001, 10):
        k = int(round(len(yte) * per1000_ / 1000)); idx = np.argsort(-best_test, kind="stable")[:k]
        tp = int(yte[idx].sum()) if k else 0
        curve.append({"per_1000": per1000_, "reached_pct": round(tp / yte.sum() * 100, 1), "precision_pct": round(tp / k * 100, 1) if k else np.nan,
                      "wasted_calls_per_1000": round((k - tp) * per1000), "missed_per_1000": round((yte.sum() - tp) * per1000)})
    curve = pd.DataFrame(curve); save_csv(curve, "q4_contact_curve_test.csv")
    save_fig(fig_gains(curve_test, recommended=CONTACT_PCT), "q4_gains_chart.png")

    # =============================================================================
    # Q4(c) FAIRNESS AND TRUST (test set, call-list rule)
    # =============================================================================
    test2 = test.copy(); test2["called"] = (best_test >= high_cut).astype(int); test2["y"] = yte
    test2["Age group"] = pd.cut(test2["Age"], [0, 24, 44, 64, 120], labels=["Under 25", "25-44", "45-64", "65+"]).astype(str)
    test2["Some grouping rating not rated"] = np.where((test2[CLUSTER_FEATURES] == 0).any(axis=1), "Yes", "No")
    test2["Wi-Fi not rated"] = np.where(test2["In-flight Wifi Service"] == 0, "Yes", "No")
    overall_recall = test2.loc[test2.y == 1, "called"].mean() * 100
    fr = []
    for g in [GENDER_COL, "Age group", "Class", "Type of Travel", "Customer Type", "Some grouping rating not rated", "Wi-Fi not rated"]:
        for v, d in test2.groupby(g):
            pos = d[d.y == 1]; called = d[d.called == 1]
            fr.append({"Group": g, "Value": v, "Passengers": len(d), "Unhappy in group": len(pos),
                       "Called (%)": round(d.called.mean() * 100, 1),
                       "Unhappy reached (recall %)": round(pos.called.mean() * 100, 1) if len(pos) else np.nan,
                       "Precision of calls (%)": round(called.y.mean() * 100, 1) if len(called) else np.nan,
                       "Overall recall %": round(overall_recall, 1)})
    fair_tab = pd.DataFrame(fr);  save_csv(fair_tab, "q4_fairness_test.csv"); show("Q4(c) FAIRNESS (test set)", fair_tab)
    save_fig(fig_fairness(fair_tab), "q4_fairness_chart.png")


    # ---- everything the app needs ----
    typical = {}
    for c in MODEL_FEATURES:
        typical[c] = Xtr[c].mode()[0] if c in CATEGORICAL_COLS else float(Xtr[c].replace(0, np.nan).median() if c in RATING_COLS else Xtr[c].median())
    bundle = {"model": best_model, "model_name": best_name, "cluster_pipe": cp, "label_map": label_map, "cluster_info": cinfo,
              "bands": bands, "typical": typical}
    summary = {"roll_no": ROLL_NO, "sample_size": len(sample), "raw_rows": int(n_raw), "best_method": best_name, "k": K,
               "contact_pct": CONTACT_PCT, "capacity_max_pct": CAPACITY_MAX_PCT, "cost_missed": COST_MISSED_UNHAPPY, "cost_wasted": COST_WASTED_CALL,
               "unhappy_rate_sample_pct": round(float(sample["Dissatisfied"].mean() * 100), 1),
               "validation_metrics": compare[compare.Method == best_name].iloc[0].to_dict(),
               "test_metrics_at_0_5": {k_: (float(v) if not isinstance(v, str) else v) for k_, v in metrics(yte, best_test).items()},
               "n_train": len(train), "n_val": len(val), "n_test": len(test)}
    return {"tables": TABLES, "bundle": bundle, "summary": summary, "sample": sample, "version": CACHE_VERSION, "sklearn": sklearn.__version__}


# ============================================================================
# LOADING (cached) AND STREAMLIT PAGES
# ============================================================================
CACHE_FILE = os.path.join(ART_DIR, "northwind_results.joblib")
BAND_COLOR = {"High": "#d9534f", "Medium": "#f0ad4e", "Low": "#5cb85c"}
FRIENDLY_ERROR = "Sorry, something went wrong while handling this request. Please check your entries and try again."


@st.cache_resource(show_spinner=False)
def get_results():
    """Load the saved results if they exist and match this scikit-learn version, otherwise train and save."""
    try:
        if os.path.exists(CACHE_FILE):
            r = joblib.load(CACHE_FILE)
            if r.get("version") == CACHE_VERSION and r.get("sklearn") == sklearn.__version__:
                return r
    except Exception:
        pass
    r = run_analysis()
    try:
        os.makedirs(ART_DIR, exist_ok=True)
        joblib.dump(r, CACHE_FILE)
        joblib.dump(r["bundle"], os.path.join(ART_DIR, "northwind_model.joblib"))   # the trained model on its own
        with open(os.path.join(ART_DIR, "summary.json"), "w") as f:
            json.dump(r["summary"], f, indent=2, default=lambda o: float(o) if hasattr(o, "__float__") else str(o))
        r["sample"].to_csv(os.path.join(ART_DIR, "sample_9000.csv"), index=False)
    except Exception:
        pass
    return r


@st.cache_data(show_spinner=False)
def get_raw():
    return load_raw()


def get_table(name):
    return get_results()["tables"].get(name)


def get_sample():
    return get_results()["sample"]


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def band_badge(band):
    st.markdown(f"<div style='display:inline-block;padding:6px 18px;border-radius:20px;background:{BAND_COLOR[band]};"
                f"color:white;font-weight:700;font-size:1.2rem'>{band} risk</div>", unsafe_allow_html=True)


def show_problems(problems, limit=30):
    st.error("Some values need fixing before we can use them. Nothing was guessed or changed.")
    st.dataframe(problems.head(limit))
    if len(problems) > limit:
        st.caption(f"Showing the first {limit} of {len(problems)} problems.")


# ------------------------------------------------------------------ pages
def page_home(bundle, summ):
    st.title("✈️ Northwind Airways - Customer-Care Priority Tool")
    st.write("This tool helps the Customer Care Team decide **which passengers to phone first** after a flight. "
             "It gives each passenger a **risk score** (how likely they are to be *Neutral or Dissatisfied*), a **risk band** "
             "(High / Medium / Low), an **experience group** and a **suggested action**.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Passengers in the study sample", f"{summ['sample_size']:,}")
    c2.metric("Recommended calls per 1,000 passengers", summ["contact_pct"] * 10)
    c3.metric("Accuracy of ranking on unseen test passengers (ROC AUC)", f"{summ['test_metrics_at_0_5']['ROC AUC']:.3f}")
    st.subheader("How to use it")
    st.markdown("- **Single Passenger**: type one passenger's details. Anything unknown can be left blank.\n"
                "- **Bulk Upload**: upload a CSV of many passengers and download the ranked call list.\n"
                "- **Insights**: charts showing who tends to be unhappy.\n"
                "- **Calling Limit**: see what happens if you phone more or fewer passengers.\n"
                "- **Model Trust**: when to be careful with the scores.")
    st.warning("Use this tool **after the flight**. It uses the passenger's service ratings and delays, which only exist once the trip is over. "
               "It is a ranking aid: a person should always decide who to call.")


def single_form():
    st.caption("Leave a box empty if the detail is unknown. For service ratings: 1 (poor) to 5 (excellent); "
               "type 0 if the passenger was **not rated / did not use** the service.")
    with st.form("single"):
        a, b, c = st.columns(3)
        age = a.text_input("Age (years)", placeholder="e.g. 35")
        dist = b.text_input("Flight distance (miles)", placeholder="e.g. 1200")
        ctype = c.selectbox("Customer type", ["Unknown", *CATEGORY_VALUES["Customer Type"]])
        a, b, c = st.columns(3)
        trip = a.selectbox("Type of travel", ["Unknown", *CATEGORY_VALUES["Type of Travel"]])
        cls = b.selectbox("Class", ["Unknown", *CATEGORY_VALUES["Class"]])
        gender = c.selectbox("Gender (not used by the model)", ["Unknown", "Female", "Male"])
        a, b = st.columns(2)
        dep = a.text_input("Departure delay (minutes)", placeholder="0 if on time")
        arr = b.text_input("Arrival delay (minutes)", placeholder="0 if on time")
        st.markdown("**Service ratings** (1-5, 0 = not rated, empty = unknown)")
        ratings = {}
        cols = st.columns(4)
        for i, r in enumerate(RATING_COLS):
            ratings[r] = cols[i % 4].text_input(r, key="r_" + r)
        go = st.form_submit_button("Predict", type="primary")
    if not go:
        return
    row = {"Age": age, "Flight Distance": dist, "Customer Type": "" if ctype == "Unknown" else ctype,
           "Type of Travel": "" if trip == "Unknown" else trip, "Class": "" if cls == "Unknown" else cls,
           "Departure Delay": dep, "Arrival Delay": arr, **ratings}
    clean, problems, fatal = validate_passengers(pd.DataFrame([row]))
    if len(problems):
        show_problems(problems)
        return
    if fatal:
        for m in fatal:
            st.error(m)
        return
    return clean


def page_single(bundle, summ):
    st.title("Single Passenger Prediction")
    clean = single_form()
    if clean is None:
        return
    res = score_passengers(bundle, clean).iloc[0]
    share = float(known_share(clean).iloc[0])
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Likelihood of being unhappy", f"{res['Risk score (%)']:.0f}%")
    with c2:
        st.write("Risk band")
        band_badge(res["Risk band"])
    c3.metric("Experience group", res["Experience group"])
    st.subheader("Three main reasons")
    for r in res["_reasons"][:3]:
        st.markdown(f"- {r}")
    st.subheader("Suggested action")
    st.info(res["Suggested action"])
    if share < 0.6:
        st.warning(f"Only {share*100:.0f}% of the details were provided. Treat this score as a rough guide (low confidence).")
    unknown_cluster = int(cluster_matrix(clean).isna().sum(axis=1).iloc[0])
    if unknown_cluster >= 1 and not res["Experience group"].startswith("Not assigned"):
        st.caption("Some of the five grouping ratings were unknown or not rated, so the experience group is approximate.")
    st.caption(f"Risk bands: High = score of {bundle['bands']['high_cut']*100:.0f}% or more (the call list), "
               f"Medium = {bundle['bands']['medium_cut']*100:.0f}% to {bundle['bands']['high_cut']*100:.0f}%, Low = below that.")


def read_upload(file):
    try:
        raw = file.getvalue()
        if not raw.strip():
            return None, "The uploaded file is empty."
        try:
            df = pd.read_csv(io.BytesIO(raw), dtype=str)
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(raw), dtype=str, encoding="latin-1")
        return df, None
    except pd.errors.EmptyDataError:
        return None, "The uploaded file is empty."
    except Exception:
        return None, "This file could not be read as a CSV. Please save it as a normal comma-separated CSV and try again."


def page_bulk(bundle, summ):
    st.title("Bulk Passenger Prediction")
    st.write("Upload a CSV with one row per passenger. The columns must match the template (extra columns such as Gender are ignored).")
    st.download_button("Download CSV template", csv_template().to_csv(index=False).encode("utf-8"), "passenger_template.csv", "text/csv")
    file = st.file_uploader("Upload passenger CSV", type=["csv"])
    if file is None:
        return
    df, err = read_upload(file)
    if err:
        st.error(err)
        return
    clean, problems, fatal = validate_passengers(df)
    if fatal:
        for m in fatal:
            st.error(m)
        if len(problems):
            show_problems(problems)
        return
    if len(problems):
        bad_rows = problems["Row"].nunique()
        show_problems(problems)
        st.warning(f"{bad_rows} passenger row(s) with problems were skipped. The other {len(clean)} passenger(s) were scored.")
        st.download_button("Download the list of problems", problems.to_csv(index=False).encode("utf-8"), "upload_problems.csv", "text/csv")
    res = score_passengers(bundle, clean)
    res.insert(0, "Row in your file", res.index + 2)
    out = res.drop(columns=["_reasons"])
    st.success(f"Scored {len(out):,} passenger(s). Sorted from highest to lowest risk.")
    counts = out["Risk band"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0).astype(int)
    c1, c2, c3 = st.columns(3)
    c1.metric("High risk (call first)", int(counts["High"]))
    c2.metric("Medium risk", int(counts["Medium"]))
    c3.metric("Low risk", int(counts["Low"]))
    low_conf = int((out["Confidence"] != "OK").sum())
    if low_conf:
        st.warning(f"{low_conf} passenger(s) have many unknown details (see the Confidence column).")
    st.dataframe(out.head(500))
    if len(out) > 500:
        st.caption("Showing the first 500 rows. The download contains all rows.")
    st.download_button("Download ranked results (CSV)", out.to_csv(index=False).encode("utf-8"), "northwind_ranked_passengers.csv", "text/csv", type="primary")


def page_insights(bundle, summ, show_title=True):
    if show_title:
        st.title("Insights - who tends to be unhappy?")
    s = get_sample()
    if s is None:
        st.error("The sample file (data/sample_9000.csv) was not found. Please run: python train_model.py")
        return
    st.caption(f"Based on the {len(s):,}-passenger sample. 'Unhappy' means the passenger answered *{UNHAPPY_LABEL}*.")
    t = s.groupby(["Class", "Type of Travel"])["Dissatisfied"].mean().mul(100)
    st.subheader("1. Class and purpose of trip")
    show_fig(fig_unhappy_by_class_travel(s))
    st.write(f"**Takeaway:** {t.idxmax()[0]} class on a {t.idxmax()[1].lower()} trip is the unhappiest combination ({t.max():.0f}% unhappy), "
             f"while {t.idxmin()[0]} class on a {t.idxmin()[1].lower()} trip is the happiest ({t.min():.0f}%).")
    st.subheader("2. Service ratings")
    show_fig(fig_unhappy_by_rating(s))
    ob = s["Online Boarding"]
    st.write(f"**Takeaway:** passengers who rate online boarding 1-3 are unhappy {s.loc[ob.between(1, 3), 'Dissatisfied'].mean()*100:.0f}% of the time, "
             f"against {s.loc[ob.between(4, 5), 'Dissatisfied'].mean()*100:.0f}% for ratings of 4-5. "
             f"Careful: passengers who did not rate Wi-Fi at all are almost never unhappy ({s.loc[s['In-flight Wifi Service'] == 0, 'Dissatisfied'].mean()*100:.1f}%), so 'not rated' is not the same as 'bad'.")
    st.subheader("3. Flight delays")
    show_fig(fig_unhappy_by_delay(s))
    d = s["Arrival Delay"].fillna(s["Departure Delay"])
    st.write(f"**Takeaway:** passengers whose flight arrived on time are unhappy {s.loc[d == 0, 'Dissatisfied'].mean()*100:.0f}% of the time, "
             f"against {s.loc[d > 60, 'Dissatisfied'].mean()*100:.0f}% after a delay over 60 minutes. Delays push unhappiness up, but service ratings matter more.")
    st.subheader("4. Customer type and age")
    show_fig(fig_unhappy_by_customer_age(s))
    ct = s.groupby("Customer Type")["Dissatisfied"].mean().mul(100)
    st.write(f"**Takeaway:** first-time customers are unhappy {ct['First-time']:.0f}% of the time, returning customers {ct['Returning']:.0f}%.")
    prof = get_table("q3_group_profile.csv")
    if prof is not None:
        st.subheader("5. Experience groups")
        show_fig(fig_groups(prof))
        top = prof.sort_values("Unhappy (%)").iloc[-1]
        st.write(f"**Takeaway:** '{top['Group name']}' is the group most likely to be unhappy ({top['Unhappy (%)']:.0f}%).")


def page_limit(bundle, summ):
    st.title("Calling Limit")
    curve = get_table("q4_contact_curve_test.csv")
    if curve is None:
        st.error("The calling-limit results were not found. Please run: python train_model.py")
        return
    rec = int(summ["contact_pct"] * 10)
    st.write("Move the slider to see how many unhappy passengers are reached if the team phones the highest-risk passengers first. "
             "Results come from the untouched test passengers.")
    n = st.slider("Passengers to phone per 1,000", 0, 1000, rec, 10)
    row = curve.iloc[(curve["per_1000"] - n).abs().argmin()]
    cost = summ["cost_missed"] * row["missed_per_1000"] + summ["cost_wasted"] * row["wasted_calls_per_1000"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Unhappy passengers reached", f"{row['reached_pct']:.0f}%")
    c2.metric("Calls to unhappy passengers (precision)", "n/a" if pd.isna(row["precision_pct"]) else f"{row['precision_pct']:.0f}%")
    c3.metric("Wasted calls per 1,000", int(row["wasted_calls_per_1000"]))
    c4.metric("Unhappy missed per 1,000", int(row["missed_per_1000"]))
    if n == rec:
        st.success(f"This is the recommended limit: {rec} calls per 1,000 passengers.")
    elif n > rec:
        st.warning(f"This is above the recommended limit of {rec} per 1,000, which is the most the team can phone in our assumption "
                   f"({summ['capacity_max_pct']}% of passengers).")
    else:
        st.info(f"The recommended limit is {rec} per 1,000. You are phoning fewer passengers, so more unhappy passengers are missed.")
    st.caption(f"Relative cost at this limit: {cost:,.0f} units (a missed unhappy passenger counts {summ['cost_missed']}, a wasted call counts {summ['cost_wasted']}; these are assumptions).")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(curve["per_1000"], curve["reached_pct"], color=RED, lw=2.5, label="Phone in ranked order")
    ax.plot([0, 1000], [0, 100], color=GREY, ls="--", label="Phone at random")
    ax.axvline(rec, color=BLUE, ls=":", label=f"Recommended ({rec})")
    ax.scatter([n], [row["reached_pct"]], s=80, color="black", zorder=3, label="Your choice")
    ax.set_xlabel("Passengers phoned per 1,000"); ax.set_ylabel("Unhappy passengers reached (%)"); ax.legend(fontsize=8); ax.set_ylim(0, 102)
    fig.tight_layout(); show_fig(fig)
    vc = get_table("q4_contact_limit_validation.csv")
    if vc is not None:
        with st.expander(f"How the recommended limit was chosen (validation passengers, limit up to {summ['capacity_max_pct']}%)"):
            st.dataframe(vc)
            st.write("Phoning more always lowered the cost, so the limit is set by the team's capacity assumption, not by the model.")


def page_trust(bundle, summ):
    st.title("Model Performance and Fairness Warnings")
    st.write(f"Best method: **{summ['best_method']}**. Chosen on validation passengers; the test passengers were used only once at the end.")
    tm, vm = summ["test_metrics_at_0_5"], summ["validation_metrics"]
    perf = pd.DataFrame({"Measure": ["Accuracy", "Precision", "Recall", "F1-score", "ROC AUC"],
                         "Validation": [vm["Accuracy"], vm["Precision"], vm["Recall"], vm["F1"], vm["ROC AUC"]],
                         "Final test": [tm["Accuracy"], tm["Precision"], tm["Recall"], tm["F1"], tm["ROC AUC"]]}).round(3)
    c1, c2 = st.columns([1, 1])
    c1.dataframe(perf)
    c2.dataframe(pd.DataFrame([[int(tm["TN"]), int(tm["FP"])], [int(tm["FN"]), int(tm["TP"])]],
                              index=["Actually happy", "Actually unhappy"], columns=["Predicted happy", "Predicted unhappy"]))
    st.caption("Measures use the usual 50% cut-off. The calling rule (top 40%) is stricter than this.")
    comp = get_table("q3_method_comparison_validation.csv")
    if comp is not None:
        with st.expander("All methods compared (validation passengers)"):
            st.dataframe(comp[["Method", "ROC AUC", "PR AUC", "Accuracy", "Precision", "Recall", "F1"]])
    st.subheader("Fairness check (test passengers, 'High' risk call list)")
    fair = get_table("q4_fairness_test.csv")
    if fair is not None:
        st.dataframe(fair)
        show_fig(fig_fairness(fair.dropna(subset=["Unhappy reached (recall %)"])))
        for g, d in fair.dropna(subset=["Unhappy reached (recall %)"]).groupby("Group"):
            d = d[d["Unhappy in group"] >= 30]
            if len(d) >= 2 and d["Unhappy reached (recall %)"].max() - d["Unhappy reached (recall %)"].min() >= 10:
                hi, lo = d.loc[d["Unhappy reached (recall %)"].idxmax()], d.loc[d["Unhappy reached (recall %)"].idxmin()]
                st.warning(f"**{g}:** the tool reaches {hi['Unhappy reached (recall %)']:.0f}% of unhappy '{hi['Value']}' passengers but only "
                           f"{lo['Unhappy reached (recall %)']:.0f}% of unhappy '{lo['Value']}' passengers. Unhappy '{lo['Value']}' passengers are more likely to be missed.")
    st.subheader("When NOT to trust the score")
    st.markdown("- **Before the flight**: the model needs service ratings and delays, which exist only after the trip.\n"
                "- **Many unknown details**: if fewer than 60% of details are known, the app shows a low-confidence warning.\n"
                "- **'Not rated' is not 'unknown'**: a rating of 0 (service not used) is linked to very low unhappiness in our data; an empty box means unknown and is filled with a typical value.\n"
                "- **Small groups**: fairness figures for groups with few passengers can move a lot.\n"
                "- **Different airline or year**: the model learned from this one dataset (9,000-passenger sample) and may not fit other data.\n"
                "- **The risk score is not a diagnosis**: a person should decide before phoning anyone, and no one should be denied service because of a low score.")


def page_about(bundle, summ):
    st.title("About this project")
    c1, c2, c3 = st.columns(3)
    c1.metric("Roll No.", ROLL_NO)
    c2.metric("Sample size", f"{summ['sample_size']:,} passengers")
    c3.metric("Rows in train.csv", f"{summ['raw_rows']:,}")
    st.write("The 9,000 passengers were drawn at random from `train.csv`, keeping the same mix of satisfaction, class and trip type as the full file (stratified sample).")
    st.subheader("The five service ratings used to group passengers")
    st.markdown("Passengers are grouped (K-Means) **only** by these five ratings. Satisfaction is never used to make the groups.\n\n"
                "| Rating | What it means for the business |\n|---|---|\n"
                "| Wi-Fi | Could passengers stay connected in the air? |\n"
                "| Online booking | How easy was it to buy the ticket on the website/app? |\n"
                "| Online boarding | How smooth was digital check-in and the boarding pass? |\n"
                "| Entertainment | Were films, music and screens good enough to pass the time? |\n"
                "| Seat comfort | Was the seat comfortable for the length of the flight? |\n\n"
                "Wi-Fi, online booking and online boarding are **digital** experiences; entertainment and seat comfort are **cabin** experiences.")
    prof = get_table("q3_group_profile.csv")
    if prof is not None:
        st.subheader(f"The {summ['k']} experience groups")
        st.dataframe(prof)
    st.subheader("Assumptions")
    st.markdown(f"- The team can phone at most **{summ['capacity_max_pct']}%** of passengers (**{summ['capacity_max_pct']*10} per 1,000**).\n"
                f"- A missed unhappy passenger costs **{summ['cost_missed']} units**; a wasted call costs **{summ['cost_wasted']} unit**. These are assumptions, not airline data.\n"
                f"- Risk bands: High = the call list, Medium = the next {MEDIUM_EXTRA_PCT}% of passengers, Low = the rest.")




# ---------------------------------------------------------------- Q1 - Q4 report pages
COLUMN_DECISIONS = {
    "ID": ("No", "Just a running number; it says nothing about the flight."),
    "Gender": ("No", "Not a model input (it would be unfair to score people by gender); kept only to check fairness."),
    "Age": ("Yes", "Travel needs and expectations can differ by age."),
    "Customer Type": ("Yes", "First-time and returning customers behave differently."),
    "Type of Travel": ("Yes", "Business and personal trips have different expectations."),
    "Class": ("Yes", "Cabin class changes the whole experience."),
    "Flight Distance": ("Yes", "Long flights make comfort and entertainment matter more."),
    "Departure Delay": ("Yes", "Known after the flight; delays can annoy passengers."),
    "Arrival Delay": ("Yes", "Known after the flight; arriving late is the delay passengers feel most (some values missing)."),
    "Departure and Arrival Time Convenience": ("Yes", "Service rating given by the passenger."),
    "Ease of Online Booking": ("Yes", "Service rating given by the passenger."),
    "Check-in Service": ("Yes", "Service rating given by the passenger."),
    "Online Boarding": ("Yes", "Service rating given by the passenger."),
    "Gate Location": ("Yes", "Service rating given by the passenger."),
    "On-board Service": ("Yes", "Service rating given by the passenger."),
    "Seat Comfort": ("Yes", "Service rating given by the passenger."),
    "Leg Room Service": ("Yes", "Service rating given by the passenger."),
    "Cleanliness": ("Yes", "Service rating given by the passenger."),
    "Food and Drink": ("Yes", "Service rating given by the passenger."),
    "In-flight Service": ("Yes", "Service rating given by the passenger."),
    "In-flight Wifi Service": ("Yes", "Service rating given by the passenger."),
    "In-flight Entertainment": ("Yes", "Service rating given by the passenger."),
    "Baggage Handling": ("Yes", "Service rating given by the passenger."),
    "Satisfaction": ("No (target)", "This is the answer we want to predict, so it can never be an input."),
}


def page_q1(bundle, summ):
    st.title("What is the airline deciding?")
    raw = get_raw()
    u = raw[TARGET] == UNHAPPY_LABEL
    st.subheader("What the tool must predict")
    st.write(f"For each passenger, the tool must predict **how likely they are to answer \"{UNHAPPY_LABEL}\"** in the column "
             f"**{TARGET}**, so Customer Care can phone the most likely unhappy passengers first.")
    ex = raw[u].iloc[0]
    st.info(f"Proof from the data: passenger ID {ex[ID_COL]} has {TARGET} = \"{ex[TARGET]}\". Overall {int(u.sum()):,} of {len(raw):,} passengers "
            f"({u.mean()*100:.2f}%) are \"{UNHAPPY_LABEL}\", and {int((~u).sum()):,} are \"{HAPPY_LABEL}\".")
    st.caption(f"Note: train.csv in this project has {len(raw):,} rows and {raw.shape[1]} columns (the brief said about 104,000 rows and 25 columns).")
    st.subheader("Which columns to use")
    rows = [[c, *COLUMN_DECISIONS.get(c, ("Review", "Not in the decision list."))] for c in raw.columns]
    st.dataframe(pd.DataFrame(rows, columns=["Column", "Use as input?", "Reason"]))
    st.subheader("The two most uncertain decisions")
    miss = int(raw["Arrival Delay"].isna().sum())
    corr = raw[["Departure Delay", "Arrival Delay"]].corr().iloc[0, 1]
    g = raw.groupby(GENDER_COL)[TARGET].apply(lambda s: (s == UNHAPPY_LABEL).mean() * 100)
    st.markdown(f"1. **Arrival Delay (Yes, but carefully).** It has {miss} missing values and is {corr:.2f} correlated with Departure Delay, so it adds little new information. "
                f"We keep it because arrival time is what passengers feel, and fill the {miss} gaps with the departure delay.\n"
                f"2. **Gender (No).** Unhappiness is almost the same for both groups ({g.index[0]}: {g.iloc[0]:.1f}%, {g.index[1]}: {g.iloc[1]:.1f}%), "
                f"so it would add little. Using it would also be unfair, so we keep it only to check fairness.")


def page_q2(bundle, summ):
    st.title("Can the data be trusted?")
    st.subheader("Data audit")
    st.dataframe(get_table("q2_audit.csv"))
    st.write("**Normal-looking data that could mislead the model:** a Wi-Fi rating of 0 looks like the worst score, but it means 'not rated' and almost nobody in that group is unhappy.")
    st.dataframe(get_table("q2_misleading_wifi_zero.csv"))
    st.write("**Before and after cleaning (three biggest fixes):**")
    st.dataframe(get_table("q2_before_after.csv"))
    st.subheader("Data preparation and the 9,000-passenger sample")
    st.write("All cleaning, sampling and checking lives in the **data-preparation section of this one file**. Training and the app call the same functions, "
             "so a new passenger is prepared exactly like a training passenger.")
    st.write("**Why the sample is fair:** passengers were drawn at random, but in proportion to satisfaction x class x trip type, so no group is over- or under-represented.")
    st.dataframe(get_table("q2_sample_fairness.csv"))
    st.markdown(f"**Every preprocessing choice and why**\n"
                f"- Remove duplicates and rows without a satisfaction answer - none were found, but the rule protects future data.\n"
                f"- Keep rating 0 as 'not rated', separate from a blank 'unknown' - they mean different things.\n"
                f"- Invalid values (age outside 1-120, distance <= 0, negative delay, rating outside 0-5) become unknown instead of being trusted.\n"
                f"- Fill missing Arrival Delay with Departure Delay - they move together.\n"
                f"- Cap delays at {DELAY_CAP} minutes, then log-transform - a few huge delays should not dominate.\n"
                f"- Fill unknown numbers with the median and unknown categories with the most common value - fitted on training passengers only.\n"
                f"- Scale numbers and one-hot encode categories - so all inputs are comparable.\n"
                f"- Gender and ID are not inputs.\n"
                f"- Split 60% train / 20% validation / 20% final test; the test set is used once at the end.")
    st.subheader("Charts for the Insights page")
    page_insights(bundle, summ, show_title=False)


def page_q3(bundle, summ):
    st.title("Who is likely to be unhappy, and what are their experiences like?")
    st.subheader("Ranking passengers")
    st.write("Methods were built on training passengers and compared on **validation passengers they had never seen**. "
             "The baseline predicts using no passenger information at all.")
    cmp_ = get_table("q3_method_comparison_validation.csv")
    st.dataframe(cmp_[["Method", "Setting", "ROC AUC", "PR AUC", "Unhappy reached in top 40% (%)", "Accuracy", "Precision", "Recall", "F1"]])
    with st.expander("Confusion matrices (validation, 50% cut-off)"):
        st.dataframe(cmp_[["Method", "TN", "FP", "FN", "TP"]])
    st.write("**The simple rule an agent can follow** - add the points for every statement that is true, then use the table to read the unhappy rate:")
    c1, c2 = st.columns(2)
    c1.dataframe(get_table("q3_rule_list.csv"))
    c2.dataframe(get_table("q3_rule_points_table.csv"))
    st.write("**Changing the settings, and proof of overfitting** (training vs unseen passengers):")
    ov = get_table("q3_settings_and_overfitting.csv")
    st.dataframe(ov)
    dt = ov[ov.Model == "Decision Tree"]
    show_fig(fig_overfit(dt, "Decision tree: deeper = memorises training passengers"))
    deep = dt.iloc[-1]; best_dt = dt.sort_values("Validation AUC").iloc[-1]
    st.write(f"**Evidence:** the unlimited tree scores {deep['Train AUC']:.3f} on training passengers but only {deep['Validation AUC']:.3f} on unseen ones. "
             f"A shallower tree (depth {best_dt['Setting']}) does better on unseen passengers ({best_dt['Validation AUC']:.3f}).")
    b = cmp_[cmp_.Method == summ["best_method"]].iloc[0]
    st.success(f"**Best method: {summ['best_method']}** (highest validation ROC AUC {b['ROC AUC']:.3f}). "
               f"On validation it made {int(b['FN'])} 'missed unhappy' mistakes and {int(b['FP'])} 'wasted call' mistakes. "
               f"A missed unhappy passenger costs more than a wasted call (assumed {summ['cost_missed']} vs {summ['cost_wasted']}), "
               f"so a method with few misses of both kinds is the right choice.")
    st.subheader("Passenger experience groups (five ratings only)")
    st.write("K-Means used only: Wi-Fi, online booking, online boarding, entertainment and seat comfort. Satisfaction was never used.")
    kt = get_table("q3_k_selection.csv")
    st.dataframe(kt)
    show_fig(fig_k_selection(kt))
    st.write(f"**Why k = {summ['k']}:** it has the best silhouette score among 3-6 groups where every group has at least 5% of passengers. "
             f"Silhouette scores are modest (best {kt['silhouette'].max():.2f}), so the groups overlap and should be read as tendencies, not hard boxes.")
    prof = get_table("q3_group_profile.csv")
    st.dataframe(prof)
    show_fig(fig_groups(prof))
    st.subheader("Business findings")
    s = get_sample()
    trip = s.groupby("Type of Travel")["Dissatisfied"].mean() * 100
    ob = s["Online Boarding"]
    agree = get_table("q3_ranking_vs_groups.csv")
    st.markdown(f"1. **Personal trips are the biggest warning sign.** {trip['Personal']:.0f}% of personal-trip passengers are unhappy, against {trip['Business']:.0f}% on business trips.\n"
                f"2. **Poor online boarding is a clear signal.** Passengers rating it 1-3 are unhappy {s.loc[ob.between(1, 3), 'Dissatisfied'].mean()*100:.0f}% of the time; "
                f"those rating it 4-5, {s.loc[ob.between(4, 5), 'Dissatisfied'].mean()*100:.0f}%.\n"
                f"3. **Ranking and groups agree.** Compare the model's average risk with the real unhappy rate in each group (validation + test passengers):")
    st.dataframe(agree)
    st.caption("A group is a rough label; the ranking still separates passengers inside each group (for example, even 'Delighted' passengers can be high risk).")


def page_q4(bundle, summ):
    st.title("Can we trust the tool, and how many passengers should we phone?")
    st.subheader("Ranked calling vs random calling (final test passengers)")
    gain = get_table("q4_ranking_benefit_test.csv")
    st.dataframe(gain)
    curve = pd.DataFrame({"contact_pct": np.arange(0, 101), "reached_pct": np.nan})
    cc = get_table("q4_contact_curve_test.csv")
    curve["reached_pct"] = np.interp(curve["contact_pct"], cc["per_1000"] / 10, cc["reached_pct"])
    show_fig(fig_gains(curve, recommended=summ["contact_pct"]))
    r40 = gain[gain["Phoned (% of passengers)"] == 40].iloc[0]
    st.write(f"**In simple words:** phoning the top 40% in ranked order reaches {r40['Unhappy reached (ranked order, %)']:.0f}% of all unhappy passengers; "
             f"phoning 40% at random would reach about 40%. Almost every call ({r40['Precision of calls (%)']:.0f}%) goes to a passenger who really is unhappy.")
    st.subheader("Contact limit")
    vc = get_table("q4_contact_limit_validation.csv")
    st.dataframe(vc)
    rec = summ["contact_pct"] * 10
    st.success(f"**Recommended: phone {rec} passengers per 1,000.** Rule: phone every passenger whose risk score is in the top {summ['contact_pct']}% "
               f"(the 'High' band). It was chosen on validation passengers only: it has the lowest cost within the assumed capacity of {summ['capacity_max_pct']}% of passengers.")
    st.write("**Final result on the untouched test set** (the rule was fixed before looking at these passengers):")
    t = get_table("q4_final_test_result.csv"); st.dataframe(t)
    f1000 = get_table("q4_final_per_1000.csv"); st.dataframe(f1000)
    v = dict(zip(f1000.iloc[:, 0], f1000["Value"]))
    miss, waste = v["Unhappy passengers missed"], v["Happy passengers phoned (wasted calls)"]
    st.markdown(f"**Cost of each mistake (assumed units: missed unhappy = {summ['cost_missed']}, wasted call = {summ['cost_wasted']}):**\n"
                f"- **Missed unhappy passengers:** {miss} per 1,000 x {summ['cost_missed']} = {miss*summ['cost_missed']} units. They leave without a call and may not fly with us again.\n"
                f"- **Wasted calls:** {waste} per 1,000 x {summ['cost_wasted']} = {waste*summ['cost_wasted']} units. Agent time spent on a passenger who was fine.\n"
                f"- The assumed capacity limit is why most of the cost is 'missed': on validation, phoning more kept lowering the total cost, so extra capacity or a cheap SMS for the Medium band would help.")
    st.write("**Risk bands on the test set:**")
    st.dataframe(get_table("q4_risk_bands_test.csv"))
    st.subheader("Trust and fairness")
    fair = get_table("q4_fairness_test.csv")
    st.dataframe(fair)
    show_fig(fig_fairness(fair.dropna(subset=["Unhappy reached (recall %)"])))
    cl = fair[(fair.Group == "Class")].set_index("Value")["Unhappy reached (recall %)"]
    st.markdown(f"**Risk 1 - unhappy Business-class passengers are missed more often.** The call list reaches {cl['Business']:.0f}% of unhappy Business-class passengers "
                f"but {cl['Economy']:.0f}% of unhappy Economy passengers. Affected: Business-class and business-trip travellers, who are often high-value customers. "
                f"*Reduce it:* review the Medium band for Business class, add a Business-class survey, and re-check this gap every month.\n\n"
                f"**Risk 2 - 'not rated' and unknown details.** In the full data, Wi-Fi 'not rated' passengers are only 0.3% unhappy, so the model learns 'not rated = happy'. "
                f"Affected: passengers who skipped or could not use a service, and passengers with many unknown details. "
                f"*Reduce it:* type 0 only when the passenger truly did not use the service, leave blank when unknown (the app shows a low-confidence warning), and survey passengers whose ratings are missing.")
    st.caption("Group sizes in the test set are small, so these gaps are estimates. Costs and capacity are assumptions, not airline data.")


PAGES = {"Home": page_home, "Business Question": page_q1, "Data Trust": page_q2, "Ranking & Groups": page_q3,
         "Calling Limit & Fairness": page_q4, "Single Passenger": page_single, "Bulk Upload": page_bulk,
         "Insights": page_insights, "Calling Limit": page_limit, "Model Trust": page_trust, "About": page_about}


def main():
    st.sidebar.title("✈️ Northwind Airways")
    st.sidebar.caption(f"Roll No. {ROLL_NO} | {SAMPLE_SIZE:,} passengers")
    page = st.sidebar.radio("Go to", list(PAGES.keys()))
    if st.sidebar.button("Retrain from scratch"):
        try:
            if os.path.exists(CACHE_FILE):
                os.remove(CACHE_FILE)
            st.cache_resource.clear()
            st.rerun()
        except Exception:
            pass
    try:
        with st.spinner("Preparing data and training the model (first run only, about 1-2 minutes)..."):
            res = get_results()
    except FileNotFoundError:
        st.error("train.csv was not found. Put train.csv in the same folder as this file and restart.")
        return
    except Exception:
        st.error("The model could not be prepared. Please check that train.csv is the original file and the libraries are installed.")
        return
    try:
        PAGES[page](res["bundle"], res["summary"])
    except Exception:
        st.error(FRIENDLY_ERROR)


main()
