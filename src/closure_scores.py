"""Closure-score tool for the Project 2 agent.

The agent cannot run the Project 1 model on every question: src.combined
retrains everything (about 18 GB of RAM, minutes per run). So this module
works in two steps:

1. Score once:  python -m src.closure_scores
   Fits the combined text-plus-tabular model (src.combined) on the headline
   "exclude" label and saves every restaurant's closure probability as of the
   cutoff (2018-12-31) to models/closure_scores.parquet (local only, never
   committed). The first run embeds the reviews, like src.combined (15 minutes
   to 2 hours); once the embeddings are cached it takes under a minute (25 to
   50 seconds on our laptops). Either way it needs about 16 GB of RAM.

2. Look up instantly, from the agent or a notebook:
       from src.closure_scores import search_restaurants, get_closure_score

       search_restaurants("pat's king of steaks", city="Philadelphia")
       get_closure_score("<business_id>")

   TOOL_SPECS describes both functions in JSON Schema (name, description,
   input_schema) for whichever AI service the agent uses, and call_tool(name,
   arguments) runs one by name.

Which restaurants are scored: every restaurant active at the cutoff (a review
in the 6 months before it), 30,080 in all. That includes the 1,039 that the
"exclude" label drops from the test set (flagged closed, no reviews after the
cutoff): a lender in January 2019 could not have known to drop them, because
that needs reviews from after the cutoff. Restaurants not active at the cutoff
are listed but not scored.

The agent sees the world as of the cutoff, so get_closure_score never reveals
what happened in 2019. actual_outcome() does, for evaluating the agent only.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from src import config
from src.combined import fit_combined, predict_combined, text_scores
from src.evaluate import evaluate
from src.labels import build_labels
from src.tabular import build_features, load_inputs
from src.text import build_text_features, load_text_reviews

SCORES_PATH = config.MODELS_DIR / "closure_scores.parquet"
LABEL = "exclude"  # headline label (README)

# Risk bands by percentile among scored restaurants. "high" is the riskiest 10%,
# the group the Project 1 impact estimate reviews (3.1x the average closure rate).
HIGH_PERCENTILE = 90
ELEVATED_PERCENTILE = 75
BAND_MEANING = {
    "high": "Riskiest 10% of active restaurants: the group the model flags for review.",
    "elevated": "Riskier than average: between the riskiest 25% and 10%.",
    "low": "Not in the riskiest 25% of active restaurants.",
}
CAVEATS = [
    "Probabilities run slightly low: on 2019 data the model predicted 5.4% closures "
    "on average against 6.2% actual.",
    "About 80% of restaurants in the high band do not close within the year, so the "
    "score supports review and monitoring, not automatic decline.",
    "Closure is inferred from Yelp (closed flag and last review); it can also mean "
    "relocation or new owners.",
]
NOT_SCORED_REASON = ("Not active at the cutoff (no Yelp reviews in the "
                     f"{config.ACTIVE_WINDOW_MONTHS} months up to {config.CUTOFF:%Y-%m-%d}), "
                     "so the model has no score for it.")

CONTEXT_COLUMNS = {
    "review_count": "reviews_before_cutoff",
    "avg_stars": "average_stars",
    "avg_stars_12m": "average_stars_last_12_months",
    "n_12m": "reviews_last_12_months",
    "days_since_last": "days_since_last_review",
    "chain_size": "restaurants_with_same_name",
}


# ---- Step 1: score once ----------------------------------------------------------

def build_score_table():
    """Fit the combined model on the training year and score every restaurant at the cutoff.

    Returns one row per restaurant in the business file: identity columns, the
    closure probability, percentile and risk band (missing if not scored), the
    context features shown to the agent, and `outcome` for evaluation only.
    """
    restaurants, tab_reviews = load_inputs()
    text_reviews = load_text_reviews()
    dates = tab_reviews[["business_id", "date"]]

    # Training year with the headline label, exactly as in src.combined.
    train = build_labels(config.TRAIN_CUTOFF, pre_cutoff_closures=LABEL,
                         restaurants=restaurants, reviews=dates)
    # Scored set: every active restaurant at the cutoff. The "closed" option keeps
    # them all; its labels are only used for the outcome column.
    score_set = build_labels(config.CUTOFF, pre_cutoff_closures="closed",
                             restaurants=restaurants, reviews=dates)
    headline_test = build_labels(config.CUTOFF, pre_cutoff_closures=LABEL,
                                 restaurants=restaurants, reviews=dates)

    X_tab_train = build_features(train, restaurants, tab_reviews)
    X_tab_score = build_features(score_set, restaurants, tab_reviews)
    X_text_train = build_text_features(train, text_reviews)
    X_text_score = build_text_features(score_set, text_reviews)
    y = train["closed"].to_numpy()

    text_train, text_score = text_scores(X_text_train, y, X_text_score)
    model = fit_combined(X_tab_train, text_train, y)
    p = predict_combined(model, X_tab_score, text_score)

    scored = pd.DataFrame({"business_id": score_set["business_id"].to_numpy(),
                           "closure_probability": p,
                           "text_score": text_score})
    scored["percentile"] = scored["closure_probability"].rank(pct=True) * 100
    scored["risk_band"] = np.select(
        [scored["percentile"] > HIGH_PERCENTILE, scored["percentile"] > ELEVATED_PERCENTILE],
        ["high", "elevated"], "low")
    for col in CONTEXT_COLUMNS:
        scored[col] = X_tab_score[col].to_numpy()

    # Evaluation only: what happened after the cutoff.
    in_headline = scored["business_id"].isin(headline_test["business_id"])
    closed = score_set["closed"].to_numpy() == 1
    scored["outcome"] = np.select(
        [in_headline & closed, in_headline, closed],
        ["closed in 2019", "still open after 2019", "likely closed before the cutoff"],
        "unknown")

    identity = restaurants[["business_id", "name", "address", "city", "state",
                            "postal_code", "categories"]]
    table = identity.merge(scored, on="business_id", how="left")
    table["scored"] = table["closure_probability"].notna()
    return table


def check_score_table(table):
    """Sanity checks printed after scoring: performance and closure rate by band."""
    s = table[table["scored"]]
    headline = s[s["outcome"] != "likely closed before the cutoff"].assign(
        closed=lambda d: d["outcome"].eq("closed in 2019").astype(int))
    result = evaluate(headline, headline.set_index("business_id")["closure_probability"],
                      "Tabular + text (scored set)")
    bands = (headline.groupby("risk_band")
             .agg(restaurants=("closed", "size"), closure_rate=("closed", "mean"),
                  mean_probability=("closure_probability", "mean"))
             .reindex(["high", "elevated", "low"]))
    return result, bands


# ---- Step 2: look up ------------------------------------------------------------

@lru_cache(maxsize=1)
def load_score_table():
    if not SCORES_PATH.exists():
        raise FileNotFoundError(f"{SCORES_PATH} not found; run `python -m src.closure_scores` once")
    return pd.read_parquet(SCORES_PATH)


def _norm(text):
    return "".join(ch for ch in str(text).lower() if ch.isalnum())


def search_restaurants(name, city=None, state=None, limit=10):
    """Restaurants whose name contains `name` (ignoring case, spaces and punctuation).

    Optionally narrowed by city and two-letter state. Scored restaurants and exact
    name matches come first. Returns a list of dicts with business_id, name,
    address, city, state, categories and whether the restaurant is scored.
    """
    t = load_score_table()
    key = _norm(name)
    if not key:
        return []
    norm_names = t["name"].map(_norm)
    hits = t[norm_names.str.contains(key, regex=False)]
    if city:
        hits = hits[hits["city"].map(_norm) == _norm(city)]
    if state:
        hits = hits[hits["state"].str.upper() == state.strip().upper()]
    hits = hits.assign(_exact=norm_names[hits.index] == key).sort_values(
        ["scored", "_exact", "name", "city"], ascending=[False, False, True, True])
    cols = ["business_id", "name", "address", "city", "state", "categories", "scored"]
    return [{k: (bool(v) if k == "scored" else v) for k, v in row.items()}
            for row in hits[cols].head(int(limit)).to_dict("records")]


def _round(value, digits):
    return None if pd.isna(value) else round(float(value), digits)


def get_closure_score(business_id):
    """The model's closure risk for one restaurant, as of the cutoff, for the agent."""
    t = load_score_table()
    rows = t[t["business_id"] == business_id]
    if rows.empty:
        return {"error": f"No restaurant with business_id {business_id!r}; "
                         "use search_restaurants to find the id."}
    r = rows.iloc[0]
    result = {"business_id": r["business_id"], "name": r["name"], "address": r["address"],
              "city": r["city"], "state": r["state"], "categories": r["categories"],
              "as_of": f"{config.CUTOFF:%Y-%m-%d}", "scored": bool(r["scored"])}
    if not r["scored"]:
        return {**result, "reason": NOT_SCORED_REASON}
    scored = t[t["scored"]]
    return {
        **result,
        "horizon_months": config.HORIZON_MONTHS,
        "closure_probability": _round(r["closure_probability"], 3),
        "percentile": _round(r["percentile"], 1),
        "risk_band": r["risk_band"],
        "risk_band_meaning": BAND_MEANING[r["risk_band"]],
        "average_probability": _round(scored["closure_probability"].mean(), 3),
        "high_band_starts_at_probability": _round(
            scored.loc[scored["risk_band"] == "high", "closure_probability"].min(), 3),
        "text_model_probability": _round(r["text_score"], 3),
        "context": {label: (_round(r[col], 2) if "stars" in col else int(r[col]))
                    for col, label in CONTEXT_COLUMNS.items()},
        "caveats": CAVEATS,
    }


def actual_outcome(business_id):
    """What happened after the cutoff. For evaluating the agent only; never give it to the agent."""
    t = load_score_table()
    rows = t[t["business_id"] == business_id]
    return None if rows.empty else rows.iloc[0]["outcome"]


# ---- Tool descriptions for the agent ---------------------------------------------

TOOL_SPECS = [
    {
        "name": "search_restaurants",
        "description": ("Find restaurants by name, optionally in a city and state. Returns "
                        "candidates with their business_id, address and whether the closure "
                        "model scored them. Use it first to get the business_id, and ask the "
                        "user if several candidates match. The city must match exactly (e.g. "
                        "'St. Louis' does not find 'Saint Louis'), so if nothing comes back, "
                        "retry without the city, or with the state only."),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Restaurant name or part of it."},
                "city": {"type": "string", "description": "City, e.g. 'Philadelphia'."},
                "state": {"type": "string", "description": "Two-letter state code, e.g. 'PA'."},
                "limit": {"type": "integer", "description": "Maximum results (default 10)."},
            },
            "required": ["name"],
        },
    },
    {
        "name": "get_closure_score",
        "description": ("Get the machine-learning model's probability that a restaurant closes "
                        f"within {config.HORIZON_MONTHS} months of {config.CUTOFF:%Y-%m-%d}, its "
                        "percentile and risk band among active restaurants, a few facts behind "
                        "the score, and caveats to mention in the memo. If 'scored' is false, "
                        "there is no score: say so and do not estimate one."),
        "input_schema": {
            "type": "object",
            "properties": {
                "business_id": {"type": "string",
                                "description": "The id returned by search_restaurants."},
            },
            "required": ["business_id"],
        },
    },
]

_TOOLS = {"search_restaurants": search_restaurants, "get_closure_score": get_closure_score}


def call_tool(name, arguments):
    """Run the tool `name` with a dict of arguments, as the agent requests it.

    Bad requests (unknown tool, missing or unexpected arguments) come back as
    {"error": ...} so the agent can correct itself instead of crashing.
    """
    if name not in _TOOLS:
        return {"error": f"Unknown tool {name!r}; available: {sorted(_TOOLS)}"}
    try:
        return _TOOLS[name](**(arguments or {}))
    except TypeError as e:
        return {"error": f"Bad arguments for {name}: {e}"}


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    table = build_score_table()
    config.MODELS_DIR.mkdir(exist_ok=True)
    table.to_parquet(SCORES_PATH, index=False)
    result, bands = check_score_table(table)
    print(f"Saved {SCORES_PATH}: {len(table):,} restaurants, {table['scored'].sum():,} scored")
    print(f"\nHeadline ('{LABEL}') test set: {result['n']:,} restaurants, "
          f"average precision {result['avg_precision']:.3f}, "
          f"lift in riskiest 10% {result['lift_top10']:.2f}x")
    print("\nClosure rate in 2019 by risk band (headline test set):")
    print(bands.round(3).to_string())
    print("\nOutcomes among scored restaurants (evaluation only):")
    print(table.loc[table["scored"], "outcome"].value_counts().to_string())
