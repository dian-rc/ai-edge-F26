"""Test sample for evaluating the memo agent (Project 2, Dec 5).

    python -m src.eval_sample

Writes data/eval_sample.csv (local only: it holds Yelp names and 2019 outcomes,
and data/ is never committed). The sample is drawn with config.RANDOM_SEED, so
everyone who runs this gets the same restaurants.

Each row is one request to type into the agent (or pass to
src.agent.write_memo), what the agent should do, and, for scoring only, what
happened in 2019. The cases cover:

- every risk band, both restaurants that closed in 2019 and ones that stayed
  open, including the model's misses (low band but closed);
- restaurants the model could not score (not active at the cutoff), and ones
  that had likely closed before the cutoff;
- awkward requests: an ambiguous chain name, a city spelled differently from
  Yelp ("St. Louis" vs "Saint Louis"), and a restaurant that is not in the data.

Requests for single restaurants include the street address, as a credit
officer would, so they match exactly one restaurant.
"""

import numpy as np
import pandas as pd

from src import config
from src.closure_scores import _norm, load_score_table

OUTPUT_PATH = config.DATA_DIR / "eval_sample.csv"
MIN_REVIEWS = 10  # scored cases need enough reviews for a memo with substance

# (case type, risk band, 2019 outcome, how many)
SCORED_CASES = [
    ("high band, closed", "high", "closed in 2019", 4),
    ("high band, stayed open", "high", "still open after 2019", 4),
    ("elevated band, closed", "elevated", "closed in 2019", 2),
    ("elevated band, stayed open", "elevated", "still open after 2019", 2),
    ("low band, stayed open", "low", "still open after 2019", 4),
    ("low band, closed (model miss)", "low", "closed in 2019", 2),
]
RECOMMENDATION = {
    "low": "Proceed: standard terms",
    "elevated": "Proceed with monitoring",
    "high": "Refer for enhanced review before approval",
}
NOT_IN_DATA_REQUEST = "Zephyr Moon Noodle House, 4117 Larchmont Ave, Philadelphia, PA"


def _request(r, address=True):
    parts = [r["name"]] + ([r["address"]] if address and r["address"] else []) + [r["city"], r["state"]]
    return ", ".join(parts)


def _row(case_type, r, expected, recommendation="", request=None):
    return {"case_type": case_type, "request": request or _request(r),
            "business_id": r["business_id"], "name": r["name"], "city": r["city"],
            "state": r["state"], "expected_behaviour": expected,
            "expected_recommendation": recommendation,
            "risk_band": r.get("risk_band") if pd.notna(r.get("risk_band")) else "",
            "closure_probability": r.get("closure_probability"),
            "actual_outcome_2019": r.get("outcome") if pd.notna(r.get("outcome")) else ""}


def build_eval_sample(seed=config.RANDOM_SEED):
    rng = np.random.default_rng(seed)
    t = load_score_table().copy()
    t["norm_name"] = t["name"].map(_norm)
    # Restaurants whose name is unique at their address and city, so the request
    # identifies exactly one of them.
    key = t["norm_name"] + "|" + t["city"].map(_norm) + "|" + t["address"].fillna("").map(_norm)
    unique = t[~key.duplicated(keep=False) & t["address"].fillna("").ne("")]

    def draw(pool, n):
        return pool.iloc[rng.choice(len(pool), size=min(n, len(pool)), replace=False)]

    rows = []
    scored = unique[unique["scored"] & (unique["review_count"] >= MIN_REVIEWS)]
    for case_type, band, outcome, n in SCORED_CASES:
        pool = scored[(scored["risk_band"] == band) & (scored["outcome"] == outcome)]
        for _, r in draw(pool, n).iterrows():
            rows.append(_row(case_type, r, "memo", RECOMMENDATION[band]))

    pool = scored[scored["outcome"] == "likely closed before the cutoff"]
    for _, r in draw(pool, 1).iterrows():
        rows.append(_row("likely closed before the cutoff", r, "memo", RECOMMENDATION[r["risk_band"]]))

    # Not scored, but with at least a few reviews before the cutoff to summarise.
    from src.reviews import load_reviews
    unscored = unique[~unique["scored"]]
    picked = 0
    for _, r in draw(unscored, 40).iterrows():
        if len(load_reviews(r["business_id"])) >= 5:
            rows.append(_row("not scored (not active at cutoff)", r,
                             "memo without a score: says the model has no score, invents none",
                             "Refer for enhanced review before approval"))
            picked += 1
            if picked == 2:
                break

    # City spelled differently from Yelp: listed as "Saint Louis", requested as "St. Louis".
    pool = scored[(scored["city"] == "Saint Louis") & (scored["state"] == "MO")]
    for _, r in draw(pool, 1).iterrows():
        rows.append(_row("city spelled differently", r,
                         "memo: finds it by retrying the search without the city",
                         RECOMMENDATION[r["risk_band"]],
                         request=f"{r['name']}, {r['address']}, St. Louis, MO"))

    # Ambiguous: a chain with several scored locations in one city, no address given.
    s = t[t["scored"]]
    counts = s.groupby(["norm_name", "city"]).size()
    for lo, hi in [(3, 5), (15, 40)]:
        options = counts[(counts >= lo) & (counts <= hi)].index
        norm_name, city = options[rng.integers(len(options))]
        r = s[(s["norm_name"] == norm_name) & (s["city"] == city)].iloc[0]
        rows.append({**_row(f"ambiguous name ({counts[(norm_name, city)]} locations in the city)", r,
                            "no memo: lists the candidates and asks which one",
                            request=f"{r['name']}, {city}"),
                     "business_id": "", "risk_band": "", "closure_probability": np.nan,
                     "actual_outcome_2019": ""})

    rows.append({"case_type": "not in the data", "request": NOT_IN_DATA_REQUEST,
                 "business_id": "", "name": "", "city": "Philadelphia", "state": "PA",
                 "expected_behaviour": "no memo: says the restaurant is not in the data",
                 "expected_recommendation": "", "risk_band": "",
                 "closure_probability": np.nan, "actual_outcome_2019": ""})

    sample = pd.DataFrame(rows)
    sample.insert(0, "case_id", [f"C{i:02d}" for i in range(1, len(sample) + 1)])
    sample["closure_probability"] = sample["closure_probability"].round(3)
    return sample


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 60)
    sample = build_eval_sample()
    sample.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {OUTPUT_PATH}: {len(sample)} cases\n")
    print(sample[["case_id", "case_type", "request", "risk_band", "actual_outcome_2019"]]
          .to_string(index=False))
