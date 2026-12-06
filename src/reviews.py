"""Review retrieval for the memo agent (Project 2).

The agent cannot read every review: a busy restaurant has hundreds. Instead of
the newest 10, it gets a small, varied set chosen for a credit officer:

- the latest few reviews, for the current picture;
- for each theme (service, cleanliness, price and value, food quality), the
  reviews most about that theme, found by meaning rather than keywords, using
  the same sentence embeddings as the Project 1 text model (src.text);
- every review in the last 12 months that mentions a warning sign (new owners,
  closing, health problems, short staffing), found by keyword;
- simple counts: star rating by half-year, and how many reviews touch each
  theme and their average stars.

Only reviews dated on or before the cutoff (2018-12-31) are used, like everything
else the agent sees.

Set up once per laptop (after src.combined or src.closure_scores, which embed the reviews):
    python -m src.reviews
This writes two small files to models/ (local only, never committed): a lookup
table of each restaurant's recent pre-cutoff reviews, so a lookup takes well
under a second instead of reading the full review file, and the theme vectors.
Without them, get_review_evidence still works, only slower.

    from src.reviews import get_review_evidence
    get_review_evidence("<business_id>")
"""

import re
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import config
from src.labels import _end_of_day
from src.text import CACHE_DIR, MAX_REVIEWS, TEXT_MODEL

LOOKUP_PATH = config.MODELS_DIR / "review_lookup.parquet"
THEME_VECTORS_PATH = config.MODELS_DIR / "review_theme_vectors.npz"

# The pool the themes are chosen from: the latest MAX_REVIEWS (50) pre-cutoff
# reviews, which src.text has already embedded and cached.
POOL_SIZE = MAX_REVIEWS
N_LATEST = 4
N_PER_THEME = 2
MAX_WARNING_REVIEWS = 4
WARNING_WINDOW_MONTHS = 12
TREND_MONTHS = 24  # star rating by half-year covers this many months
MAX_REVIEW_CHARS = 1200
# A review "touches" a theme when its similarity to the theme is at least this.
# Set per theme near the 85th percentile of similarities in a sample of 40
# restaurants (almost every review mentions food, so food needs a higher bar).
# It only affects the counts, not which reviews are shown.
THEME_THRESHOLDS = {"service": 0.36, "cleanliness": 0.32, "price_value": 0.40,
                    "food_quality": 0.56}

# Each theme is described by a few example sentences, positive and negative, so
# it matches the topic whatever the sentiment. Their average embedding is the theme vector.
THEMES = {
    "service": [
        "The service was slow and the staff were rude.",
        "Our server was friendly, attentive and quick.",
        "We waited a long time to be seated and for our food.",
        "The manager was unhelpful when we complained.",
    ],
    "cleanliness": [
        "The restaurant was dirty and the bathroom was disgusting.",
        "The dining room and restrooms were spotless and clean.",
        "Sticky tables, a dirty floor and a bad smell.",
        "I saw bugs and the kitchen looked unsanitary.",
    ],
    "price_value": [
        "It was overpriced for the small portions we got.",
        "Great value for the money, cheap and generous portions.",
        "The prices went up and it is not worth it anymore.",
        "The bill was expensive for what we were served.",
    ],
    "food_quality": [
        "The food was delicious, fresh and full of flavor.",
        "My meal was cold, bland and overcooked.",
        "The dishes have gone downhill and the quality has dropped.",
        "Best burger and fries I have had, perfectly cooked.",
    ],
}

# Warning signs, matched by keyword (case-insensitive) in the last 12 months.
WARNING_PATTERNS = {
    "ownership or management change": [
        r"\bnew (?:owner|owners|ownership|management|chef)\b", r"\bunder new\b",
        r"\bchanged (?:hands|owners|ownership)\b", r"\b(?:was|been) sold\b",
    ],
    "closing or reduced operations": [
        r"\b(?:closing|closed) (?:down|for good(?! friday)|permanently|its doors|their doors)\b",
        r"\bgoing out of business\b", r"\bclosing soon\b", r"\breduced (?:hours|menu)\b",
    ],
    "health or hygiene": [
        r"\bhealth (?:department|inspector|inspection|code)\b", r"\bfood poisoning\b",
        # "mouse" and "rats" left out: mostly mascots and figures of speech.
        r"\b(?:cock)?roach(?:es)?\b", r"\b(?:mice|rodents?)\b", r"\bgot sick\b",
    ],
    "staffing problems": [
        r"\b(?:short[- ]staffed|understaffed|under-staffed)\b", r"\bonly one (?:server|waitress|waiter)\b",
    ],
}
_WARNING_RE = {label: re.compile("|".join(pats), re.IGNORECASE)
               for label, pats in WARNING_PATTERNS.items()}

# A match is ignored when the words just before or after it show it is not a
# warning sign. For closing: closing time ("closing soon, it was 9:45 pm"), wishes
# ("this place should be closed down"), and other businesses ("behind a closed-down
# Jack in the Box"). Found by reading matched reviews.
_NOISE = {
    "closing or reduced operations": (
        re.compile(r"(?:\bshould|\bneeds? to|\bought to|\bdeserves? to|\bwhy isn't|\bwhy is this|"
                   r"\bhope (?:they|it)|\bwe've)\s+(?:\S+\s+){0,3}$|\ba\s+$", re.IGNORECASE),
        re.compile(r"^.{0,40}?(?:for the (?:night|day|evening|holiday|season)|parts? of|"
                   r"\bminutes?\b|\bhours?\b|\d\s*(?:am|pm)\b|\d{1,2}[:.]\d{2}|o'clock|\btime\b)",
                   re.IGNORECASE),
    ),
}
_NOISE_WINDOW = 40

REVIEW_COLUMNS = ["review_id", "business_id", "date", "stars", "text"]


# ---- Setup: lookup table and theme vectors ---------------------------------------

def build_lookup():
    """Each restaurant's pre-cutoff reviews from the last TREND_MONTHS (which covers
    the warning-sign window too), plus at least its latest POOL_SIZE, sorted by
    business_id so lookups read only a small part of the file. Each row also keeps
    the restaurant's total number of pre-cutoff reviews, since the file holds only
    some of them."""
    from src.data import load_restaurant_reviews

    reviews = load_restaurant_reviews(columns=REVIEW_COLUMNS)
    before = reviews[reviews["date"] < _end_of_day(config.CUTOFF)]
    before = before.sort_values(["business_id", "date", "review_id"])
    before["reviews_before_cutoff"] = before.groupby("business_id")["review_id"].transform("size")
    newest_rank = before.groupby("business_id").cumcount(ascending=False)
    window_start = config.CUTOFF - pd.DateOffset(months=max(TREND_MONTHS, WARNING_WINDOW_MONTHS))
    keep = before[(newest_rank < POOL_SIZE) | (before["date"] > window_start)]
    keep.to_parquet(LOOKUP_PATH, index=False, row_group_size=20_000)
    return keep


def _encoder():
    from sentence_transformers import SentenceTransformer  # slow import; only when needed
    return SentenceTransformer(TEXT_MODEL, device="cpu")


def build_theme_vectors(model=None):
    model = model or _encoder()
    vectors = {}
    for theme, sentences in THEMES.items():
        v = model.encode(sentences, normalize_embeddings=True).mean(axis=0)
        vectors[theme] = (v / np.linalg.norm(v)).astype(np.float32)
    np.savez(THEME_VECTORS_PATH, **vectors)
    return vectors


@lru_cache(maxsize=1)
def _theme_vectors():
    if THEME_VECTORS_PATH.exists():
        saved = np.load(THEME_VECTORS_PATH)
        if set(saved.files) == set(THEMES):
            return {t: saved[t] for t in THEMES}
    return build_theme_vectors()


@lru_cache(maxsize=1)
def _embedding_cache():
    ids_path, emb_path = CACHE_DIR / "review_ids.npy", CACHE_DIR / "embeddings.npy"
    if not ids_path.exists():
        return pd.Index([]), None
    # Memory-mapped: only the rows a lookup needs are read from disk.
    return pd.Index(np.load(ids_path)), np.load(emb_path, mmap_mode="r")


def _embed(reviews):
    """Unit-length embeddings for these reviews: from the cache, or computed if missing."""
    ids, emb = _embedding_cache()
    pos = ids.get_indexer(reviews["review_id"]) if len(ids) else np.full(len(reviews), -1)
    out = np.zeros((len(reviews), 384), dtype=np.float32)
    if (pos >= 0).any():
        out[pos >= 0] = emb[pos[pos >= 0]].astype(np.float32)
    if (pos < 0).any():
        out[pos < 0] = _encoder().encode(reviews["text"][pos < 0].tolist(),
                                         normalize_embeddings=True)
    return out


# ---- Retrieval ------------------------------------------------------------------

def load_reviews(business_id):
    """The restaurant's pre-cutoff reviews, oldest first (recent ones only if the lookup exists)."""
    path = LOOKUP_PATH if LOOKUP_PATH.exists() else config.RESTAURANT_REVIEWS_PATH
    columns = REVIEW_COLUMNS + (["reviews_before_cutoff"] if path == LOOKUP_PATH else [])
    df = pq.read_table(path, columns=columns,
                       filters=[("business_id", "==", business_id)]).to_pandas()
    df = df[df["date"] < _end_of_day(config.CUTOFF)]
    return df.sort_values(["date", "review_id"]).reset_index(drop=True)


def _total_reviews(df):
    """All of the restaurant's pre-cutoff reviews, even if df holds only some (lookup file)."""
    return int(df["reviews_before_cutoff"].iloc[0]) if "reviews_before_cutoff" in df else len(df)


def _is_warning(label, rx, text):
    """Whether any match of rx in text survives the noise filters for its label."""
    noise = _NOISE.get(label)
    for m in rx.finditer(text):
        if noise is None:
            return True
        before = text[max(0, m.start() - _NOISE_WINDOW):m.start()]
        after = text[m.end():m.end() + _NOISE_WINDOW]
        if not (noise[0].search(before) or noise[1].search(after)):
            return True
    return False


def _warnings(text):
    return [label for label, rx in _WARNING_RE.items() if _is_warning(label, rx, text)]


def _half_year(d):
    return f"{d.year} {'H1' if d.month <= 6 else 'H2'}"


def _stars(s):
    return None if len(s) == 0 else round(float(s.mean()), 2)


def get_review_evidence(business_id):
    """A varied set of pre-cutoff reviews and simple review statistics for the memo."""
    df = load_reviews(business_id)
    result = {"business_id": business_id, "as_of": f"{config.CUTOFF:%Y-%m-%d}",
              "reviews_found": _total_reviews(df) if len(df) else 0}
    if df.empty:
        return {**result, "note": "No reviews on or before the cutoff."}

    pool = df.tail(POOL_SIZE).reset_index(drop=True)
    chosen = {}  # review_id -> list of reasons, in the order they were picked

    def pick(review_ids, reason):
        for rid in review_ids:
            chosen.setdefault(rid, []).append(reason)

    pick(pool["review_id"].iloc[::-1].head(N_LATEST), "latest")

    sims = _embed(pool) @ np.stack(list(_theme_vectors().values())).T
    themes = {}
    for j, theme in enumerate(_theme_vectors()):
        order = np.argsort(-sims[:, j])
        pick(pool["review_id"].iloc[order[:N_PER_THEME]], theme)
        touches = sims[:, j] >= THEME_THRESHOLDS[theme]
        themes[theme] = {"reviews_touching_theme": int(touches.sum()),
                         "average_stars_of_those": _stars(pool.loc[touches, "stars"])}

    # Windows start the day after (cutoff - n months), so they hold exactly n months.
    window_start = _end_of_day(config.CUTOFF - pd.DateOffset(months=WARNING_WINDOW_MONTHS))
    recent = df[df["date"] >= window_start]
    flags = recent["text"].map(_warnings)
    # astype(bool): with no recent reviews the mask is empty and untyped, and pandas
    # would read it as column labels instead of a row filter.
    flagged = recent[flags.map(bool).astype(bool)]
    warning_counts = pd.Series([w for ws in flags for w in ws], dtype=object).value_counts()
    for rid, ws in zip(flagged["review_id"].iloc[::-1].head(MAX_WARNING_REVIEWS),
                       flags[flagged.index].iloc[::-1]):
        pick([rid], "warning sign: " + ", ".join(ws))

    by_id = df.set_index("review_id")
    reviews = []
    for rid, reasons in sorted(chosen.items(), key=lambda kv: by_id.loc[kv[0], "date"],
                               reverse=True):
        r = by_id.loc[rid]
        text = r["text"] if len(r["text"]) <= MAX_REVIEW_CHARS else \
            r["text"][:MAX_REVIEW_CHARS] + " [...]"
        reviews.append({"date": f"{r['date']:%Y-%m-%d}", "stars": int(r["stars"]),
                        "chosen_because": reasons, "text": text})

    two_years = df[df["date"] >= _end_of_day(config.CUTOFF - pd.DateOffset(months=TREND_MONTHS))]
    trend = [{"period": p, "reviews": len(g), "average_stars": _stars(g["stars"])}
             for p, g in two_years.groupby(two_years["date"].map(_half_year))]

    return {
        **result,
        "themes_drawn_from": (f"the latest {len(pool)} reviews "
                              f"({pool['date'].min():%Y-%m-%d} to {pool['date'].max():%Y-%m-%d})"),
        "star_rating_by_half_year": trend,
        "themes": themes,
        "warning_signs_last_12_months": {
            "reviews_checked": len(recent),
            "reviews_with_a_warning_sign": len(flagged),
            "by_type": {k: int(v) for k, v in warning_counts.items()},
            "note": "Keyword matches; read the review to confirm what it actually says.",
        },
        "reviews_shown": len(reviews),
        "reviews": reviews,
    }


if __name__ == "__main__":
    config.MODELS_DIR.mkdir(exist_ok=True)
    lookup = build_lookup()
    print(f"Saved {LOOKUP_PATH}: {len(lookup):,} reviews of "
          f"{lookup['business_id'].nunique():,} restaurants")
    build_theme_vectors()
    print(f"Saved {THEME_VECTORS_PATH}: themes {', '.join(THEMES)}")
