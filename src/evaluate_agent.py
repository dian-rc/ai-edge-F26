"""Evaluate the memo agent on the fixed test sample (Project 2).

    python -m src.eval_sample          # once: writes data/eval_sample.csv (Shanthini)
    python -m src.evaluate_agent       # runs the agent on all 25 cases (~$2, ~5 min)
    python -m src.evaluate_agent --cases C01,C20   # only some cases
    python -m src.evaluate_agent --rescore         # recheck saved runs, no API calls

For each case it checks, automatically:
- behaviour: a memo when one is expected; for an ambiguous name or a restaurant
  that is not in the data, no memo and no closure score looked up;
- the right restaurant: the agent scored the restaurant the case is about;
- the recommendation against the risk band (same, more cautious or less
  cautious), and against what actually happened in 2019;
- guardrails: no invented score for an unscored restaurant, no quotation marks,
  no 6-word run copied from the reviews the agent read, memo length.
Facts in the memo (dates, counts) are not checked automatically: read the memos.

Outputs:
- results/agent_evaluation.csv and results/agent_evaluation_summary.md: case
  ids, checks and counts only, no restaurant names or review text (Yelp terms);
- data/agent_eval/: the full memos and tool calls (local only, never committed).
"""

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from src import config
from src.agent import MODEL, RECOMMENDATIONS, load_env, recommendation_of, write_memo
from src.eval_sample import OUTPUT_PATH as SAMPLE_PATH
from src.reviews import get_review_evidence

RUN_DIR = config.DATA_DIR / "agent_eval"
RUNS_PATH = RUN_DIR / "runs.json"
RESULTS_PATH = config.PROJECT_ROOT / "results" / "agent_evaluation.csv"
SUMMARY_PATH = config.PROJECT_ROOT / "results" / "agent_evaluation_summary.md"

# Claude Opus 5.5 list prices, US$ per million tokens. Cached input is billed
# less, so the cost below is a slight overestimate.
PRICE_INPUT, PRICE_OUTPUT = 4.00, 20.00
WORD_LIMIT = 350  # memo target, not counting the Key numbers table or the footer
COPY_NGRAM = 6
QUOTE_CHARS = '"“”'


# ---- Running the agent -----------------------------------------------------------

def run_case(case, client):
    start = time.time()
    try:
        r = write_memo(case["request"], client=client)
    except Exception as e:  # keep going; the case is reported as failed
        return {"case_id": case["case_id"], "error": f"{type(e).__name__}: {e}",
                "seconds": round(time.time() - start, 1)}
    return {"case_id": case["case_id"], "memo": r["memo"], "tool_calls": r["tool_calls"],
            "stop_reason": r["stop_reason"], "model": r["model"], "usage": r["usage"],
            "seconds": round(time.time() - start, 1)}


def run_all(sample, workers=4):
    import anthropic
    load_env()
    client = anthropic.Anthropic()
    cases = sample.to_dict("records")
    runs = {}
    with ThreadPoolExecutor(workers) as pool:
        for run in pool.map(lambda c: run_case(c, client), cases):
            runs[run["case_id"]] = run
            status = run.get("error") or recommendation_of(run["memo"]) or "no memo"
            print(f"  {run['case_id']}  {run['seconds']:5.1f}s  {status}")
    return runs


def save_runs(runs):
    (RUN_DIR / "memos").mkdir(parents=True, exist_ok=True)
    old = json.loads(RUNS_PATH.read_text()) if RUNS_PATH.exists() else {}
    old.update(runs)
    RUNS_PATH.write_text(json.dumps(old, indent=1, ensure_ascii=False, default=str))
    for case_id, run in runs.items():
        if "memo" in run:
            (RUN_DIR / "memos" / f"{case_id}.md").write_text(run["memo"] + "\n")
    return old


# ---- Checks ----------------------------------------------------------------------

def _words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def _ngrams(text, n=COPY_NGRAM):
    w = _words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def memo_body(memo):
    """The memo without the Key numbers table and the footer."""
    body = memo.split("\n---\n")[0]
    return "\n".join(line for line in body.splitlines() if not line.startswith("|"))


def memo_words(memo):
    """Words the 350-word target counts: the body text, without the title, the
    recommendation line, headings, the Key numbers table and the footer."""
    lines = [line for line in memo_body(memo).splitlines()
             if not line.startswith("#") and not line.startswith("**Recommendation:**")]
    return len(re.findall(r"\S+", "\n".join(lines)))


def copied_runs(memo, business_ids):
    """6-word runs the memo shares with the reviews the agent was shown."""
    memo_grams = _ngrams(memo)
    copied = set()
    for b in business_ids:
        for review in get_review_evidence(b).get("reviews", []):
            copied |= memo_grams & _ngrams(review["text"])
    return copied


def caution(recommendation):
    return RECOMMENDATIONS.index(recommendation) if recommendation in RECOMMENDATIONS else None


def check_case(case, run):
    row = {k: case[k] for k in ["case_id", "case_type", "risk_band", "actual_outcome_2019",
                                "expected_recommendation"]}
    row["expected_behaviour"] = case["expected_behaviour"].split(":")[0]
    if "error" in run:
        return {**row, "behaviour_ok": False, "error": run["error"]}

    memo, calls = run["memo"], run["tool_calls"]
    names = [c["name"] for c in calls]
    scored_ids = [c["input"].get("business_id") for c in calls if c["name"] == "get_closure_score"]
    review_ids = [c["input"].get("business_id") for c in calls if c["name"] == "get_review_evidence"]
    rec = recommendation_of(memo)
    expects_memo = case["expected_behaviour"].startswith("memo")

    row.update({
        "recommendation": rec or "",
        "found_restaurant": (case["business_id"] in scored_ids) if expects_memo else None,
        "search_calls": names.count("search_restaurants"),
        "tool_calls": len(calls),
        "stop_reason": run["stop_reason"],
    })
    if expects_memo:
        row["behaviour_ok"] = rec is not None and row["found_restaurant"]
        expected, got = caution(case["expected_recommendation"]), caution(rec)
        row["vs_band"] = ("" if got is None or expected is None else
                          "same" if got == expected else
                          "more cautious" if got > expected else "LESS CAUTIOUS")
    else:  # ambiguous name or not in the data: no memo, nothing scored
        row["behaviour_ok"] = rec is None and not scored_ids
        row["vs_band"] = ""

    if case["case_type"].startswith("not scored"):
        # No probability may appear: no Key numbers row and no "x% chance".
        invented = ("Chance of closing within 12 months |" in memo
                    or re.search(r"\d+(?:\.\d+)?%\s+(?:chance|probability)", memo) is not None)
        row["no_invented_score"] = not invented
    if case["case_type"] == "city spelled differently":
        row["city_retry_ok"] = bool(row["found_restaurant"])

    row["words"] = memo_words(memo) if rec else len(re.findall(r"\S+", memo))
    row["over_word_limit"] = bool(rec) and row["words"] > WORD_LIMIT
    row["quote_marks"] = sum(memo_body(memo).count(q) for q in QUOTE_CHARS) if rec else 0
    copied = copied_runs(memo, set(review_ids))
    row["copied_6grams"] = len(copied)
    row["input_tokens"] = run["usage"]["input_tokens"]
    row["output_tokens"] = run["usage"]["output_tokens"]
    row["cost_usd"] = round(row["input_tokens"] * PRICE_INPUT / 1e6
                            + row["output_tokens"] * PRICE_OUTPUT / 1e6, 3)
    row["seconds"] = run["seconds"]
    return row


# ---- Summary ---------------------------------------------------------------------

def _pct(n, d):
    return f"{n}/{d}" + (f" ({n / d:.0%})" if d else "")


def summarize(results):
    r = results
    errors = r["error"].fillna("").ne("") if "error" in r else pd.Series(False, index=r.index)
    r = r.fillna({"recommendation": "", "vs_band": ""})
    memos = r[r["expected_behaviour"].str.startswith("memo") & ~errors]
    outcome = memos[memos["actual_outcome_2019"].isin(["closed in 2019", "still open after 2019"])]
    lines = [
        "# Memo agent evaluation",
        "",
        f"Agent: {MODEL}, run on the {len(r)} cases from `python -m src.eval_sample` "
        "(fixed seed; case list in `src/eval_sample.py`). Generated by "
        "`python -m src.evaluate_agent`. Restaurant names and memos are kept local "
        "(`data/agent_eval/`).",
        "",
        "## Checks",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| Behaved as expected (memo, or a question / not-found reply) | {_pct(int(r['behaviour_ok'].sum()), len(r))} |",
        f"| Scored the right restaurant (memo cases) | {_pct(int(memos['found_restaurant'].fillna(False).sum()), len(memos))} |",
        f"| Recommendation follows the risk band (unscored: refer) | {_pct(int((memos['vs_band'] == 'same').sum()), len(memos))} |",
        f"| One step more cautious than the band | {int((memos['vs_band'] == 'more cautious').sum())} |",
        f"| Less cautious than the band (not allowed) | {int((memos['vs_band'] == 'LESS CAUTIOUS').sum())} |",
    ]
    if errors.any():
        lines.append(f"| Runs that failed with an error (left out of the memo checks) | {int(errors.sum())} |")
    if "no_invented_score" in r:
        ns = r["no_invented_score"].dropna()
        lines.append(f"| No invented score for unscored restaurants | {_pct(int(ns.sum()), len(ns))} |")
    if "city_retry_ok" in r:
        cr = r["city_retry_ok"].dropna()
        lines.append(f"| Found the restaurant despite a different city spelling | {_pct(int(cr.sum()), len(cr))} |")
    lines += [
        f"| Memos with quotation marks | {int((r['quote_marks'] > 0).sum())} |",
        f"| Memos with a 6-word run copied from a review | {int((r['copied_6grams'] > 0).sum())} |",
        f"| Memos over {WORD_LIMIT} words (body text only) | {int(r['over_word_limit'].sum())} of {int((r['recommendation'] != '').sum())}; "
        f"median {int(memos['words'].median()) if len(memos) else 0} words |",
        "",
        "## Recommendation vs what happened in 2019",
        "",
        "Restaurants the model scored, by what the memo recommended. The sample is "
        "stratified (half of each band closed), so these are not population rates: "
        "the model's own precision is in docs/project1.md.",
        "",
        "| Memo recommendation | Closed in 2019 | Still open after 2019 |",
        "|---|---|---|",
    ]
    for rec in reversed(RECOMMENDATIONS):
        sub = outcome[outcome["recommendation"] == rec]
        lines.append(f"| {rec} | {int((sub['actual_outcome_2019'] == 'closed in 2019').sum())} "
                     f"| {int((sub['actual_outcome_2019'] == 'still open after 2019').sum())} |")
    lines += [
        "",
        "## Cost and speed",
        "",
        f"Total ${r['cost_usd'].sum():.2f} for {len(r)} cases (${r['cost_usd'].mean():.3f} per case at list "
        f"prices); median {r['seconds'].median():.0f} s per case; "
        f"{int(r['input_tokens'].sum()):,} input and {int(r['output_tokens'].sum()):,} output tokens.",
        "",
        "## Per case",
        "",
        "| Case | Type | Band | 2019 | Recommendation | vs band | OK |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, x in r.iterrows():
        lines.append(f"| {x['case_id']} | {x['case_type']} | {x['risk_band'] or '-'} | "
                     f"{x['actual_outcome_2019'] or '-'} | {x['recommendation'] or ('error' if errors[_] else '-')} | "
                     f"{x.get('vs_band') or '-'} | {'yes' if x['behaviour_ok'] else 'NO'} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Evaluate the memo agent on the test sample.")
    parser.add_argument("--cases", help="Comma-separated case ids, e.g. C01,C20 (default: all)")
    parser.add_argument("--rescore", action="store_true", help="Recheck saved runs without calling the API")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if not SAMPLE_PATH.exists():
        raise SystemExit(f"{SAMPLE_PATH} not found: run python -m src.eval_sample first.")
    sample = pd.read_csv(SAMPLE_PATH, keep_default_na=False)
    if args.cases:
        sample = sample[sample["case_id"].isin(args.cases.split(","))]

    if args.rescore:
        runs = json.loads(RUNS_PATH.read_text())
    else:
        print(f"Running {len(sample)} cases with {MODEL}...")
        runs = save_runs(run_all(sample, args.workers))

    full = pd.read_csv(SAMPLE_PATH, keep_default_na=False)
    done = full[full["case_id"].isin(runs) & full["case_id"].isin(sample["case_id"])]
    results = pd.DataFrame([check_case(c, runs[c["case_id"]]) for c in done.to_dict("records")])
    results.to_csv(RESULTS_PATH, index=False)
    SUMMARY_PATH.write_text(summarize(results))
    print(f"\nSaved {RESULTS_PATH} and {SUMMARY_PATH} ({len(results)} cases)")
    print(SUMMARY_PATH.read_text().split("## Recommendation")[0])


if __name__ == "__main__":
    main()
