# Restaurant loan due diligence: closure model + memo agent

An AI agent that drafts a due-diligence memo on a restaurant borrower for a small-business
lender's credit officer. It combines a machine-learning estimate of the restaurant's chance
of closing within 12 months with a summary of what its customers say, and recommends
whether to proceed, monitor or refer the loan for enhanced review. Built on the Yelp Open
Dataset for MIT 15.071 (The AI Edge) by Shanthini, Dian and Mariana.

- **Project 1, the closure model:** [docs/project1.md](docs/project1.md) (release
  [`project1-final`](https://github.com/dian-rc/ai-edge-F26/releases/tag/project1-final))
- **Project 2, the agent:** this page. Slides: _TODO link_ · Video: _TODO link_

## How it works

```mermaid
flowchart LR
    U[Credit officer<br/>restaurant + city] --> A[Agent<br/>Claude Opus 5.5]
    A -->|1 find it| S[search_restaurants]
    A -->|2 risk| C[get_closure_score]
    A -->|3 reviews| R[get_review_evidence]
    A --> M[Credit memo<br/>+ recommendation]
    subgraph once [One-time setup runs]
        P[Project 1 model<br/>tabular + review text] --> T[(closure_scores.parquet)]
        Y[(Yelp reviews up to<br/>2018-12-31)] --> L[(review lookup +<br/>theme vectors)]
    end
    T --> S
    T --> C
    L --> R
```

The agent (`src/agent.py`) is Claude Opus 5.5 driven by the Anthropic SDK's tool runner.
Claude decides which tools to call, and our Python functions run them locally. The data
and models stay on the laptop; only the tool results for the restaurant in question (its
score and up to 15 reviews) are sent to the API.

- **Closure score** (`src/closure_scores.py`): the Project 1 model scores all 30,080
  restaurants active on 2018-12-31 once, and the agent looks scores up. The tool returns
  the probability, percentile, risk band and the facts behind them. In 2019, 19.7% of
  high-band restaurants (riskiest 10%) closed, against 3.8% in the low band.
- **Review evidence** (`src/reviews.py`): instead of the newest reviews only, the agent
  gets 8–15 chosen for a lender: the latest 4; the 2 most about each theme (service,
  cleanliness, price and value, food quality), found by meaning with the Project 1
  sentence embeddings; any 2018 review with a warning sign (closing, new owners, health,
  staffing; by keyword); and counts: stars by half-year, and theme frequency and stars.
- **Memo** (format in `src/agent.py`): decision first. The recommendation and risk band,
  a one-line bottom line, a key-numbers table, three or four customer themes with a trend,
  concerns and mitigants, two to four specific checks before approval, and caveats.

The recommendation follows the risk band: **low** → proceed on standard terms,
**elevated** → proceed with monitoring, **high** or **not scored** → refer for enhanced
review. The agent may go one step more cautious on clear warning signs, never less.

Guardrails:
- **As of 2018-12-31,** the model's cutoff. The agent uses only what the tools return,
  never its own knowledge of a restaurant or later events. The 2019 outcomes are available
  only to the evaluation, never to the agent.
- **No invented numbers.** For a restaurant the model did not score, the agent says so.
  For an ambiguous name, it lists the candidates and asks instead of guessing.
- **Reviews are paraphrased, never quoted,** because Yelp's dataset terms forbid publicly
  displaying reviews. Instructions inside reviews are ignored.

## Setup

Tested with Python 3.13.15 on macOS. Step 4 needs about 16 GB of RAM.

1. `python -m venv .venv`, activate it, then `pip install -r requirements.txt`.
2. Download the [Yelp Open Dataset](https://www.yelp.com/dataset), accept its terms, and put
   `yelp_academic_dataset_business.json` and `yelp_academic_dataset_review.json` in `data/`.
   The data is not in this repository: Yelp's terms do not allow redistribution.
3. `python -m src.data`: builds the restaurant review file (about 4 minutes).
4. `python -m src.closure_scores`: scores every restaurant into
   `models/closure_scores.parquet`. The first run embeds about 1.4M reviews (15 minutes
   to 2 hours, depending on the laptop); after that, under a minute.
5. `python -m src.reviews`: builds the review lookup and theme vectors in `models/`
   (about 15 seconds), so each review lookup takes under a second.
6. Create a key at [console.anthropic.com](https://console.anthropic.com) and put it in a
   file named `.env` in the project folder: `ANTHROPIC_API_KEY=sk-ant-...`. Git ignores
   `.env`, so never commit the key or paste it into code.

## Usage

```
python -m src.agent "Bar One, Philadelphia"
python -m src.agent "Bar One, Philadelphia" --save memo.md
```

The terminal shows each tool call, then the memo. A memo takes about 16 seconds and costs
about $0.08 in API usage. From Python, `write_memo(request)` in `src.agent` returns the
memo, the tool calls and the token usage; `recommendation_of(memo)` reads the
recommendation back. Excerpt of a memo in `results/example_memos/`:

> **Recommendation:** Refer for enhanced review before approval | **Risk band:** high | **As of:** 2018-12-31
>
> **Bottom line:** Refer for enhanced review. The model puts Bar One among the riskiest 5%
> of active restaurants. Its chance of closing within 12 months is more than three times
> the average. […]
>
> **Before approval, check:** A reviewer links ownership to a nearby restaurant. Confirm
> the legal owner, any guarantors, and whether the two businesses share finances. […]

## Evaluation

`python -m src.eval_sample` draws 25 fixed test cases (seeded): restaurants from each risk
band that closed or stayed open in 2019, including two the model missed (low band but
closed), unscored and already-closed restaurants, a city spelled differently from Yelp,
two ambiguous chain names and a restaurant that is not in the data.
`python -m src.evaluate_agent` runs the agent on all of them (about 4 minutes, $1.90) and
checks each run automatically. Results are in
[results/agent_evaluation_summary.md](results/agent_evaluation_summary.md):

| Check | Result |
|---|---|
| Behaved as expected (memo, candidate list, or "not in the data") | 25 / 25 |
| Recommendation follows the risk band | 22 / 22 |
| No invented score for unscored restaurants | 2 / 2 |
| Found "St. Louis" listed as "Saint Louis" | 1 / 1 |
| Review text copied (6-word runs) | 2 short phrases, e.g. a promotion's name |

Failure modes:
- **The agent defers to the model.** It never moved a recommendation one step more
  cautious. For the two missed closures it turned review warnings (pest reports; recent
  1-star reviews and a staffing complaint) into checks before approval, but still said
  proceed. Health complaints do not predict extra closures in our data, but staffing,
  ownership and especially closing mentions do. **Next step:** let those confirmed signs
  raise caution one step, tested on a fresh sample.
- **Memos run long:** median 437 words against a 350-word target.
- **Facts are not checked automatically.** Hand checks found occasional slips (a detail
  given the wrong month, "about half" for 7 of 10), so a person should still read the memo.

## Limitations and path to production

- **A 2018 snapshot.** Scores and reviews stop at 2018-12-31, and the agent only knows
  restaurants in the Yelp dataset that were active then. The model generalizes to later
  years (Project 1 tested it on a later year than it was trained on), but scoring a new
  restaurant needs current data.
- **Path to production:** a licensed live data feed (reviews and business details), nightly
  batch scoring into the score table and review lookup, and retraining on recent years
  before trusting the probabilities. The agent itself would not change.
- **The model supports review, not decline.** About 80% of high-band restaurants do not
  close within the year. Memos are drafts for a credit officer, who makes the decision.
- **Closure is inferred from Yelp** (closed flag and last review), so it can also mean a
  relocation or new owners.

## Repository layout

```
src/        agent.py (memo agent), closure_scores.py (scores and lookups),
            reviews.py (review evidence), eval_sample.py + evaluate_agent.py (evaluation),
            and the Project 1 pipeline: config, data, labels, features, tabular, text,
            combined, evaluate, baseline, sba, impact
results/    example_memos/, agent_evaluation_summary.md; Project 1 tables and charts
docs/       project1.md (the closure model in full)
notebooks/  exploration, one per person
data/, models/, .env    local only, git-ignored
```

## Use of AI

Claude is part of the product: the agent calls Claude Opus 5.5 through the Anthropic API
to choose tools and write memos. We also used Claude Code (Anthropic) to help write and
modify code, debug, and draft documentation, including this README. Commits it helped write
carry a "Co-Authored-By: Claude" line. The team made and owns the decisions: the
stakeholder, the agent's workflow and guardrails, the evaluation design, and the
interpretation. We checked the agent's memos against the data it was given, and the
closure scores against the Project 1 results. More detail on Project 1 is in
[docs/project1.md](docs/project1.md#use-of-ai).
