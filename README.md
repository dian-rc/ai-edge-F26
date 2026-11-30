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
    A -->|3 reviews| R[get_recent_reviews]
    A --> M[Credit memo<br/>+ recommendation]
    subgraph once [One-time scoring run]
        P[Project 1 model<br/>tabular + review text] --> T[(closure_scores.parquet)]
    end
    T --> S
    T --> C
    Y[(Yelp reviews up to<br/>2018-12-31)] --> R
```

The agent (`src/agent.py`) is Claude Opus 5.5 driven by the Anthropic SDK's tool runner.
Claude decides which tools to call. Our Python functions run them locally, and the data
never leaves the laptop. The memo's recommendation follows the model's risk band:
**low** → proceed on standard terms, **elevated** → proceed with monitoring, **high**
(riskiest 10%) → refer for enhanced review.

Design choices:
- **Scores are precomputed.** The Project 1 model needs about 16 GB of RAM to fit, so
  `src/closure_scores.py` scores all 30,080 restaurants active on 2018-12-31 once, and the
  agent looks scores up instantly. In 2019, 19.7% of high-band restaurants closed, against
  3.8% in the low band. Average precision is 0.164, the same as in Project 1.
- **The agent works as of 2018-12-31,** the model's cutoff. It uses only what the tools
  return, never its own knowledge of a restaurant or later events. The 2019 outcomes are
  available only to the evaluation (`actual_outcome()`), never to the agent.
- **No invented numbers.** For a restaurant the model did not score, the agent says so and
  recommends enhanced review. For an ambiguous name, it lists the candidates and asks
  instead of guessing.
- **Reviews are paraphrased, never quoted.** Yelp's dataset terms forbid publicly
  displaying reviews.

> **TODO (Shanthini):** describe review retrieval once it replaces the placeholder
> `get_recent_reviews`, which currently returns the 10 latest reviews before the cutoff.
> **TODO (Dian):** describe the memo format once it replaces the placeholder `MEMO_FORMAT`.

## Setup

Tested with Python 3.13.15 on macOS.

1. `python -m venv .venv`, activate it, then `pip install -r requirements.txt`.
2. Download the [Yelp Open Dataset](https://www.yelp.com/dataset), accept its terms, and put
   `yelp_academic_dataset_business.json` and `yelp_academic_dataset_review.json` in `data/`.
   The data is not in this repository: Yelp's terms do not allow redistribution.
3. `python -m src.data`: builds the restaurant review file (about 4 minutes).
4. `python -m src.closure_scores`: scores every restaurant and saves
   `models/closure_scores.parquet`. It needs about 16 GB of RAM. The first run embeds about
   1.4M reviews (15 minutes to 2 hours, depending on the laptop); after that it takes
   under a minute.
5. Create a key at [console.anthropic.com](https://console.anthropic.com) and put it in a
   file named `.env` in the project folder: `ANTHROPIC_API_KEY=sk-ant-...`. Git ignores
   `.env`, so never commit the key or paste it into code.

## Usage

```
python -m src.agent "Bar One, Philadelphia"
python -m src.agent "Bar One, Philadelphia" --save memo.md
```

The terminal shows each tool call, then the memo. A memo takes about 15 seconds and costs
about $0.07 in API usage. From Python, `write_memo(request)` in `src.agent` returns the memo
plus the tool calls and token usage. Condensed from a memo in `results/example_memos/`:

> **Recommendation:** Refer for enhanced review before approval
> The model gives Bar One a 19.7% chance of closing within 12 months, against 5.8% for the
> average restaurant (95th percentile, high band). Reviews were mostly 4 to 5 stars through
> April 2018, but the two most recent were 2 and 3 stars, and new reviews have slowed sharply.

## Evaluation

> **TODO (Dec 5):** sample restaurants, how memos compare with what actually happened in
> 2019, successes and failure modes.

## Limitations and path to production

- **A 2018 snapshot.** Scores and reviews stop at 2018-12-31, and the agent only knows
  restaurants in the Yelp dataset that were active then. The model generalizes to new
  restaurants (Project 1 tested it on a later year than it was trained on), but scoring
  them needs current data.
- **Path to production:** a licensed live data feed (reviews and business details), nightly
  batch scoring into the score table, and retraining on recent years before trusting the
  probabilities. The agent itself would not change.
- **The model supports review, not decline.** About 80% of high-band restaurants do not
  close within the year. Memos are drafts for a credit officer, who makes the decision.
- **Closure is inferred from Yelp** (closed flag and last review), so it can also mean a
  relocation or new owners.

## Repository layout

```
src/        agent.py (memo agent), closure_scores.py (score table and lookups),
            and the Project 1 pipeline: config, data, labels, features, tabular, text,
            combined, evaluate, baseline, sba, impact
results/    example_memos/ (agent output); Project 1 tables and charts
docs/       project1.md (the closure model in full)
notebooks/  exploration, one per person
data/, models/, .env    local only, git-ignored
```

## Use of AI

Claude is part of the product: the agent calls Claude Opus 5.5 through the Anthropic API
to choose tools and write memos. We also used Claude Code (Anthropic) to help write and
modify code, debug, and draft documentation, including this README. Commits it helped write
carry a "Co-Authored-By: Claude" line. The team made and owns the decisions: the
stakeholder, the agent's workflow and guardrails, and the interpretation. We checked the
agent's memos against the data it was given, and the closure scores against the Project 1
results. More detail on Project 1 is in [docs/project1.md](docs/project1.md#use-of-ai).
