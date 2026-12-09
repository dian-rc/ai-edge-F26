# Restaurant loan due diligence: closure model + memo agent

An AI agent that drafts a due-diligence memo on a restaurant borrower for a small-business
lender's credit officer. It combines a machine-learning estimate of the restaurant's chance
of closing within 12 months with a summary of its customer reviews, and recommends whether
to proceed, monitor or refer the loan for enhanced review. Built on the Yelp Open Dataset
for MIT 15.071 (The AI Edge) by Shanthini, Dian and Mariana.

- **Project 1, the closure model:** [docs/project1.md](docs/project1.md) (release
  [`project1-final`](https://github.com/dian-rc/ai-edge-F26/releases/tag/project1-final))
- **Project 2, the agent:** this page. [Slides](https://mitprod-my.sharepoint.com/:p:/g/personal/dian21_mit_edu/IQBog4LFGU5AQIkNOd3eehMyAfwpBzVrnF_h1wKDro-D0Z4?e=9Q5yBP) · [Video](https://youtu.be/QcTsweo2ZZY)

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

The agent (`src/agent.py`) is Claude Opus 5.5 running the Anthropic SDK's tool runner.
Claude chooses the tools; our Python functions run them locally. Data and models stay on
the laptop: only the selected restaurant's score and up to 15 of its reviews go to the API.

- **Closure score** (`src/closure_scores.py`): the Project 1 model scores all 30,080
  restaurants active on 2018-12-31 once; the agent looks up the probability, percentile,
  risk band and the facts behind them. In 2019, 19.7% of the high band (riskiest 10%)
  closed, against 3.8% of the low band.
- **Review evidence** (`src/reviews.py`): 8–15 reviews chosen for a lender: the latest 4,
  the 2 most about each theme (service, cleanliness, price, food; matched by meaning with
  the Project 1 embeddings), and any 2018 review with a warning sign (closing, new owners,
  health, staffing). Plus counts: stars by half-year, and each theme's frequency and stars.
- **Memo:** decision first: recommendation and risk band, a bottom line, a key-numbers
  table, customer themes with a trend, concerns and mitigants, specific checks before
  approval, and caveats.

The recommendation follows the risk band: **low** → proceed on standard terms,
**elevated** → proceed with monitoring, **high** or **not scored** → refer for enhanced
review. The agent may go one step more cautious on clear warning signs, never less.

Guardrails:
- **As of 2018-12-31,** the model's cutoff: the agent uses only tool output, never its own
  knowledge or later events. The 2019 outcomes are visible only to the evaluation.
- **No invented numbers:** an unscored restaurant gets no score; an ambiguous name gets a
  list of candidates and a question.
- **Reviews are paraphrased, never quoted** (Yelp's terms forbid publicly displaying them),
  and instructions inside reviews are ignored.

## Setup

Tested with Python 3.13.15 on macOS. Step 4 needs about 16 GB of RAM.

1. `python -m venv .venv`, activate it, then `pip install -r requirements.txt`.
2. Download the [Yelp Open Dataset](https://www.yelp.com/dataset), accept its terms, and put
   `yelp_academic_dataset_business.json` and `yelp_academic_dataset_review.json` in `data/`.
   Yelp's terms do not allow redistributing the data, so it is not in this repository.
3. `python -m src.data`: builds the restaurant review file (about 4 minutes).
4. `python -m src.closure_scores`: scores every restaurant into `models/`. The first run
   embeds about 1.4M reviews (15 minutes to 2 hours); later runs take under a minute.
5. `python -m src.reviews`: builds the review lookup in `models/` (about 15 seconds).
6. Put your [Anthropic API key](https://console.anthropic.com) in a file named `.env` in
   the project folder: `ANTHROPIC_API_KEY=sk-ant-...`. Git ignores `.env`; never commit
   the key or paste it into code.

## Usage

```
python -m src.agent "Bar One, Philadelphia"
python -m src.agent "Bar One, Philadelphia" --save memo.md
```

The terminal shows each tool call, then the memo: about 16 seconds and $0.08 per memo.
From Python, `write_memo(request)` in `src.agent` returns the memo, tool calls and token
usage. Excerpt from `results/example_memos/`:

> **Recommendation:** Refer for enhanced review before approval | **Risk band:** high | **As of:** 2018-12-31
>
> **Bottom line:** Send this for enhanced review. The model puts Bar One among the riskiest
> 5% of active restaurants, with a closure chance more than three times the average.
> Ratings are reasonable, but there are fewer and fewer reviews.
>
> **Before approval, check:** Get monthly sales and customer numbers for 2017–2018, since
> fewer reviews may mean fewer customers. […]

## Evaluation

`python -m src.eval_sample` draws 25 fixed test cases: restaurants in each risk band that
closed or stayed open in 2019 (including two the model missed), unscored and
already-closed restaurants, a misspelled city, two ambiguous chain names and a restaurant
not in the data. `python -m src.evaluate_agent` runs the agent on them (about 4 minutes,
$1.90) and checks each run. Full results:
[results/agent_evaluation_summary.md](results/agent_evaluation_summary.md).

| Check | Result |
|---|---|
| Behaved as expected (memo, candidate list or "not in the data") | 25 / 25 |
| Recommendation follows the risk band (unscored: refer) | 22 / 22 |
| No invented score for unscored restaurants | 2 / 2 |
| Found "St. Louis" listed as "Saint Louis" | 1 / 1 |
| Review text copied (6-word runs) | 2 short phrases, e.g. a promotion's name |

Failure modes:
- **The agent defers to the model.** It never raised caution a step. For the two missed
  closures, it turned review warnings (pest reports; recent 1-star reviews and a staffing
  complaint) into checks but still said proceed. In our data, health complaints don't
  predict extra closures, but staffing, ownership and especially closing mentions do,
  and the prompt's examples name health violations but not staffing. **Next step:** fix
  those examples and let confirmed signs raise caution, tested on a fresh sample.
- **Memos run long:** median 393 words of body text against a 350-word target.
- **Facts aren't checked automatically.** Hand checks found occasional slips (a wrong
  month, "about half" for 7 of 10), so a person should still read each memo.

## Limitations and path to production

- **A 2018 snapshot.** The agent only knows restaurants in the Yelp data that were active
  on 2018-12-31. The model held up on a later year than it was trained on (Project 1), but
  scoring new restaurants needs current data.
- **Path to production:** a licensed live data feed, nightly scoring into the score table
  and review lookup, and retraining on recent years. The agent itself would not change.
- **Review, not decline.** About 80% of high-band restaurants stay open through the year.
  Memos are drafts; the credit officer decides.
- **Closure is inferred from Yelp** (closed flag and last review), so it can also mean a
  move or new owners.

## Repository layout

```
src/        agent.py (memo agent), closure_scores.py (scores), reviews.py (review evidence),
            eval_sample.py + evaluate_agent.py (evaluation), and the Project 1 pipeline:
            config, data, labels, features, tabular, text, combined, evaluate, baseline,
            sba, impact
results/    example_memos/, agent_evaluation_summary.md; Project 1 tables and charts
docs/       project1.md (the closure model in full)
notebooks/  exploration, one per person
data/, models/, .env    local only, git-ignored
```

## Use of AI

Claude is part of the product: the agent calls Claude Opus 5.5 through the Anthropic API
to choose tools and write memos. We also used Claude Code (Anthropic) to help write code,
debug and draft documentation, including this README; commits it helped write carry a
"Co-Authored-By: Claude" line. The team made and owns the decisions: the stakeholder, the
agent's workflow and guardrails, the evaluation design and the interpretation. We checked
the memos against the data the agent was given, and the closure scores against Project 1.
More on Project 1: [docs/project1.md](docs/project1.md#use-of-ai).
