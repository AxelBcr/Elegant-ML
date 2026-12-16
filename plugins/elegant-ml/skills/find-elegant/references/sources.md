# Sources: where and how to search, and how to verify

Checked in December 2026. Endpoints and limits change: when a call fails in a way this file does not explain, read
the linked documentation and note the change in your report.

## Contents

1. arXiv
2. Citation graphs: Semantic Scholar, OpenAlex
3. From paper to code and benchmarks
4. Kaggle top solutions
5. Theory: free books and classic results
6. GitHub
7. Verification
8. What needs the user's permission

## 1. arXiv

Export API: `https://export.arxiv.org/api/query` (Atom XML). [Manual](https://info.arxiv.org/help/api/user-manual.html),
[terms](https://info.arxiv.org/help/api/tou.html).

| Item | Use |
|---|---|
| Parameters | `search_query`, `id_list`, `start` (0-based), `max_results` |
| Field prefixes | `ti`, `au`, `abs`, `cat`, `co`, `jr`, `all` |
| Operators | `AND`, `OR`, `ANDNOT`, parentheses, `"phrase"` (URL-encode: `%22`, `%28`, `%29`, space as `+`) |
| Dates | `submittedDate:[202401010000+TO+202612312359]` |
| Sorting | `sortBy=relevance\|lastUpdatedDate\|submittedDate`, `sortOrder=ascending\|descending` |
| Limits | one request every 3 seconds, one connection at a time; at most 2000 results per call; refine any query above 1000 results |

Example: `search_query=abs:%22quantile+regression%22+AND+abs:inventory+AND+cat:stat.ML&sortBy=relevance&max_results=50`.

Categories worth filtering on: `stat.ML`, `cs.LG`, `cs.AI`, `cs.IR`, `math.OC`, `eess.SY`, `stat.ME`, `stat.AP`,
`stat.CO`, `math.ST`, `math.PR`, `econ.EM`, `q-fin.*` ([taxonomy](https://arxiv.org/category_taxonomy)). There is
no forecasting or operations-research category: search those by keyword across `stat.ME`, `stat.AP`, `cs.LG` and
`math.OC`.

Reading a paper: `https://arxiv.org/abs/<id>` (metadata, versions, withdrawal notices),
`https://arxiv.org/html/<id>v<N>` (HTML, missing for some papers), `https://arxiv.org/pdf/<id>`, or Markdown at
`https://huggingface.co/papers/<id>.md` when Hugging Face holds the paper's text (404 for some, such as 1905.03222).
Recency scans: `https://arxiv.org/list/<cat>/recent`. Quote numbers from the paper's own text and tables. A page
read through a fetch helper can come back summarised: ask for the exact sentence or table row holding each number,
quoted verbatim, and treat a number that only appears in a summary as unlocated.

## 2. Citation graphs

**Semantic Scholar** (`https://api.semanticscholar.org/graph/v1`, [API page](https://www.semanticscholar.org/product/api)):
the per-paper walk.

- `GET /paper/ARXIV:<id>?fields=title,year,citationCount,externalIds` resolves a paper (`DOI:`, `CorpusId:` work too).
- `GET /paper/ARXIV:<id>/references?fields=title,year&limit=100`: what it builds on.
- `GET /paper/ARXIV:<id>/citations?fields=title,year,contexts,intents,isInfluential&limit=100`: who cites it and
  why; `contexts` holds the citing sentences, which often say "we could not reproduce" or "improves on".
- `GET /paper/search/bulk?query=...` supports `+` (AND), `|` (OR), `-` (NOT), `"phrase"`, sorting by
  `citationCount`.
- Unauthenticated calls share a public pool and can be throttled (HTTP 429): back off and retry slowly.

**OpenAlex** (`https://api.openalex.org`, [filters](https://help.openalex.org/api/filtering/)): counting, filtering,
retraction flags. `filter=cites:<work id>` lists citing works; `filter=ids.arxiv:<id>` finds a paper;
`is_retracted` flags retractions (add `include_pulled=true`, since retracted works are hidden by default). Keyless use
has a small daily budget; an API key requires the user's email, so ask first.

## 3. From paper to code and benchmarks

Papers with Code closed in July 2025; its domain redirects to Hugging Face.

- `GET https://huggingface.co/api/papers/<arxiv id>`: metadata, with `githubRepo` when a repository is linked.
- `GET https://huggingface.co/api/papers/search?q=<text>` (q up to 250 characters).
- `https://paperswithcode.co/`: Hugging Face's revival of tasks, methods and benchmark tables; its numbers are partly
  machine-extracted, so check each one in the paper.
- `https://huggingface.co/pwc-archive`: the frozen Papers with Code snapshot (evaluation tables, paper-code links).

## 4. Kaggle top solutions

- **Index first**: [kaggle.farid.one](https://kaggle.farid.one/) lists winning solutions for hundreds of competitions,
  each marked curated or needing review. Filter by the problem type, then open the solutions.
- **Write-ups** live at `https://www.kaggle.com/competitions/<slug>/writeups/<title-slug>` (older ones in the
  competition's discussion threads). Kaggle pages render with JavaScript: a plain HTTP fetch returns an empty
  shell. Read them with a browser tool when one is available. Without one, use the winner's linked GitHub
  repository, paper or blog post, and mark the write-up itself as unread.
- **Private leaderboard decides.** Report the private score, the out-of-fold (cross-validated) score and the public
  score; a claim with a public score only is labelled "public-LB only". A margin over the strong baseline must exceed
  the noise of the private split; large rank flips between public and private are mostly noise on small splits
  ([Roelofs et al. 2019](https://papers.neurips.cc/paper_files/paper/2019/hash/ee39e503b6bedf0c98c388b7e8589aca-Abstract.html)).
- **Forecasting competitions overview**: [Bojer and Meldgaard](https://arxiv.org/abs/2009.07701) review six Kaggle
  forecasting competitions (global models and gradient boosting did well).
- **Credentials**: the `kaggle` CLI, competition and dataset downloads, and the Meta Kaggle dataset all need the
  user's Kaggle account. Ask first.

## 5. Theory: free books and classic results

| Book | Free URL |
|---|---|
| James, Witten, Hastie, Tibshirani, ISL | https://www.statlearning.com/ |
| Hastie, Tibshirani, Friedman, ESL | https://hastie.su.domains/ElemStatLearn/ |
| Efron, Hastie, Computer Age Statistical Inference | https://hastie.su.domains/CASI/ |
| Hyndman, Athanasopoulos, Forecasting: Principles and Practice (3rd ed.) | https://otexts.com/fpp3/ |
| Boyd, Vandenberghe, Convex Optimization | https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf |
| Powell, Sequential Decision Analytics and Modeling (2nd ed.) | https://warrenpowell.org/sdamodeling |
| Bertsekas, A Course in Reinforcement Learning (2nd ed.) | https://web.mit.edu/dimitrib/www/RLCOURSECOMPLETE%202ndEDITION.pdf |
| Murphy, Probabilistic Machine Learning, books 1 and 2 | https://probml.github.io/pml-book/ |
| Sutton, Barto, Reinforcement Learning (2nd ed.) | http://incompleteideas.net/book/the-book-2nd.html |
| Shalev-Shwartz, Ben-David, Understanding Machine Learning | https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/ |
| Gelman et al., Bayesian Data Analysis (3rd ed.) | http://www.stat.columbia.edu/~gelman/book/ |
| Higham, An algorithmic introduction to numerical simulation of SDEs (SIAM Review 2001) | https://epubs.siam.org/doi/10.1137/S0036144500378302 |

Classic results that often make a solution elegant (the shapes they produce are in the `elegant-ml` skill's
`references/patterns.md`):

| Result | When it applies | Reference |
|---|---|---|
| Newsvendor critical fractile $F^{-1}\big(c_u/(c_u+c_o)\big)$ | one-period order under asymmetric costs | Arrow, Harris, Marschak 1951; [Qin et al. 2011](https://www.sciencedirect.com/science/article/pii/S0377221710008040) (review) |
| Pinball loss elicits the quantile | forecasts that feed an asymmetric-cost decision | [Gneiting 2011](https://www.sciencedirect.com/science/article/pii/S0169207010000063) |
| Strictly proper scoring rules | scoring probabilistic forecasts | [Gneiting, Raftery 2007](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf) |
| Bellman optimality, dynamic programming | sequential decisions with a known transition | Bertsekas and Powell above |
| Little's law $L = \lambda W$ | any stable queue or inventory flow | [Little 1961](https://pubsonline.informs.org/doi/10.1287/opre.9.3.383) |
| Central limit theorem, delta method | error bars for smooth functions of means | Wasserman, All of Statistics |
| Bootstrap | uncertainty without a closed form | [Efron 1979](https://projecteuclid.org/journals/annals-of-statistics/volume-7/issue-1/Bootstrap-Methods--Another-Look-at-the-Jackknife/10.1214/aos/1176344552.full) |
| Extreme value theory (peaks over threshold, generalised Pareto) | tail risk, rare maxima | [Pickands 1975](https://projecteuclid.org/journals/annals-of-statistics/volume-3/issue-1/Statistical-Inference-Using-Extreme-Order-Statistics/10.1214/aos/1176343003.full) |
| Power laws, fitted and tested | heavy tails, Zipf-like popularity | [Clauset, Shalizi, Newman](https://arxiv.org/abs/0706.1062) |
| James-Stein shrinkage | three or more means estimated together | [Efron, Morris 1977](https://www.scientificamerican.com/article/steins-paradox-in-statistics) |
| Conformal coverage guarantee | distribution-free intervals under exchangeability | [Angelopoulos, Bates](https://arxiv.org/abs/2107.07511); [CQR](https://arxiv.org/abs/1905.03222) |
| Kalman filter | linear-Gaussian state estimation | [Kalman 1960](https://www.cs.yale.edu/homes/yry/readings/general/Kalman1960.pdf) |
| Euler-Maruyama and exact OU transitions | simulating a fitted diffusion | Higham 2001 above |
| Kelly criterion | growth-optimal sizing of repeated bets | [Kelly 1956](https://vtda.org/pubs/BSTJ/vol35-1956/articles/bstj35-4-917.pdf) |

## 6. GitHub

- **Repository search** works without login ([qualifiers](https://docs.github.com/en/search-github/searching-on-github/searching-for-repositories)):
  `in:readme`, `in:description`, `topic:`, `language:Python`, `stars:>N`, `pushed:>YYYY-MM-DD`, `archived:false`.
  Example: `"conformalized quantile" in:readme language:Python archived:false stars:>20`. The REST endpoint allows
  10 unauthenticated requests per minute.
- **Code search** needs a logged-in account (web and API): ask the user before using it or `gh`.
- **Signals that a repository reproduces a paper**: it is the one linked from the paper or its Hugging Face page and
  belongs to the authors; dependencies pinned in a lock file; tests or CI; a results table that matches the paper's,
  with the command and seeds; "cannot reproduce" issues absent or answered; independent reimplementations agree.
  The ML Reproducibility Checklist of [Pineau et al.](https://jmlr.org/papers/v22/20-303.html) and the ML Code
  Completeness Checklist of Papers with Code (https://github.com/paperswithcode/releasing-research-code) list what a
  release should contain.

## 7. Verification

For each candidate, fill one row:

| Check | How |
|---|---|
| Numbers match the source | re-read the paper's own table; confirm metric, split, horizon, seed count |
| Baseline strength | was the strongest reasonable baseline run, and tuned with the same budget? |
| Leakage and split | time-ordered splits for time series; no test data in features or tuning ([Kapoor, Narayanan](https://reproducible.cs.princeton.edu/); time-series pitfalls in [Hewamalage et al.](https://arxiv.org/abs/2203.10716)) |
| Retraction or withdrawal | arXiv abs page; OpenAlex `is_retracted`; Crossref `filter=update-type:retraction` |
| Independent replication | [ML Reproducibility Challenge](https://reproml.org/proceedings), [ReScience C](https://rescience.github.io/), TMLR "[Re]" reports, citing sentences from Semantic Scholar |
| Reviews | public OpenReview forum pages (the OpenReview API needs an account: ask) |
| Kaggle evidence | private-leaderboard score and its margin over the strong baseline |
| Code | linked repository and its reproduction signals |

Mark each candidate `verified` (numbers located, baseline strong, no red flag), `partly verified` (with the open
check named) or `unverified` (with the reason).

Reality checks that show how often claimed gains vanish against tuned simple baselines: recommender systems
([Ferrari Dacrema et al. 2019](https://arxiv.org/abs/1907.06902); [Rendle et al. 2020](https://arxiv.org/abs/2005.09683)),
time-series forecasting ([Zeng et al. 2022](https://arxiv.org/abs/2205.13504)), metric learning
([Musgrave et al. 2020](https://arxiv.org/abs/2003.08505)), tabular deep learning
([Grinsztajn et al. 2022](https://arxiv.org/abs/2207.08815)).

## 8. What needs the user's permission

- Kaggle CLI, Kaggle data downloads, Meta Kaggle.
- GitHub code search and `gh` calls under the user's account.
- An OpenAlex API key (it needs the user's email) and the OpenReview API.
- Any paid API or service.
