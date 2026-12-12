# review-sentiment-analysis

**Your star average says everything is fine. Your reviews say otherwise.**

This tool reads every customer review, tags what it is really about, and writes the monthly report a marketer can act on: what customers love, what is getting worse, which reviews need a reply today, and which lines are good enough to reuse in ads.

I built the original for an e-commerce store. This version runs on any review export and ships with synthetic sample data (a made-up online store), so you can try it in a minute without an API key.

## The problem

Review platforms give you a star average. It hides the most useful signal: customers who leave 4 or 5 stars and then complain in the text. "Love the product, shipping took two weeks" is a 5-star review and a shipping problem.

In the sample month, the average barely moved (**3.93★ → 3.85★**) while negative or mixed reviews went from **4 to 11**, and shipping damage complaints went from 1 to 5. Nobody reading the dashboard would have noticed.

![The sample month's report: sentiment mix, and five 4- and 5-star reviews whose text describes a problem](docs/monthly-report.png)

*The top of the report the sample data produces offline (`python3 -m reviews --labels sample/labels.jsonl report --month 2026-11`).*

## What it produces

From [`sample/report-2026-11.md`](sample/report-2026-11.md):

> **20 reviews** · average **3.85★** (▼ -0.08 vs 2026-10)
>
> Negative or mixed: **11** this month vs **4** in 2026-10.
>
> ### ⚠️ 5 high-star reviews with negative content
> - **R2002** (4★) _Product great, box wasn't_: The product made it but the box was soaked and torn open. Lucky it survived.
> - **R2013** (5★) _Slow, but worth it_: Shipping was slow and tracking never updated, but the products are perfect.
>
> | Theme | Positive mentions | Negative or mixed | Change in negatives |
> |---|---|---|---|
> | shipping_damage | 0 | 5 | +4 |
> | customer_service | 2 | 4 | +4 |

The full report also lists **reviews that need a reply** (high urgency, unanswered) and **quote-worthy lines** for social, email and ads.

It also drafts public replies into a checklist. Nothing is posted automatically: a person ticks `[x] approve`, edits and posts.

## How it works

```mermaid
flowchart LR
    A[Review export<br/>CSV] --> B[classify<br/>LLM tags each review]
    B --> C[(labels.jsonl<br/>cache)]
    C --> D[report<br/>monthly Markdown]
    C --> E[replies<br/>drafts for approval]
```

Each review gets four labels:

| Label | Values | Why it matters |
|---|---|---|
| `sentiment` | positive, neutral, mixed, negative | Judged from the words, **not** the stars |
| `themes` | your list, e.g. `shipping_damage`, `packaging`, `pricing` | Tells you *what* to fix, not just that something is wrong |
| `urgency` | low, medium, high | High means angry, broken product, or a chargeback threat |
| `quote_worthy` | true / false | Specific, vivid praise marketing can reuse |

### Two classification backends

| Backend | How it works | Set up |
|---|---|---|
| `claude` (default) | A prompt asks Claude for a JSON object, which is validated before it is saved | `pip install anthropic`, `ANTHROPIC_API_KEY` |
| `jev` | [TypeSafe's Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev), a "System One" model built for typed decisions. Each label is a typed question (a `Choice` for sentiment and urgency, a yes/no `Noul` for each theme and for quote-worthiness), all sent in one request. Answers come back typed with probabilities, so there is no JSON to repair, and each label also records Jev's confidence | `pip install typesafe-sdk`, `TYPESAFE_API_KEY` |

Both backends produce the same labels, so the report and replies do not care which one you used. Switch with `--backend jev` or `backend = "jev"` in the config.

Design choices worth noting:

- **Stars are shown to the model but it is told to judge the text.** That is what surfaces the "5 stars, 1-star words" reviews.
- **Themes come from a config file**, and anything the model invents outside that list is dropped, so the report stays comparable month to month. An answer whose themes are all invented is rejected rather than cached as "no themes".
- **Every label is validated before it is cached.** Sentiment and urgency must be one of the listed values, `quote_worthy` a real true/false (the string `"false"` is rejected, not read as true), and themes a list. A malformed answer is not guessed at: that review is skipped and retried next run. The cache is checked again whenever it is read, so an entry from an older version or a hand edit is dropped and re-classified instead of reaching a report.
- **Labels are cached by review id.** Re-running only pays for new reviews, and one bad answer skips that review instead of stopping the batch. Both commands print how many succeeded and failed, and exit with an error when every call failed (a wrong key, a model that's down). A replies run where every draft failed leaves the previous drafts file untouched.
- **Replies are drafts only.** A public reply in a brand's name needs a human.
- **A small, fast model tags; a stronger one writes replies.** Both are set in the config.

## Try it

Requires Python 3.11+.

```bash
git clone https://github.com/anaverse/review-sentiment-analysis
cd review-sentiment-analysis

# The report runs offline on the sample labels:
python3 -m reviews --labels sample/labels.jsonl report --month 2026-11
```

To run it on your own reviews:

```bash
pip install anthropic
export ANTHROPIC_API_KEY=...
cp config.example.toml config.toml        # describe your store and themes

python3 -m reviews --config config.toml --reviews my-reviews.csv classify
# or with Jev:  pip install typesafe-sdk && export TYPESAFE_API_KEY=... && ... classify --backend jev
python3 -m reviews --config config.toml --reviews my-reviews.csv report --month 2026-11 --out report.md
python3 -m reviews --config config.toml --reviews my-reviews.csv replies --min-rating 1
```

Your CSV needs these columns (any order, case-insensitive): `id`, `date`, `rating`, `title`, `body`, plus optional `author` and `replied` (yes/no). Most review platforms (Shopify review apps, Trustpilot, Google) export something you can map to these in a spreadsheet.

## Tests

```bash
python3 -m unittest discover -s tests
```

The tests replace the LLM with a stub, so they run offline. They cover answer validation, the label cache, mapping Jev's typed answers to labels, the drift check, the reply checklist and the failure counts and exit code, and check that the sample report is reproduced exactly.

## License

[MIT](LICENSE)
