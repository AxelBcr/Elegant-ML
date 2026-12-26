# Shop orders

Every trading evening, how much to order for each of 50 products. Orders reach the shelf 3 trading days later.

**The rule: keep 8 average days of sales in stock or on order, an average day being measured over the last 40 trading
days.** Tonight's order fills up to that level. Two numbers, tuned directly on cost: 1 per unit left at the end of a day,
19 per unit short.

On 161 evenings kept aside, June to December 2011, the rule cost 5.14 million against 7.50 million for the rule of thumb
"four average days": 32 percent less. **Nine tenths of that gain come from holding 8 days where the rule of thumb holds 4**:
the same rule of thumb at 8 days costs 5.37 million, and the rule is 4 percent under it. Boosted trees cost 4.87 million.
Intervals and conditions: [How good it is](#how-good-it-is). The sales are real (a UK gift shop, UCI Online Retail II).
**Stock and deliveries are simulated, on time and complete, and every cost on this page depends on that.**

## Start

You need [uv](https://docs.astral.sh/uv/) and, for the first two commands, internet. Type these in this folder:

```bash
uv sync                          # installs the locked versions
uv run shop fetch                # downloads the past sales (45 MB), checks them, prepares them: 2 minutes
uv run shop train                # tunes the rule: "version 1 in use: keep 8 average days, ..."
uv run shop replay 2011-12-09    # plays the real evenings from 1 June 2011 on, as if they were to come
```

The replay ends with the cost above, 5,135,811. It lives in its own folder, `replay/`, emptied each time; the shop's own
files are in `state/`, which a replay leaves alone. Try one evening in the shop, then take it out again:

```bash
cp replay/inbox/2011-06-01.csv state/inbox/
uv run shop evening 2011-06-01
uv run shop forget 2011-06-01
```

## Each evening

1. Export one line per product to `state/inbox/DAY.csv`, for instance `state/inbox/2011-06-01.csv`:

   ```
   day,product,sold,stock,on_order
   2011-06-01,85123A,62,410,180
   ```

   `sold`: units sold today. `stock`: units on the shelf after closing, negative when units are owed to customers.
   `on_order`: units ordered and still to arrive. Whole numbers, for all 50 products: their codes are in any file of
   `replay/inbox/`.
2. Run `uv run shop evening` (today) or `uv run shop evening DAY`, with the day written as 2011-06-01.
3. Order the column `ordered` of `state/orders/DAY.csv`.

A scheduler can run the command after the export. Exit code 0: the list comes from the rule, with or without alarms. Exit
code 1: read the message. `PROBLEM` comes with a fallback list; `REFUSED` writes no list, so repair first.

**Repairs.**

- *Tonight's file was wrong*: correct it and run the evening again. The new list replaces the old one. If the new file cannot
  be read, the log and the list stay as they were.
- *The file of a past evening was wrong*: correct it in `state/inbox/` and run that day again. Its sales and stock are
  corrected in the log; its order list stays as it was sent.
- *A wrong day was typed*: `uv run shop forget DAY` takes it out of the log.
- *An evening was skipped*: the next one then raises `LOOK stock or sold` and `LOOK on_order`, though its file is right.
  `forget` that one, then run both in order.

## What the messages mean

| Message | Meaning | First action |
|---|---|---|
| `PROBLEM: the list is a FALLBACK` | The file or the model could not be used. The list, marked `FALLBACK`, orders one average day of each product, so the shop can order anyway. | Repair what the line above names, then run `uv run shop evening DAY` again. |
| `column sold: '-200' for product ...` | The file breaks the contract; the column, value and product are named. | Correct the export, run the evening again. |
| `no usable model` | The model file is missing or damaged. | `uv run shop train`, then run the evening again. |
| `LOOK stock or sold`, `LOOK on_order` | Tonight's figures differ from last evening's stock, plus deliveries, minus sales. | Compare the delivery note and the export with `state/orders/`; correct the file, run the evening again. A late delivery also shows here, from about 330 units in all. |
| `NOTE stock not checked tonight` | That comparison needs last evening's stock and the order of 3 evenings ago. Usual on the first 3 evenings and after a fallback. | Look over the stock figures yourself. If an evening was a fallback, correct its file and run it again. On any other evening the log was lost: put back the last copy of `state/shop.db`. |
| `NOTE the log stopped on ...` | The log is older than the model in use, so evenings are lost. | Put back the last copy of `state/shop.db`. |
| `LOOK sold` | Over 20 evenings, total sales left the range 0.6 to 1.3 times the training average, or 5 products sell over 3 times theirs. The highest are named. | Compare these products with the till. A season or a promotion needs nothing: the rule follows sales by itself. |
| `ACT outcome: ranking` | Over 20 evenings, large sales no longer fall on the products with high levels: sales are probably written on the wrong codes. | Compare the codes of the last files in `state/inbox/` with the till. Correct each wrong file and run its day again. |
| `ACT outcome: ... fell short` | More than 12 percent of the orders of 20 evenings were too small. The share ran from 2 to 15 percent before the opening, 3 to 9 in the replay. | `uv run shop train`. |
| `REFUSED ... has changed since it was published` | The raw file is damaged; training stops. | Delete `data/online_retail_ii.zip`, then `uv run shop fetch`. |
| `REFUSED gate`, `REFUSED too few rows` | The new version was no better, or cannot be judged yet. The one in use stays. | Nothing. |
| `REFUSED ... is damaged` | The log cannot be read. | Put back the last copy of `state/shop.db`. Copy it every week. |
| `REFUSED ... close the program that holds the file` | Another program, often a spreadsheet, holds a file open. Nothing was logged. | Close it, run again. |

## Retrain, and go back

`uv run shop train` tunes a candidate on everything before the last 40 evenings, then compares costs on those 40. It takes
over only if it beats the rule of thumb and does at least as well as the version in use. Run it every six months, and when
an `ACT` message appears: over nine months, a rule tuned once cost 0.1 percent more than one tuned again each month
(`results/ageing.csv`). It needs 43 new evenings since the last version.

`uv run shop back` returns to the previous version. Each version is a file in `state/models/` that holds its settings, the
hash and dates of its data, the code commit and its gate costs.

The gate judges costs alone, so wrong sales in the log can pass it. If a version was made from them: correct these evenings,
then `back`. Correct first, because the next `train` can otherwise make the version you just left again. When the file of the
version in use is damaged, `back` cannot read where to return: `train` makes a new version.

## How good it is

| Cost, in millions | Validation, Sept 2010 to May 2011 | Test, June to Dec 2011 |
|---|---|---|
| Rule of thumb: 4 average days over 20 | 12.08 | 7.50 |
| **The rule delivered** | **8.47** (tuned each month) | **5.14** (tuned once) |
| Rule of thumb at 8 days (added after the test) | 8.64 | 5.37 |
| Boosted trees, best of six settings on validation | 8.20 | 4.87 |
| Rule of thumb minus rule, 90 percent interval | +3.62 (+2.44 to +4.71) | +2.37 (+1.77 to +3.25) |
| Rule of thumb at 8 days minus rule | +0.17 (-0.36 to +0.48) | +0.23 (+0.03 to +0.45) |
| Trees minus rule | -0.26 (-0.89 to +0.38) | -0.27 (-0.78 to -0.003) |

- **The choice.** `BAR.md`, committed first, keeps the trees only if they win beyond noise on validation. They did not, so
  the rule is delivered. On the test the trees then cost 5 percent less, with an interval that just leaves out 0. The next
  choice, on fresh rows, should score them again.
- **Where the gain comes from.** A tester asked, after the test, what the rule of thumb costs at 8 days: that change alone
  wins 2.14 of the 2.37 million. Averaging 40 evenings where the rule of thumb takes 20 adds 4 percent on the test, and 2
  percent, within noise, on validation. The number 8 itself came from the tuning.
- **What git proves.** `BAR.md` was committed before any result. The tree settings, the alarm thresholds and the test tables
  came in one commit: that the first two were fixed before the test rests on the author's word.
- **Weak spots** (`results/test_by_seller.csv`, `test_by_month.csv`): the 10 best sellers gain least over the rule of thumb
  (29 percent, against 35 for the last 20 products). August was the dearest month, and there the trees cost 14 percent less.
- **What the interval covers**: other products and other four-week periods like these. It leaves out late deliveries.

`uv run shop evaluate` rewrites the validation tables, `uv run shop evaluate --test` the test tables (half a minute each).

## How far to trust the alarms

Thresholds were set on 20 windows of 20 evenings before the opening (`results/alarms_on_past.csv`), then left alone. Counts
over the 161 evenings of the replay come from a check made once, outside this folder.

- Of the 14 windows outside the run-up to Christmas, 1 raises an alarm.
- **Wrong figures in tonight's file** are the work of the stock books. A column multiplied by 1.5 is caught the same evening:
  stock and units on order on 161 of 161 evenings, sales on 152. Sales written on the wrong codes: 161 of 161, as long as
  `stock` is right. If the export computes `stock` from the same wrong sales, the books agree and stay silent.
- **The ranking alarm is a second, weaker net.** It catches outcomes shuffled over products and days in 20 windows of 20.
  When codes are swapped among products from one evening on, it speaks 20 evenings later in 117 trials of 200. In a
  tester's trial with 49 wrong codes and stock computed from them, 45 evenings passed without an alarm.
- A true rise of all sales by half is caught in 14 of 20 windows: after a quiet January it only brings sales back to their
  average.
- Christmas 2010 raises `LOOK sold`. **In the replay, Christmas 2011 raises no alarm**: these 50 products sold at most
  1.2 times their training average, 3 of them over 3 times, and orders fell short no more often than usual.

## Limits

- Sales stand in for demand: a sale lost to an empty shelf leaves no trace in this data.
- An evening that is never logged is left out of the averages. A sale cancelled on a later day still counts as sold.
- The 50 products are fixed. Changing them means changing `choose` in `src/shop_orders/data.py` and training again.

`uv run pytest` runs the tests on invented sales, without the download. Data: Chen, D. (2012), Online Retail II, UCI Machine
Learning Repository, [doi:10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D), CC BY 4.0.
