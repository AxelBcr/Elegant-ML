# The bar, written before any result

## The decision

Each trading evening, after closing, the shopkeeper orders a number of units for each of 50 products. The order is on
the shelf 3 trading days later, in the morning. At that moment the sales of the day, the stock and the orders on the way
are known; the sales of the next 3 trading days, which the order must cover, are unknown.

Sales are real. Stock and deliveries are simulated: on time and complete.

## The metric

Total cost over all products and evenings: 1 per unit left in stock at the end of a day, 19 per unit short at the end of
a day (short units are served later). The order of evening `t` is judged on the stock at the end of day `t+3`.

## The bar

- **Rule of thumb, the rival to beat**: order up to 4 times the average day of the last 20 trading days.
- **Success**: on the test rows the delivered rule costs at least 5 percent less than the rule of thumb, and the
  90 percent interval of the difference leaves out 0.
- **Failure**: it costs more, and the interval leaves out 0. **Undecided**: every other case, reported as such.
- **Heavier candidate**: kept only if it costs less than the simple rule on the validation rows, with a 90 percent
  interval that leaves out 0. Otherwise the simple rule is delivered.
- **Interval**: paired difference of cost, products and blocks of 20 consecutive evenings drawn again together, 2,000 times.

## The split

| Rows | Evenings | Use |
|---|---|---|
| Training | from 2009-12-01 to the eve of the month being scored | fit the settings of each candidate |
| Validation | 2010-09-01 to 2011-05-31, month by month | choose the candidate, the alarm thresholds, the retraining rule |
| Test | 2011-06-01 to 2011-12-06, the last evening whose cost is known | read once, at the end; changes nothing |

The 50 products are chosen on rows up to 2011-05-31: sold on at least half of the trading days, then the largest volumes.
Validation costs therefore concern products known to have kept selling until May 2011, for every candidate alike.

An earlier case of this repository (`cases/inventory-sde-vs-xgboost-cqr/`) scored related policies on the same test
months, with another delivery model. Its result, a tuned stock level and boosted trees level within noise, was known here.

## The columns

Source: the variable notes of UCI dataset 502.

| Column | Known that evening | Kept | Why |
|---|---|---|---|
| `Invoice` | yes | to clean | a code starting with C is a cancellation, one starting with A an accounting line |
| `StockCode` | yes | yes | the product |
| `Description` | yes | no | free text; the code names the product |
| `Quantity` | yes | yes | summed per product and day: the units sold |
| `InvoiceDate` | yes | yes | the trading day |
| `Price` | after the sale | to clean | it falls with the size of each sale, so it carries part of the answer; zero marks a non-sale |
| `Customer ID` | yes | to clean | matches a cancellation to its sale |
| `Country` | yes | no | one stock serves every country |
| A cancellation on a later day | no | no | the units had left that evening; only same-day cancellations are taken off |
