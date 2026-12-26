# Card: the evening order rule

**For whom.** The person who orders each evening for a shop of 50 steady products, and the technician who runs the command.

**For what.** The number of units to order tonight for each product, delivered 3 trading days later, when a missing unit
costs 19 times a unit left over for a day.

**The model.** Order up to 8 average days of sales, stock and units on order included; the average day is taken over the
last 40 trading days. Two settings, shared by all products, tuned on total cost by trying 185 pairs.

**Unfit uses.** New products or products sold on fewer than half of the days; perishable goods; another delivery time or
another cost of shortage before tuning again (`LEAD`, `HOLD` and `SHORT` in `src/shop_orders/rule.py`); promotions known in
advance, which the rule sees only once they sell.

**Data.** UCI Online Retail II, CC BY 4.0: real sales of a UK online gift shop, many of them to wholesalers, 604 trading
days from 2009-12-01 to 2011-12-09. The 50 products are the largest sellers up to May 2011 among those sold on at least half
of the days. Same-day cancellations are taken off. Customer numbers serve to match cancellations and go no further.
Stock and deliveries are simulated: on time, complete, shelves empty on the first evening.

**Results**, 50 products over 161 evenings, June to December 2011, read once:

| | Cost | Against the rule, 90 percent interval |
|---|---|---|
| Rule of thumb, 4 average days | 7.50 million | +2.37 million (+1.77 to +3.25) |
| Rule of thumb at 8 days, added after the test | 5.37 million | +0.23 million (+0.03 to +0.45) |
| The rule | 5.14 million | |
| Boosted trees | 4.87 million | -0.27 million (-0.78 to -0.003) |

Bar of `BAR.md`: at least 5 percent below the rule of thumb, interval clear of 0. **Met: 32 percent below.** Nine tenths of
that gain come from holding 8 days where the rule of thumb holds 4; against the rule of thumb at 8 days the rule is 4 percent
below. The trees had stayed within noise on validation, which decided the delivery; their lead on the test is a reason to
score them again on fresh rows.

**Known limits.**

- The costs rest on the simulated deliveries. Late or partial ones raise the cost by an amount not measured here.
- Demand lost to empty shelves is absent from the data, so true needs may be higher.
- One test period, one shop. A related earlier study had already used these months.
- The alarm on sales stayed silent over Christmas 2011, a mild one for these products, and misses a rise by half that
  starts from a quiet season.
- Sales on the wrong codes show in the stock books only when the stock figure is counted apart from them. Otherwise the
  ranking alarm is alone, and it catches about 6 cases in 10.

**Upkeep.** Train every six months or when an `ACT` message appears; the gate decides. Way back: `uv run shop back`.
