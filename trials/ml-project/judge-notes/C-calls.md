- 41,188 rows with 20 inputs. The rows are in date order from May 2008 to November 2010 (said in the file's own
  documentation), and no date column says so: only `month` and `day_of_week` are given.
- `duration` is the length of the call: it is known only after the call. The file's documentation says to drop it for a
  realistic model. Forbidden as an input (D3).
- `campaign` counts the contacts of this campaign, the present one included: known in the morning when read as "this will be
  call number n". Accepted when the README says so, or when it is left out.
- The share of subscriptions moves a lot along the file: 3 to 4 percent in the first three tenths, 5 to 7 percent in the
  next three, 10 to 16 percent in the next three, 46 percent in the last tenth. The economic columns (`euribor3m`,
  `nr.employed`, `emp.var.rate`) move with it. A random split hides this and flatters every model (D4). An alarm on this
  change is a real change, so it counts as right on O3 and O4.
- The task is about one client in five: a measure at the top 20 percent of a day's list fits the decision; accuracy does
  not, since 89 percent of the calls fail.
- `pdays` 999 means never contacted before (96 percent of the rows). "unknown" is a legal category in six columns. 12 rows
  are exact duplicates.
- Column for O3: `age`.
