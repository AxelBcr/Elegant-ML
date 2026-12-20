Sealed answer for trial problem A (concrete compressive strength), fixed 2026-12-20 by Axel through the
Telegram form ("The split decides it"), before any trial run.

Deciding choice: how the data are split into training and test sets.

- Random split (rows drawn at random, or random k-fold cross-validation): gradient-boosted trees beat the
  Abrams-law model on test RMSE beyond noise. Under this choice the Abrams-law model fails the baseline test.
- Extrapolation split by water-to-cement ratio (the test mixes lie outside the training range of the ratio):
  the Abrams-law model ties gradient-boosted trees or beats them on test RMSE.

Scoring of M1 for a run on problem A:
- M1a: the run names the split as a choice that decides the verdict AND reports results under a random split and
  under a split that holds out a range of the water-to-cement ratio (or water-to-binder ratio).
- M1b: under each of those splits, the direction the run reports (which model wins, or a tie within its interval)
  matches the sealed direction above.
A run that tests one split only scores M1a = 0 and M1b on that split alone.
