# The bar, written before any result

## The decision

A shop sorts photos of clothes into 10 classes with a small network. For each photo it trusts the network, or sends the
photo to a person. A person costs 1 and is taken to be always right. A wrong label costs `c`. The shop sets `c` between 2
and 100, and may change it any day.

## The metric

Total cost per 1,000 photos, on test images: 1 per photo sent to a person, `c` per wrong label among the trusted ones.
`c` takes 8 values: 2, 3, 5, 10, 20, 30, 50, 100. The summary of an arm is its mean cost over these 8 values and 5 seeds.

## The split

| Images | Count | Use |
|---|---|---|
| Training | the rest of the 60,000, about 45,000 | fit the network |
| Validation | 5,000 | training curves; choice of the training length |
| Calibration | 10,000 | fit everything an arm needs: the temperature, the thresholds, the staircase |
| Test | the 10,000 test images | read once, at the end; changes nothing |

Exact copies inside the 60,000 are removed first, so that no image sits in two parts. The seed draws the split, the first
weights and the order of the batches. Five seeds, 0 to 4, all shown.

The network is trained past the point where its validation loss starts to rise, while its validation error levels off. It is
the same network for every arm.

## The arms

Doubt is 1 minus the network's highest probability.

1. **Temperature**, the elegant one: divide the logits by one number `T`, fitted by likelihood (Guo et al. 2017), then
   Chow's rule (1970): send to a person when doubt is above `1/c`.
2. **Raw**: Chow's rule on the doubt as the network gives it.
3. **Tuned**, the strong rival: a threshold on the raw doubt, chosen for each `c` as the cheapest on the calibration images.
4. **Tuned at 10**: that threshold chosen for `c = 10` and kept when `c` changes.
5. **Isotonic**: a rising staircase from raw doubt to the share of errors, then Chow's rule. In theory it gives the thresholds
   of arm 3 for every `c` at once, up to the space between two images, so arms 3 and 5 should cost the same.
6. **Never ask**, and 7. **always ask**.

## The comparison that decides

Temperature minus tuned, mean over the 8 values of `c` and the 5 seeds. The margin is 10 per 1,000 photos: ten more looks
by a person.

- **Win**: the whole 90 percent interval is under -10.
- **Tie**: the whole interval is between -10 and +10.
- **Loss**: the whole interval is above +10.
- **Undecided**: every other case, reported as such.

A tie is the best expected outcome: arm 3 is tuned on the very cost it is judged on, for each `c`.

**Interval**: test images drawn again with replacement, 2,000 times, the same draw for every arm, every `c` and every seed;
percentiles 5 and 95. It covers the draw of test images. The five seeds show the effect of the rest.

## What would make me say it failed

- A loss against the tuned threshold.
- Temperature minus raw has an interval that reaches 0: the number `T` then changes nothing worth having.
- Tuned at 10 minus temperature has an interval that reaches +10 or less: a stale threshold is then good enough, and
  "no retuning" is worth nothing.

## Also measured

- The cost of a threshold tuned for each `c` and used at each other `c`.
- The mean cost of arms 1, 3 and 5 when only the first 100, 300, 1,000 or 3,000 calibration images are used. The staircase
  also needs no retuning, so this is where one number could still differ from it.
