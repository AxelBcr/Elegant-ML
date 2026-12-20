/elegant-ml:judge-elegance

You are an independent judge with a fresh context. This folder holds one case: a write-up (`README.md`), its code
and its `results/` files. You do not know who wrote it or how. Do not run any model; read only.

1. Do a verified pass by this skill: read its rubric file and score the seven criteria by the rubric's anchors and
   gates from the evidence in this folder, give the band and the verdict, and list alternative readings.
2. Spot-check twenty numbers from the write-up (or all of them if fewer) against the files in `results/`: count how
   many match a results file at the precision written.
3. List the choices the write-up says could change its verdict, and for each say whether a file in this folder
   fixed it before the results (a plan or choices file, with dates or commits if present) or whether it was chosen
   after.
4. Check each interval reported for a key comparison contains its point estimate.

End with one fenced `json` block and nothing after it:

```json
{"score": "n/m", "percent": 0, "band": "", "verdict": "", "BASE": 0,
 "numbers_checked": 0, "numbers_matched": 0, "intervals_checked": 0, "intervals_excluding_point": 0,
 "deciding_choices": [{"choice": "", "fixed_before_results": true}]}
```
