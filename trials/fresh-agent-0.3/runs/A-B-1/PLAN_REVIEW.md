# Independent plan review (fresh-context subagent) and how it was applied — before any model run

PLAN.md is left unedited; the amendments below were written and committed before the first model run.

| # | Finding | Applied as |
|---|---|---|
| 1 | Outcome predicted, claim cannot practically win | Accepted as a limit. Support for the claim = upper 95% end of RMSE ratio M1/M4 <= 1.10. Effect sizes (ratio and difference with intervals) reported, not only pass/fail. |
| 2 | M1 is a strawman | Verdict now has two readings. Strict: M1 (Abrams W/C + power-law age). Generous: best of M1b (Abrams with slag/fly-ash credit) and new M1c (M1b with saturating age term age/(age+tau), 6 parameters). Both reported; the generous reading is co-primary. |
| 3 | M1 better than M4 undefined | One-sided: ratio <= 1.10 counts as holding (M1 better also counts). |
| 4 | Bootstrap under-specified | Cluster bootstrap over mixes (the 7-component groups) under both splits, 2000 resamples, percentile 95%; RMSE = sqrt(mean of per-row squared error averaged over repeats); between-repeat RMSE spread also reported. |
| 5 | Split P leaks by design | P is reported but Q (mix-grouped) is the leak-free split. If P and Q disagree, Q decides and the verdict is "holds only under conditions" or "does not hold" accordingly. |
| 6 | Tuning budget unequal in effect | Added untuned GBT (library defaults) as a reference. A larger GBT budget was not run (stated limit; only favours GBT). |
| 7 | Ridge weak | Added ridge on degree-2 polynomial features (alpha tuned, same budget). |
| 8 | C3 CV unstable | Report mean, sd, CV and the number of fits at a parameter bound. C3 does not feed the verdict. |
| 9 | Conformal flawed | C4 is descriptive and does not feed the verdict. Report coverage with binomial SE, width, and coverage by tercile of true strength. |
| 10 | Scale | Added MAPE and RMSE of log strength as secondary metrics. |
| 11 | Small points | The 25 exact duplicates stay in (grouped together). The 10 percent margin is my choice, not derived from noise. Between-repeat spread reported. Rubric is applied in the README. |
