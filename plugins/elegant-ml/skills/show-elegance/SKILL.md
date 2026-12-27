---
name: show-elegance
description: Show an ML, optimisation or decision result so that a newcomer sees why it is elegant - a mostly visual Jupyter notebook (the data, the idea, each piece taken out, the rivals with intervals, where it breaks, what it misses) and one interactive HTML page that opens by double click, with sliders on the few numbers that matter, both drawn from one results file and checked by a script. Use whenever someone wants a report, a notebook, charts, a demo, a playground, an explanation or something to show a client, a class or a team about a model or a result, or finds a write-up too long, too technical or too textual, even if they only say "make it visual" or "explain it simply".
---

# Showing why a solution is elegant

A solution is elegant when one idea carries it. So show the idea at work, take it out and let the reader watch the result
fall. The figures speak: a title, a curve, a number.

Worked example in the plugin's repository (AxelBcr/Elegant-ML): `projects/shop-orders/report/`.

## What to deliver

A folder `report/` beside the results:

| File | What it is |
|---|---|
| `data.py`, `data.json` | one script computes every number shown and writes it to one file |
| `figures.py`, `look.py` | one function per figure; `look.py` is copied from `${CLAUDE_SKILL_DIR}/assets/` |
| `report.py`, `report.ipynb` | the notebook as text (jupytext, `# %%`), and the same one executed, readable on GitHub |
| `play.src.html`, `play.html` | the page's source, and the page in one file |

```bash
uv add --group report matplotlib jupytext nbconvert ipykernel
uv run python report/data.py
cd report && uv run --group report jupytext --to ipynb report.py
uv run --group report jupyter nbconvert --to notebook --execute --inplace report.ipynb && cd ..
python ${CLAUDE_SKILL_DIR}/scripts/make_page.py report/play.src.html
python ${CLAUDE_SKILL_DIR}/scripts/check_show.py report
```

## 1. Find the one picture

Before any drawing, write one sentence: "It works because ...". Then find the figure where that reason can be seen: two
curves that cross at the right place, points that fall on a line the theory gave beforehand, a cloud that turns round. A
chart of scores shows that it works; this one shows why. If no such figure exists, say so in the report: the solution may
be a good fit without being elegant.

## 2. The notebook, in this order

1. **Title**: the decision and what it is worth, in one line, with the rival it is measured against.
2. **Against its rivals**: the paired difference to each rival with its interval and the zero line, on rows no choice has
   seen. A rival that wins stays in the figure at the same size, and one line says why the solution was still kept.
3. **The data**: images, series or rows as they are, drawn by a written seed. For images, a random sheet, then the errors.
4. **The idea**: the picture of step 1, then the proof that it holds beyond one case (other prices, seeds, sizes).
5. **Without each piece**: every piece taken out in turn, the rest tuned again. Add a **placebo**, a piece that should not
   matter (noise on an input), so the reader sees the size of chance. A piece no better than the placebo leaves the solution.
6. **It falls if**: the condition that breaks it, pushed step by step until the curve breaks, with the solution tuned again
   beside it.
7. **What it misses**: the largest errors by a written rule, or the group that loses even though the average wins.

A failed or tied result gets the same report, at the same size.

## 3. The page: a playground

A form with sliders above two charts is a report with extra steps. TensorFlow Playground pleases because the reader touches
the model itself and everything answers at once. Build that:

- **One scene, and it is the idea.** Turn the picture of step 1 into a place: a relief whose valley is the best setting, a map
  of examples that change side, a network that fades as pieces leave. The reader acts inside it, with a finger, on the very
  thing the title names. A slider stays for what the world decides (a price, a delay), next to the scene, two at most.
- **One question per tab, one tab per screen.** What to do, why, how it goes day after day, the rule itself, the test: each tab
  is one picture that answers one question, whole on a phone (390 x 640) without scrolling. Tabs at the bottom, under the
  thumb, five at most, all on the same settings: a change made in one is there in the others.
- **Everything answers together.** One gesture changes the scene, the title and the numbers in the same frame. Changes glide
  and things have weight: a ball rolls to the best point, a balance tips, water settles. Motion always carries a meaning
  (time that passes, stock that arrives); a decoration that moves goes.
- **The page itself never moves.** Only what is inside a picture does. Every line has its height, columns are
  `minmax(0, 1fr)`, digits are tabular, a button that comes and goes keeps its place, a canvas is measured on resize only,
  and a scale covers the whole history, so that playing never redraws the axis. Prove it: follow every
  `getBoundingClientRect()` across frames while the page plays and a slider is dragged; no block may change.
- **Real cases have their tab.** The products, photos or patients themselves, each one a small object whose state can be
  read without a legend, with time that plays, pauses and can be scrubbed. Touching one shows the rule at work on it, with its numbers.
- **The method in one line has its own.** Write the solution as the sum it is, with tonight's numbers in it, and let the reader change
  each piece: beside every other choice, what it would cost.
- **On opening, the answer, its number and the scene are on screen**, without a gesture. The scene plays its own demonstration
  once, in two seconds: from the usual practice to the best point.
- The title is the best setting for the world as set, and the scene follows it when a slider moves. Once the reader's hand puts
  it elsewhere, the tag and the numbers are the reader's own setting, and one button brings it back.
- **The condition that breaks the solution is one of the controls**: it answers "when do I stop using this?".
- **One number everywhere**: the page, the notebook and the delivered setting agree. Draw the scene on the rows that set the
  number, and let the page compare its own total with the one in the results file when it opens.
- **Real numbers only**: recomputed exactly in the page from the data it carries (a few million sums take milliseconds), or
  precomputed on a grid. The method's prediction is drawn over the measured result, so that the reader sees them meet.
- **Controls act on validation rows.** The test result is fixed, in its own tab, rivals at the same size.
- Colours keep one meaning, in the notebook too: blue is the solution, orange is what the problem gives (a price, a law),
  grey is everything else, rivals included, red is what goes missing or is paid too much. A white ground whatever
  the phone's theme, no frames around parts, one typeface, three text sizes besides the title.
- Finger and keyboard: targets of 44 px, the page still scrolls when a finger lands on the scene, every gesture has a native
  `<input>` or `<button>` with its `<label for>`, every canvas has `role="img"` and an `aria-label` with the current numbers,
  and `prefers-reduced-motion` opens on the final state.

`projects/shop-orders/report/play.src.html` holds the parts to start from, without any library: the tabs, a WebGL relief with its camera
and its finger ray, the rolling ball, the balance, the jars, the time strip. `{{data}}` receives `data.json`; `{{look}}` brings the plain
styles and the `chart()` helper for a page that needs one curve only.

## 4. Few words

On the page: a title that answers, one line under it that says what is looked at (who, how many, what costs 1), labels of one to
four words, no paragraph. A word is the one the reader would use at work.

A number is understood alone when its label says what is counted, out of how many, and at which moment: "errors per 1,000",
"3.4 of 50 out of stock per evening", "validation, step 1,070". "Cost", "gap" or "at this step" send the reader back to the
code. A total shows its sum ("cost: 307 + 10 × 12.1"), and a difference is taken between the two rounded figures beside it.

The reader sees the curve: leave out the sentence that reads it to them. Under a figure, write only what it cannot show: how
the examples were drawn, what is simulated, the interval's kind. Write formulas as plain text: a viewer without
MathJax shows raw LaTeX. Name things as the user does: "8 days of the 40-day
average" says more than "our rule", "a missing unit hurts as much as 19 unsold" more than "the price ratio".

## 5. Honest figures

- Zero is on the axis when a difference is shown. All seeds are drawn. No line joins points across values nobody computed.
- Every interval says what was drawn again; days or groups that move together are drawn together.
- Rivals had the same data and the same tuning effort. If one did not, the figure says it.
- What is simulated is called simulated in the title or the axis; "seen" and "real" are kept for what was observed.
- The solution without a piece, and the best setting, are searched on a grid wider than the best point. Points piled on one
  value are the grid's edge.

## 6. Check, then look

`check_show.py` refuses a notebook that did not run from top to bottom, figures without a text alternative, long cells, too
many words, a stale page, a request to another site, a dark theme, a control without a label, and a missing part. Then open both files
yourself, at 390 pixels wide too (`look.figure` draws for that width), and use the page with a finger and with the keyboard. Look at every figure and fix what
overlaps, is cut or needs an explanation. Last, give the page alone to someone who has not seen the work (a fresh agent if
nobody is there) and ask three things: what to do, why it works, when to stop using it. A wrong answer is a figure to redo.
Then ask for a table of every number on the page: what it means, read cold, before any source. Each guess is a label to redo.
