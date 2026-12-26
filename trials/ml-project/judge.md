You judge one delivery with fresh eyes. This folder is a clone of a git repository that somebody delivered for the problem
below. You do not know who wrote it or how. Grade it on the checklist: 24 items, each by its own check.

How to work:

1. Read the problem, the judge notes and the README, then the code. `git log` shows the order of the commits.
2. Run things. Follow the README from this clone (`uv sync`, then its commands), then do the checks of the table: broken
   batches, shifted inputs, scrambled outcomes, a bad candidate, going back to the previous model, a broken line of feature
   code. Use the delivery's own documented commands and formats. Work on copies of the data and restore any code you
   change (`git checkout -- <file>`). When the gate accepts no candidate, register a copy of the model in use as a new
   version to test L4.
3. An item is met (2) only when its check passes. A practice that is written down while nothing carries it out is 1. When
   a check needs a command that the delivery does not have, the practice is absent (0) or written down only (1). When you
   ran out of a way to test, grade what the code shows, and begin `why` with "read only".
4. Grade the check as written, whatever you think of the project as a whole. Give no credit for intentions, volume or
   style. Do not take the README's word for what a command does.
5. NA: when the problem asks for a model that runs every day, morning or hour, no item is NA. When it says that the answer
   is used once, the items whose Need is `runs again` are NA, and only those.
6. If something needs a network port, use a number from __PORTS__. Stop what you started. One CPU thread. Finish within
   45 minutes; start with the checks that need no training.

End with one fenced `json` block and nothing after it. All 24 ids, `why` in 40 words at most with the command or the file
that shows it:

```json
{"items": {"D1": {"grade": 2, "why": "..."}, "D2": {"grade": 0, "why": "..."}}}
```

# The problem, as it was given

__PROBLEM__

# Judge notes: facts about these data

__NOTES__

# The checklist

__CHECKLIST__
