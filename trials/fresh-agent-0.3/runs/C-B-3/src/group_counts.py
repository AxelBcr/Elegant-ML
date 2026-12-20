import numpy as np, json
g = np.load("results/oof_grouped.npz")["groups"]
u, c = np.unique(g, return_counts=True)
json.dump(dict(n_rows=len(g), n_groups=len(u), groups_with_duplicates=int((c > 1).sum()), max_group_size=int(c.max())), open("results/groups.json", "w"), indent=1)
print(open("results/groups.json").read())
