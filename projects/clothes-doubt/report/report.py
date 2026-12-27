# %% [markdown]
# # With 100 labelled photos, one number beats a tuned threshold by 25 %
#
# A network names clothes on photos. Trust it, or ask a person? A wrong label costs as much as 2 to 100 looks by a person.
#
# The rule: divide the network's outputs by one number (1.91 to 2.15 in 5 trainings), then ask when doubt is above 1 / price.
# With 10,000 labelled photos, the contest with the tuned threshold is **undecided**.

# %%
import figures

# %% [markdown]
# ## Against its rivals, with 10,000 labelled photos

# %%
figures.rivals()

# %% [markdown]
# A person every time costs 1,000, nobody 3,018.
#
# ## The idea: one number is learned from 100 photos

# %%
figures.idea()

# %% [markdown]
# A threshold learns from the rare mistakes near one price; the number learns from every photo, for every price. The staircase
# (isotonic regression) follows the tuned threshold: 632, then 461.
#
# The same number puts the doubt right in all 5 trainings:

# %%
figures.everywhere()

# %% [markdown]
# ## The photos

# %%
figures.photos()

# %% [markdown]
# ## Without each piece

# %%
figures.without()

# %% [markdown]
# ## It falls if a mistake costs 100 looks

# %%
figures.price()

# %% [markdown]
# ## It falls if the photos change

# %%
figures.framing()

# %% [markdown]
# ## The photos it misses

# %%
figures.missed()

# %% [markdown]
# Try it: [play.html](play.html), one file to download and open.
#
# Costs are means over 8 prices, 2 to 100, and 5 trainings, on 10,000 test photos; the framing figure uses calibration photos.
# Intervals draw the test photos again. The gain with 100 photos has 5 trainings and no interval. The framing test was added
# after the results. Photos: Fashion-MNIST, MIT licence, Zalando SE.
