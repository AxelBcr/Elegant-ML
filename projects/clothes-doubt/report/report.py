# %% [markdown]
# # With 100 labelled photos, one number costs 25 % less than a tuned threshold
#
# A network names clothes on photos. Trust it, or ask a person? A look by a person costs 1, a wrong label kept costs its
# price: 2 to 100 looks.
#
# The rule: divide the network's scores by one number, about 2, then ask when the doubt (1 minus the highest probability) is
# above 1 / price.
#
# | Labelled photos | Cheaper |
# |---|---|
# | 100 or 300 | one number, by 25 % and 14 % on average |
# | 1,000 to 3,000 | level |
# | 10,000 | the tuned threshold, by 7 on 468: **undecided** by the bar set beforehand |

# %%
import figures

# %% [markdown]
# ## Against its rivals, with 10,000 labelled photos

# %%
figures.rivals()

# %% [markdown]
# Asking every time costs 1,000, never asking 3,018.
#
# ## The idea: one number is learned from 100 photos

# %%
figures.idea()

# %% [markdown]
# A threshold learns from the rare mistakes near one price; the number learns from every photo, for every price. With 100
# photos it saves 2 to 38 % by training. The staircase (isotonic regression) costs 632 with 100 photos and 461 with 10,000.
#
# The same number puts the doubt right in all 5 trainings, down to a doubt of 1 %:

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
# Noise on the scores costs 7, as much as the gap with the tuned threshold.
#
# ## It falls if a mistake costs 100 looks

# %%
figures.price()

# %% [markdown]
# At 100 the rule trusts every doubt under 1 %. Between 0.1 and 1 % the network announces 0.4 % of wrong labels and makes
# 1.2 to 2.2 %.
#
# ## It falls if the photos shift

# %%
figures.framing()

# %% [markdown]
# At 3 pixels, even fitted again, the rule costs as much as a person every time.
#
# ## The photos it misses

# %%
figures.missed()

# %% [markdown]
# Costs are means over 8 prices, 2 to 100, and 5 trainings, on 10,000 test photos. Intervals draw the test photos again. The
# gain with 100 photos has 5 trainings and no interval. The shift was tested after the results. Photos: Fashion-MNIST, MIT
# licence, Zalando SE.
