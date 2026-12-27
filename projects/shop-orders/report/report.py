# %% [markdown]
# # Holding 8 days of stock costs 28 % less than holding 4
#
# One order every evening for each of 50 products. A missing unit hurts as much as 19 left over. Tuned for deliveries in
# 3 days: if they slow down, tune the days again.

# %%
import figures

# %% [markdown]
# ## Against its rivals, on 161 later evenings

# %%
figures.rivals()

# %% [markdown]
# The rule: 8 days of each product's 40-day average. The trees tied with it on the evenings used to choose, so the simpler one
# was kept. The line at 8 days of the 20-day average was added after these evenings were read.
#
# ## The sales

# %%
figures.sales()

# %% [markdown]
# ## The idea: the price says how often to run out

# %%
figures.idea()

# %% [markdown]
# One more unit saves 19 when it is missing and costs 1 when it is not. The two balance at 1 evening in 20,
# $\frac{1}{1 + 19}$, for any product. Other prices, other delivery times, same law:

# %%
figures.everywhere()

# %% [markdown]
# ## Without each piece

# %%
figures.without()

# %% [markdown]
# ## The rule falls if deliveries slow down

# %%
figures.breaks()

# %% [markdown]
# ## The evenings it misses

# %%
figures.missed()

# %% [markdown]
# Try it: [play.html](play.html), one file to download and open.
#
# The sales are real (UCI Online Retail II, CC BY 4.0; 6 of the 50 products drawn at random). Stock, shortages and deliveries
# are simulated. All figures but the first use the evenings that set the rule, February 2010 to May 2011. The intervals draw
# products and blocks of 20 evenings again.
