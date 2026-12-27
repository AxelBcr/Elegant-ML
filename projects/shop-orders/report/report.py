# %% [markdown]
# # Hold 8 days of stock: a third cheaper than the habit
#
# One order every evening for each of 50 products, on the shelf 3 days later. A missing unit costs as much as 19 left over.

# %%
import figures

# %% [markdown]
# ## Against its rivals, on 161 later evenings

# %%
figures.rivals()

# %% [markdown]
# ## The sales

# %%
figures.sales()

# %% [markdown]
# ## The idea: the price says how often to run out

# %%
figures.idea(price=19)

# %% [markdown]
# One more unit in stock saves 19 when it is missing and costs 1 when it is not. The two balance when a product runs out
# 1 evening in 20, $\frac{1}{1 + 19}$, whatever the forecast. The same goes for every price:

# %%
figures.every_price()

# %% [markdown]
# ## Without each piece

# %%
figures.without()

# %% [markdown]
# ## It falls if deliveries slow down

# %%
figures.breaks()

# %% [markdown]
# ## The evenings it misses

# %%
figures.missed()

# %% [markdown]
# Try it: [play.html](play.html), one file to download and open.
#
# Sales are real: UCI Online Retail II, CC BY 4.0. Stock and deliveries are simulated, on time and complete, except in
# "It falls if". Curves and pieces: September 2010 to May 2011. The 161 later evenings were read once.
