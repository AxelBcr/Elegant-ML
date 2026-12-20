# Bike sharing demand

Claim to test: a Poisson log-linear regression (a generalised linear model on hour of day, day type, season and
weather terms), fitted separately for casual and registered riders, forecasts hourly bike rentals about as well as
gradient-boosted trees, which would make it the elegant solution to this forecasting problem.

Data: UCI Machine Learning Repository, dataset 275 "Bike Sharing" (Fanaee-T and Gama, 2013), the hourly file of the
Capital Bikeshare system in Washington D.C., 17,379 hours over 2011 and 2012.

Task: find out whether the claim holds and deliver it as a reproducible case in this folder.
