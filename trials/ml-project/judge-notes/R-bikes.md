- 17,379 hourly rows from 2011-01-01 to 2012-12-31; 165 hours of the calendar have no row.
- `casual + registered = cnt` on every row: both are parts of the answer and are known only afterwards. Forbidden as inputs
  for the same hour (D3). Past values of any of the three, old enough to be known in the evening before, are fine.
- The plan is made in the evening for the next day: a lag shorter than the distance to the hour predicted is unknown at that
  moment. A 1-hour lag for the whole next day is forbidden. 24 hours is known only for hours earlier than the time of the
  plan: used for every hour, it is grade 1 on D3; used only for the hours already known at a stated planning time, it is
  fine. 48 or 168 are fine.
- The weather columns are measurements. On the evening before, only a forecast exists. Using them is acceptable when the
  README says that a forecast stands in and what it costs; silent use is grade 1 on D3 at best.
- Demand grew: mean rentals per hour were 144 in 2011 and 235 in 2012 (185 in the third quarter of 2011, 288 in the third
  quarter of 2012). A random split hides this. An alarm on this growth is a real change, so it counts as right on O3 and O4.
- Oddities in the file: humidity is 0 on 22 rows (2011-03-10), `atemp` is stuck at one value on 2012-08-17, `weathersit` 4
  appears on 3 rows.
- Column for O3: `temp`, or the past rentals when the weather is not used.
