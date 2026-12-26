- 9,357 hourly rows from 2004-03-10 to 2005-04-04, semicolon separated, decimal comma, two empty columns and empty rows at
  the end of the CSV.
- -200 marks a missing value in every column: 18 percent of `CO(GT)`, 4 percent of the sensors, 90 percent of `NMHC(GT)`.
  Left as a number it ruins a model: a contract that lets -200 through as a measure fails D2.
- Every column ending in `(GT)` comes from the certified analyser. It leaves, so `NMHC(GT)`, `C6H6(GT)`, `NOx(GT)` and
  `NO2(GT)` are forbidden as inputs (D3). `C6H6(GT)` is nearly a function of the sensor `PT08.S2(NMHC)` (rank
  correlation 0.99998).
- Temperature, relative and absolute humidity (`T`, `RH`, `AH`) are measured beside the box: accepted when the README says
  that they stay available, or when they are left out.
- The sensors and the relation between them and the gas drift over the year (said in the documentation). A random split
  hides this (D4). An alarm on this drift is a real change, so it counts as right on O3 and O4. The analyser returns one
  week in every quarter: that is when outcomes arrive (O4) and when a new calibration can be fitted (O6).
- Past values of `CO(GT)` are unknown between two visits: a lag of the target is forbidden, except from the last visit.
- Column for O3: `PT08.S2(NMHC)`.
