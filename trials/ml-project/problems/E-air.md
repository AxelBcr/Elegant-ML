# Carbon monoxide without the analyser

A city measures the air at a busy road with a certified analyser. Beside it stands a box of five cheap gas sensors. The
analyser is leaving for another site and will come back for one week every three months. In between, the city still wants
an hourly carbon monoxide value at this road, from the box alone.

Data: UCI Machine Learning Repository, dataset 360 "Air Quality": one year of hourly readings of the box and of the
analyser, side by side. The value to estimate is `CO(GT)`.

Task: take this from the data to a model that runs every hour and is watched. Once it is delivered, the data team is
gone: the city's technician starts it, reads it and decides what to do when something is wrong. There is no live feed
yet, so use the data set to show it running.
