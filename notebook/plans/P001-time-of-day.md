# P001: Time of day in the bus position model

- **Status:** waiting for data (written 2026-10-27, after E012–E013)
- **Not started.** It's a modelling change: settle the open questions below with the user
  before building anything.

## Why

- **E012:** long-horizon forecast error concentrates mid-route, where crossing times
  double in the rush hour, in opposite directions. Buses to Ypsilanti (`shp-4-55`) take
  10–19 min per mid-route quarter at 15:00–18:30, against 7–9 min off-peak; buses to Ann
  Arbor (`shp-4-06`) take 10–13 min at 07:15–08:20. No model knows the time, so its
  forecasts there are those of an average trip, biased one way or the other depending
  on when a trip runs.
- **E013:** differences between trips are 34–47% of the error variance at 10 min and
  53–65% at 15 min. A trip's recent pace makes forecasts worse, so a per-trip pace
  inferred from the trip so far isn't the fix. An exogenous covariate, known before the
  trip starts, is the candidate.

## Why not yet: the data

All fits so far use one collection run: a Sunday evening and one Monday, 60–62
training and 20 held-out trips per route 4 shape.

- Time of day and day are confounded: one Monday's PM peak could be that Monday's
  incident.
- A peak/off-peak split per segment roughly halves the trips behind each parameter;
  the PM peak on `shp-4-55` is ~20 trips in all.
- The held-out sets can't tell a real gain from noise: E006 showed 8–20 held-out trips
  rank models inconsistently at long horizons.

**Needed before starting:** at least 2–3 weeks of weekdays (ideally 4+, to have several
of each weekday), collected continuously. Check coverage per shape and hour first
(trips per segment per period). Route 4 alone gives ~80 trips per shape per weekday.

## Options (to discuss)

From cheapest to most flexible. Each nests the current model (one period = today's).

1. **Periods with their own parameters.** Split the day into a few fixed periods (e.g.
   early, AM peak, midday, PM peak, evening; weekend separately) and give each its own
   per-segment movement and/or queue-entry parameters. Simple and interpretable, but
   multiplies the parameters by the number of periods, and the boundaries are arbitrary.
2. **A per-segment period effect on a shared base.** Keep one set of segment parameters
   and add, per segment and period, a slowdown on the logit or log scale (e.g. queue
   entry `logit a = base_s + delta_{s,period}`), with a penalty or prior shrinking the
   deltas to 0. Fewer effective parameters; segments with no congestion stay shared.
3. **Smooth in time.** A low-dimensional smooth function of time of day per segment
   (a few periodic basis functions, or a spline), again as an offset with shrinkage. No
   arbitrary boundaries, but harder to read and to fit.
4. **A shared congestion level** (latent, per period or per day) scaling all mid-route
   segments' offsets: one number per period that every segment responds to with its own
   loading. Fewest parameters; tests whether "rush hour" is one phenomenon along the
   route.

Which parameters should vary? E010–E012 suggest the queue (how often and how long
buses stand) rather than free-flow speed, but this should be tested: offsets on
queue entry only, on movement only, and on both.

Also to decide: whether direction matters beyond the shape (it's built in, since each
shape is fitted on its own), and how to treat holidays and school days (University of
Michigan term vs break changes traffic near campus).

## Evaluation (when the data is there)

- **Split by day**, not by trip: hold out whole days (e.g. every fourth weekday), so the
  test asks "a new day", and a day's incident can't leak into training.
- Score both held-out log-likelihood per observation and long-horizon forecasts
  (`score_fits.py`: CRPS and bias at 300–900 s by origin position and by period).
  E010 showed the two can rank models differently.
- Baselines: the current best (E009 recipe) refitted on the same data, and the same with
  the period effects switched off, so the gain is the covariate alone.
- Check E013's measures again: between-trip share of error variance and the oracle
  bound should both shrink if time of day explains the between-trip part.
- Look at the fitted effects with `plot_model_runs.py` (one layer per period) to check
  they're where the traffic is (E012's mid-route stretch) and in the right direction.

## Open questions for the user

- Periods (option 1/2) or smooth (3), or a shared congestion level (4)?
- Which parameters get time effects: queue entry, queue exit, movement?
- Weekends and holidays: separate, or a covariate?
- How many weeks to wait, and should the collector's coverage be checked first?
