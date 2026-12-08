---
id: RB-healthapp-sensor-burst
dataset: healthapp
triggers: E1, E8, E9, E2, E10, E108
severity: Low
title: HealthApp step / calorie recalculation burst
---
## Symptoms
Bursts of onStandStepChanged, calculateCaloriesWithCache and calculateAltitudeWithCache lines, sometimes with step-count service lookups.

## Likely origin
The app recalculating cached totals after a sync or sensor reconnect; can drain battery if it loops.
 
## Actions
1. Check whether the burst follows a data sync or app restart (expected) or repeats continuously (loop).
2. If it loops, collect the device logs and report to the app team; restarting the step-count service usually stops it.

## How to verify
Recalculation lines return to baseline rate after the sync finishes.

## Confidence notes
Low: these are info-level lines; there are no labels, so this pattern comes from UNSUPERVISED bursts.
