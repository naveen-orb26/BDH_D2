---
id: RB-bgl-memory-ecc
dataset: bgl
triggers: E1, E4, E6, E7, N85, N86, N83
severity: High
title: BlueGene/L memory (DDR / cache parity) error storm
---
## Symptoms
Repeated "ddr errors detected and corrected", "CE sym" and cache parity errors on the same nodes, sometimes with tree receiver re-synch events.

## Likely origin
A degrading DIMM or node card: correctable errors rise before uncorrectable faults and job failures.

## Actions
1. Identify the node cards / ranks that report most corrected errors in the incident (open the evidence lines).
2. Drain those nodes from the scheduler so no new jobs land on them.
3. Run memory diagnostics on the drained nodes; replace the DIMM or node card if errors persist.
4. Watch for FATAL kernel lines on the same location; escalate to hardware support if they appear.

## How to verify
Corrected-error event types on the drained location stop; no new FATAL lines from that location.

## Confidence notes
Corrected errors are common on BGL; act when they burst well above baseline or precede FATAL lines. BGL drifts over its months, so old baselines may overstate a burst.
