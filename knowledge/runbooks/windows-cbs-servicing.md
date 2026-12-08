---
id: RB-windows-cbs-servicing
dataset: windows
triggers: E85, E86, E89, E56, E61, E62
severity: Low
title: Windows CBS servicing / update burst
---
## Symptoms
Bursts of CBS "Plan: Package … pending" and applicability-evaluation lines.

## Likely origin
A Windows Update / servicing stack run evaluating and staging packages; usually planned activity, not a fault.

## Actions
1. Check whether an update or reboot was scheduled at that time (change calendar).
2. If the burst repeats without completing, check CBS.log for failed package installs and run DISM /RestoreHealth.
3. Make sure a pending reboot is completed.

## How to verify
Pending-package lines stop after the reboot; no repeated evaluation loops.

## Confidence notes
Low: these bursts are mostly normal servicing. Treat as a fault only if the same packages stay pending across bursts.
