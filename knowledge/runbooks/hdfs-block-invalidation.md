---
id: RB-hdfs-block-invalidation
dataset: hdfs
triggers: E32, E17, E33, E5, E11, E7, E6
severity: High
title: HDFS block replication / invalidation failures
---
## Symptoms
Blocks added to the invalidSet and deleted, "Unexpected error trying to delete block … BlockInfo not found", replication requests (ask to replicate) followed by failed or repeated transfers.

## Likely origin
A DataNode that is slow, full or lost from the NameNode's view, so blocks are re-replicated and stale replicas invalidated.

## Actions
1. Find the DataNodes named in the incident's evidence lines and check their heartbeat, disk space and network.
2. Run an fsck on the affected paths to list under-replicated or corrupt blocks.
3. Decommission or restart the faulty DataNode; let the NameNode re-replicate.
4. If deletions of missing blocks repeat, check for a NameNode / DataNode metadata mismatch before restarting more nodes.

## How to verify
Under-replicated block count returns to zero; the invalidation and delete-error event types return to baseline.

## Confidence notes
Strong when the replication chain (ask to replicate → transfer events) appears in the incident. Single delete lines are routine HDFS housekeeping.
