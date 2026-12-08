---
id: RB-ssh-brute-force
dataset: openssh
triggers: E2, E3, E5, E9, E10, E11, E12, E13, E14
severity: High
title: SSH brute-force / password-guessing burst
---
## Symptoms
Bursts of invalid-user attempts, failed passwords and PAM authentication failures from the same remote addresses, followed by "too many authentication failures" disconnects.

## Likely origin
An external host guessing user names and passwords against sshd (credential stuffing or dictionary attack).

## Actions
1. Block or rate-limit the top offending source addresses at the firewall (fail2ban-style ban).
2. Disable password login for sshd; allow key-based authentication only.
3. Disable direct root login and restrict AllowUsers to real accounts.
4. Check whether any attempt succeeded (Accepted password lines from the same addresses) and rotate those credentials.

## How to verify
The failed-login event types drop back to their training baseline in the next windows; no Accepted lines from banned addresses.

## Confidence notes
Strong when invalid-user and failed-password types rise together. Weak if only disconnect lines rise (could be normal client churn).
