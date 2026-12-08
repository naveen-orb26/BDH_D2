---
id: RB-proxifier-proxy-connect
dataset: proxifier
triggers: E3, E4, E8, E9
severity: Medium
title: Proxy connection failures (Proxifier)
---
## Symptoms
"Could not connect to proxy", "Could not resolve proxy" and "connection request was canceled" errors in a burst, often around DNS mode messages.

## Likely origin
The proxy host is unreachable or its name does not resolve (DNS or network change on the client).

## Actions
1. Check that the proxy host name resolves and the proxy port is reachable from the client.
2. Check the client's DNS settings (Proxifier DNS mode) after a network change.
3. If the proxy is down, fail over to the backup proxy in the Proxifier profile.

## How to verify
Connection errors stop and open-through-proxy lines resume.

## Confidence notes
Cancelled requests alone can be user behaviour (closing a browser); act when resolve/connect errors rise together.
