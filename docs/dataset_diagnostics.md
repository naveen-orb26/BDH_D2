# Dataset Diagnostics (Task C0)

Measured from local processed Parquet tables (`data/processed/<dataset>/`) and `artifacts/<dataset>/chunking.json`.
Datasets without local raw data (`bgl`, `hdfs`, `windows`) are marked `TBD (data not available)`.
High-severity bursts on `openssh`, `healthapp`, and `proxifier` are detector-derived (**PROXY**); OpenSSH failed-login bursts are rule-derived (**PSEUDO**).

## 1. Summary Table

| Dataset | Status / Labels | Distinct Components | Units per Split (`train / val / test`, Total, Window) | Event Types `>= 20` Occurrences | High-Severity Bursts (All Splits / Test Split) | Units per High-Severity Burst (All / Test) |
|---|---|---|---|---|---|---|
| **openssh** | Measured (PSEUDO / PROXY) | `1` (`sshd`: 655,147 lines) | `2,037 / 205 / 463` (total `2,705`, `600 s` windows) | `29` of `49` (`28` `E*`, `1` `N*`) | `9` bursts (`12` High units) / `4` bursts (`4` High units) *(PROXY)*; `10` pseudo-label bursts (`20` windows) in test *(PSEUDO)* | All: min `1`, med `1.0`, mean `1.33`, max `2`; Test: all `1` (`[1, 1, 1, 1]`); Pseudo test: `[1, 7, 1, 1, 1, 1, 2, 1, 2, 3]` (mean `2.0`) |
| **healthapp** | Measured (PROXY) | `35` (top: `Step_LSC` 81,216, `Step_SPUtils` 56,057, `Step_ExtSDM` 54,857) | `755 / 259 / 212` (total `1,226`, `600 s` windows) | `66` of `194` (`60` `E*`, `6` `N*`) | `16` bursts (`17` High units) / `4` bursts (`5` High units) *(PROXY)* | All: min `1`, med `1.0`, mean `1.06`, max `2`; Test: `[1, 2, 1, 1]` (mean `1.25`) |
| **proxifier** | Measured (PROXY) | `52` (top: `chrome.exe` 8,419, `chrome.exe *64` 8,196, `Dropbox.exe` 893) | `2,594 / 504 / 248` (total `3,346`, `5 s` windows) | `6` of `12` (`6` `E*`, `0` `N*`) | `24` bursts (`29` High units) / `8` bursts (`9` High units) *(PROXY)* | All: min `1`, med `1.0`, mean `1.21`, max `3`; Test: `[1, 1, 1, 1, 1, 1, 2, 1]` (mean `1.12`) |
| **bgl** | TBD (data not available) | TBD (data not available) | TBD (data not available) | TBD (data not available) | TBD (data not available) | TBD (data not available) |
| **hdfs** | TBD (data not available) | TBD (data not available) | TBD (data not available) | TBD (data not available) | TBD (data not available) | TBD (data not available) |
| **windows** | TBD (data not available) | TBD (data not available) | TBD (data not available) | TBD (data not available) | TBD (data not available) | TBD (data not available) |

## 2. Feasibility Assessment for Milestone 3 Rules

1. **Shared-component correlation rule ("a link needs time order + shared component + a significant lagged test"):**
   - **OpenSSH (`1` component: `sshd`):** Every window shares `sshd`, so the shared-component constraint provides **no filtering power** on OpenSSH.
   - **HealthApp (`35` components, `600 s` windows):** High-severity windows touch between `9` and `30` distinct components (median `17.0`), so almost any two 10-minute anomalies share at least one component; component matching should be restricted to the dominant/anomalous component rather than any component present in the window.
   - **Proxifier (`52` components, `5 s` windows):** High-severity windows touch `1` to `7` components (median `1.0`), making shared-component filtering meaningful here (though `chrome.exe` vs `chrome.exe *64` are split into separate component names).
2. **Granger causality on the top 20 event types (`>= 20` occurrences):**
   - **OpenSSH (`29 >= 20`) & HealthApp (`66 >= 20`):** Both have more than 20 event types with `>= 20` occurrences, so selecting the top 20 frequent templates is feasible. Note that `600 s` non-empty windows can have time gaps when traffic is idle, so lagged tests must operate on a regular time grid or account for missing intervals.
   - **Proxifier (`6 >= 20`):** Only `6` of `12` templates reach `>= 20` occurrences, so "top 20" collapses to at most `6` templates, and `5 s` windows span `96.33` days sparsely (`3,346` non-empty windows), meaning regular-lag Granger tests need careful gap handling.
3. **Burst counts on the held-out `test` split:**
   - Test-split High-severity burst counts are small (`4` on OpenSSH PROXY, `4` on HealthApp PROXY, `8` on Proxifier PROXY; `10` on OpenSSH PSEUDO), and nearly all bursts are single-window (`median = 1.0`). Any burst-level early-warning metric on these test splits will have wide confidence intervals and low statistical power.
