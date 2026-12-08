# LogPulse – multi-agent log intelligence

Bosch BGSW AI Hackathon (7–8 Dec 2026). LogPulse learns what "normal" looks like in each system's logs, flags what is
different with the exact log lines as proof, and explains why. ML does the detecting, agents do the reasoning, code
checks every number.

- **Source of truth:** [`docs/PROJECT-CONTEXT.md`](docs/PROJECT-CONTEXT.md): problem, architecture, results (§9),
  decisions (§10), glossary of every term (§13).
- **Working rules for the coding assistant:** [`CLAUDE.md`](CLAUDE.md).
- **Datasets:** 6 LogHub systems: HDFS, BGL (labelled), Windows (first 2M lines), HealthApp, OpenSSH, Proxifier.

## 1. Set up (once per machine)
Needs Python 3.11 on Windows.

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set `LOGPULSE_DATA` to the folder that holds (or will hold) the data, e.g. `LOGPULSE_DATA=E:\BGSW\data`.
Without it the code uses `D:\bosch\data`. Leave `LLM_MODEL` and the keys empty: the agents then run on their rules path.

**Data is not in git.** Either copy a processed `data\` folder **and** the `artifacts\` folder from a teammate (fast),
or rebuild it:

```powershell
.venv\Scripts\python -m logpulse.cli download --dataset all   # uses local archives if present, else downloads from LogHub (~2 GB)
.venv\Scripts\python -m logpulse.cli all --dataset all        # parse -> profile -> chunk -> detect -> evaluate -> analyse (~20 min, mostly HDFS)
```

## 2. Run locally

```powershell
.venv\Scripts\streamlit run logpulse/ui/app.py
```

Open http://127.0.0.1:8501. Useful commands:

| Command | What it does |
|---|---|
| `.venv\Scripts\python -m logpulse.cli all --dataset openssh` | Whole pipeline for one dataset |
| `.venv\Scripts\python -m logpulse.cli analyse --dataset bgl` | Re-run only the agents (seconds) |
| `.venv\Scripts\python -m logpulse.cli parser-accuracy --dataset all` | Parser accuracy on the LogHub 2k samples |
| `.venv\Scripts\python -m logpulse.eval.report` | Results table (PROJECT-CONTEXT §9) |
| `.venv\Scripts\python -m logpulse.eval.rerun_diff --dataset openssh` | After running `detect` twice: must print "identical" |
| `.venv\Scripts\python -m tests.test_agents` | Critic + code gate reject an invented number (then re-run `analyse --dataset openssh`) |

## 3. Share the dashboard with a link
The app keeps running on this laptop (data never leaves it); an **ngrok** tunnel gives a public link.

One-time setup:
1. Install ngrok:
   ```powershell
   winget install --id Ngrok.Ngrok
   ```
   winget may install an old version. ngrok refuses free accounts on agents older than 3.30
   (`ERR_NGROK_121`, "agent version is too old"), so update it once in a **new** PowerShell window:
   ```powershell
   ngrok update
   ```
2. Sign up free at https://dashboard.ngrok.com and copy your token from
   https://dashboard.ngrok.com/get-started/your-authtoken
3. Open `.env` (in the repo folder, next to `share.ps1`) and add the line
   `NGROK_AUTHTOKEN=<your token>`. `.env` is gitignored, so the token never goes to GitHub.

Then (close any dashboard already running on port 8501 first):

```powershell
powershell -ExecutionPolicy Bypass -File share.ps1
```

It starts the dashboard in **read-only share mode** and prints a link like `https://xxxx.ngrok-free.app`.
Press Ctrl+C to stop both. Without an ngrok account you can try `-Tunnel cloudflare` (needs
`winget install --id Cloudflare.cloudflared`), but Cloudflare often refuses free tunnels on shared networks (HTTP 429).

Know the limits:
- The link works only while this laptop is on and the script window is open.
- The link is random and **changes every time** you restart the script.
- ngrok free shows visitors a one-time warning page first; they click **Visit Site**.
- **Anyone with the link can view** the dashboard (no login). Share mode hides the "Run agents now" button, so
  visitors cannot run anything or change results.
- Speed depends on the laptop's upload. For the live judging demo, show the dashboard on the laptop itself.
- Logs: `runs\share_streamlit*.log`, `runs\share_ngrok*.log` (or `share_cloudflare*`).

## 4. Layout

```
logpulse/
  common/   config, data contracts (schema), stable IDs
  ingest/   adapters per dataset, Drain3 parser, store (DuckDB read side), profile, download
  detect/   features (units + count table), D1 D2 D3 D5 detectors, supervised LightGBM, registry, run
  xai/      SHAP, counterfactual
  agents/   LangGraph: orchestrator, parser agent, log analysis, critic, gate, validator, tools, llm
  eval/     evaluator, synthetic injection, parser accuracy, rerun diff, report
  ui/       Streamlit dashboard
  cli.py    python -m logpulse.cli <command> --dataset <name|all>
share.ps1   dashboard + ngrok tunnel (share link)
```
