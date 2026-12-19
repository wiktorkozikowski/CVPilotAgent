# CVPilotAgent

**Designing LLM/VLM Agents** | Wiktor Kozikowski, student ID s495627

[Course deliverables](DELIVERABLES.md) · [Report](docs/report.pdf) · [Trust boundaries](evidence/diagram.md)

## Project brief

CVPilotAgent helps job seekers build a profile, find relevant jobs and keep
a shortlist. A junior developer can import a CV, correct the draft in chat,
confirm the profile and ask which openings require Django. Search results
include a fit score, an explanation and a link to the original listing.
The app does not submit applications or generate CVs.

## Local setup

Use Python 3.12–3.14 and uv. Copy the environment template only on first
setup. Set OPENROUTER_API_KEY privately in .env. Keep keys, account records,
personal profiles, CVs and unreviewed traces out of Git.

~~~sh
uv sync --locked
cp .env.example .env
uv run python -m offer_server.update --seed data/offers_sample_justjoin.json data/offers_sample_rocketjobs.json
uv run python -m agent_project.auth
uv run python -m agent_project.web
~~~

Open http://127.0.0.1:8000 and sign in. On Windows, start.ps1 handles missing
index and account files. Initial indexing downloads the local embedding model.
For CV import, install Docker and [prefetch the pinned image](docs/cv-import.md).
The configured provider receives the rendered CV pages when you request a preview.

## How it works

- Chat uses profile tools to build a draft. Review edits before saving.
  An imported CV can add skills only after individual selection.
- The **Search offers** button runs the [LangGraph workflow](src/agent_project/workflow.py)
  against the [local index](docs/baza-ofert.md). Add an optional question to
  narrow results. The model can ask for clarification, request one revised
  retrieval, answer or report insufficient evidence. Enter the clarification
  in the question field and search again.
- Python resolves batch references against retrieved offers. It combines
  80% model fit and 20% initial ranking, then displays up to 30 matches.
  The chat tools and JSON-only fallback use separate search paths.
- Shortlist additions are reversible. Removal requires confirmation.
  The MCP server exposes a limited set of tools without removal or confirmation.

## Project map and checks

The web server, authentication, agent, profile tools, vision and model client
live under src/agent_project. Indexing and ranking live under src/offer_server.
The [samples](data/offers_data_source.md) retain original multilingual ad text.
The small job_offers.json and profile.json fixtures support offline examples.

~~~sh
uv run pytest
uv run ruff check .
uv run python -m agent_project.mcp_server
~~~

Tests use local fixtures and a hashing embedder. The following commands call
OpenRouter, cost money and replace the corresponding evidence files.

~~~sh
uv run python tests/evaluate_search.py
uv run python tests/evaluate_cv.py --live
uv run python -m agent_project.demo_runs
~~~

Course settings use google/gemma-4-26b-a4b-it, a USD 2 key budget, up to 12
model steps and USD 0.10 per agent run. Cost checks use returned usage and can
only stop subsequent calls. Run fixed cases three times and report mean and
worst results. Review traces before sharing. Course assignments take precedence.

## Server deployment

The systemd examples assume ubuntu and /home/ubuntu/server/CVpilot. Adjust
paths and account names on other hosts. Seed locally unless written permission
for updates is available. Keep the Docker socket private.

~~~sh
cd ~/server/CVpilot && git pull && uv sync --locked --no-dev
sudo cp deploy/cvpilot.env.example /etc/cvpilot.env
sudo chmod 600 /etc/cvpilot.env
sudo nano /etc/cvpilot.env
.venv/bin/python -m agent_project.auth
sudo cp deploy/cvpilot.service deploy/offer-update.service deploy/offer-update.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now cvpilot
journalctl -u cvpilot -f
~~~

Configure /etc/caddy/Caddyfile from deploy/Caddyfile.example, set the hostname,
allow ports 80 and 443 and reload Caddy. Keep port 8000 on loopback.
Enable offer-update.timer only for authorized updates. After an upgrade run
uv sync --locked --no-dev and restart cvpilot. Check systemctl status cvpilot.

To replace the single account, run agent_project.auth again and restart the
service. The account file stores a scrypt hash. Sessions expire after 12 hours
or a restart. Five failed logins trigger a 15-minute lockout.
