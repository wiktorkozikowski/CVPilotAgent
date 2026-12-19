# Starts CVPilot locally: the web app with the login, the agent and the offer
# index in one process.
#
#   powershell -ExecutionPolicy Bypass -File start.ps1
#
# The first time, build the offer index and create the account:
#   uv run python -m offer_server.update --seed data/offers_sample_justjoin.json data/offers_sample_rocketjobs.json
#   uv run python -m agent_project.auth

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

if (-not (Test-Path "var/index/index.npz")) {
    Write-Host "Building the missing index from sample offers..."
    uv run python -m offer_server.update --seed data/offers_sample_justjoin.json data/offers_sample_rocketjobs.json
}
if (-not (Test-Path "var/account.json")) {
    Write-Host "Create a local account with a password of at least 10 characters."
    uv run python -m agent_project.auth
}

uv run python -m agent_project.web
