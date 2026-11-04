# Run after reviewing the repository in GitHub. Uses GitHub CLI (gh).
# Install gh: https://cli.github.com/ ; then run `gh auth login`.
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) { throw 'GitHub CLI (gh) is required. Install it from https://cli.github.com/' }
gh auth status
# Creates a NEW PRIVATE repository under the connected GitHub account.
gh repo create Demonf00/wafer-ssl-repro --private --source . --remote origin --push
Write-Host 'Repository: https://github.com/Demonf00/wafer-ssl-repro'
