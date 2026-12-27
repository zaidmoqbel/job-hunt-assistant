# Creates .env with freshly generated random secrets. Run ONCE from anywhere:
#
#   powershell -ExecutionPolicy Bypass -File scripts\make_env.ps1
#
# It refuses to overwrite an existing .env. The password and encryption key are written
# to the file and never printed. Works in Windows PowerShell 5 and PowerShell 7.

$ErrorActionPreference = "Stop"

# Pinned n8n version: 3.4.1 is the first release n8n announced as stable v3 (Dec 2026).
# Change it here (or in .env afterwards) to move to a newer stable release.
$n8nVersion = "3.4.1"

$root = Split-Path -Parent $PSScriptRoot
$envPath = Join-Path $root ".env"
if (Test-Path $envPath) {
    Write-Host ".env already exists, so I did not touch it. Delete it first if you want a new one."
    exit 1
}

$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
function New-RandomBytes([int]$count) {
    $bytes = New-Object byte[] $count
    $rng.GetBytes($bytes)
    return , $bytes
}

# 64 hex characters for the n8n credential encryption key
$key = -join ((New-RandomBytes 32) | ForEach-Object { $_.ToString("x2") })

# 28-character letters-and-digits password (symbols can break the Postgres connection URL)
$alphabet = [char[]]"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
$password = -join ((New-RandomBytes 28) | ForEach-Object { $alphabet[$_ % $alphabet.Length] })

$content = @"
# Local settings for the job-hunt assistant. This file is gitignored: never commit or share it.

# --- Postgres
POSTGRES_USER=jobhunt
POSTGRES_PASSWORD=$password
POSTGRES_DB=jobhunt

# --- n8n
N8N_VERSION=$n8nVersion
N8N_ENCRYPTION_KEY=$key

# --- Telegram (fill in at the Telegram step; see README)
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
"@

# UTF-8 without a BOM, so docker compose reads the first line cleanly.
[System.IO.File]::WriteAllText($envPath, $content, (New-Object System.Text.UTF8Encoding($false)))

Write-Host ".env created at $envPath"
Write-Host "Postgres password and n8n encryption key were generated and saved there (not displayed)."
Write-Host "Back the file up somewhere private: losing the key makes stored n8n credentials unreadable."
