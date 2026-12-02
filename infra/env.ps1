<#
.SYNOPSIS
    Load .env and configure optional proxy / Hugging Face mirror variables for lostctx (Windows PowerShell).

.DESCRIPTION
    Dot-source this script so exported variables persist in the current PowerShell session:
        . .\infra\env.ps1 -Check
        . .\infra\env.ps1 -ProxyUrl http://127.0.0.1:8080 -Check
        . .\infra\env.ps1 -ClearProxy

    Read-only status check can also be invoked directly:
        .\infra\env.ps1 -Check

    Whenever any proxy variable is active, loopback hosts (127.0.0.1,localhost,::1) are
    automatically added to NO_PROXY so local WorkSuite, FalkorDB, and tunneled vLLM bypass the proxy.
#>
[CmdletBinding()]
param(
    [string]$EnvFile = "",
    [switch]$Override,
    [string]$ProxyUrl = "",
    [switch]$ClearProxy,
    [switch]$HfMirror,
    [string]$HfEndpoint = "",
    [switch]$NoHfMirror,
    [switch]$Check
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent $scriptDir
if ([string]::IsNullOrWhiteSpace($EnvFile)) {
    $EnvFile = Join-Path $repoRoot ".env"
}

$isDotSourced = ($MyInvocation.InvocationName -eq ".")
if (-not $isDotSourced -and -not $Check) {
    Write-Warning "infra/env.ps1 was executed in a child scope, so environment variables will not persist."
    Write-Host "Run with dot-sourcing instead:"
    Write-Host "  . .\infra\env.ps1"
    Write-Host "Or run a read-only check:"
    Write-Host "  .\infra\env.ps1 -Check"
    exit 1
}

function Strip-EnvQuotes {
    param([string]$Value)
    if ($Value.Length -ge 2) {
        if (($Value.StartsWith('"') -and $Value.EndsWith('"')) -or
            ($Value.StartsWith("'") -and $Value.EndsWith("'"))) {
            return $Value.Substring(1, $Value.Length - 2)
        }
    }
    return $Value
}

function Ensure-LoopbackNoProxy {
    $current = ""
    if (-not [string]::IsNullOrWhiteSpace($env:NO_PROXY)) {
        $current = $env:NO_PROXY
    }
    $items = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($current)) {
        foreach ($part in ($current -split ",")) {
            $trimmed = $part.Trim()
            if (-not [string]::IsNullOrWhiteSpace($trimmed) -and -not $items.Contains($trimmed)) {
                $items.Add($trimmed)
            }
        }
    }
    foreach ($loopback in @("127.0.0.1", "localhost", "::1")) {
        if (-not $items.Contains($loopback)) {
            $items.Add($loopback)
        }
    }
    $env:NO_PROXY = ($items -join ",")
}

function Get-RedactedKeyStatus {
    param([string]$Name)
    $val = [System.Environment]::GetEnvironmentVariable($Name, "Process")
    if (-not [string]::IsNullOrWhiteSpace($val)) {
        return "set (len=$($val.Length))"
    }
    return "unset"
}

if (Test-Path -LiteralPath $EnvFile -PathType Leaf) {
    $lines = Get-Content -LiteralPath $EnvFile -Encoding UTF8
    foreach ($rawLine in $lines) {
        $line = $rawLine.Trim()
        if ([string]::IsNullOrWhiteSpace($line) -or $line.StartsWith("#")) {
            continue
        }
        if ($line -match "^export\s+(.+)$") {
            $line = $Matches[1].Trim()
        }
        $eqIndex = $line.IndexOf("=")
        if ($eqIndex -lt 1) {
            continue
        }
        $key = $line.Substring(0, $eqIndex).Trim()
        $val = Strip-EnvQuotes ($line.Substring($eqIndex + 1).Trim())

        if ($key -notmatch "^[A-Za-z_][A-Za-z0-9_]*$") {
            continue
        }
        if ([string]::IsNullOrWhiteSpace($val)) {
            continue
        }

        $existing = [System.Environment]::GetEnvironmentVariable($key, "Process")
        if (-not $Override -and -not [string]::IsNullOrWhiteSpace($existing)) {
            continue
        }

        if ($key -in @("HF_HOME", "LOSTCTX_DATA_DIR", "LOSTCTX_RAW_DATA")) {
            if (-not [System.IO.Path]::IsPathRooted($val)) {
                $val = [System.IO.Path]::GetFullPath((Join-Path $repoRoot $val))
            }
        }

        [System.Environment]::SetEnvironmentVariable($key, $val, "Process")
    }
}

if ($ClearProxy) {
    foreach ($varName in @("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")) {
        [System.Environment]::SetEnvironmentVariable($varName, $null, "Process")
    }
} elseif (-not [string]::IsNullOrWhiteSpace($ProxyUrl)) {
    $env:HTTP_PROXY = $ProxyUrl
    $env:HTTPS_PROXY = $ProxyUrl
    $env:ALL_PROXY = $ProxyUrl
}

if (-not [string]::IsNullOrWhiteSpace($env:HTTP_PROXY) -or
    -not [string]::IsNullOrWhiteSpace($env:HTTPS_PROXY) -or
    -not [string]::IsNullOrWhiteSpace($env:ALL_PROXY)) {
    Ensure-LoopbackNoProxy
}

if ($NoHfMirror) {
    [System.Environment]::SetEnvironmentVariable("HF_ENDPOINT", $null, "Process")
} elseif ($HfMirror -or -not [string]::IsNullOrWhiteSpace($HfEndpoint)) {
    $resolvedHf = $HfEndpoint
    if ([string]::IsNullOrWhiteSpace($resolvedHf)) {
        $resolvedHf = "https://hf-mirror.com"
    }
    $env:HF_ENDPOINT = $resolvedHf
    if ([string]::IsNullOrWhiteSpace($env:HF_HUB_ENABLE_HF_TRANSFER)) {
        $env:HF_HUB_ENABLE_HF_TRANSFER = "1"
    }
}

if ($Check) {
    $envState = if (Test-Path -LiteralPath $EnvFile -PathType Leaf) { "present" } else { "missing" }
    $falkorHost = if ([string]::IsNullOrWhiteSpace($env:FALKORDB_HOST)) { "127.0.0.1" } else { $env:FALKORDB_HOST }
    $falkorPort = if ([string]::IsNullOrWhiteSpace($env:FALKORDB_PORT)) { "6379" } else { $env:FALKORDB_PORT }

    Write-Host "=== lostctx environment check ==="
    Write-Host ("  repo              : {0}" -f (Split-Path -Leaf $repoRoot))
    Write-Host ("  dotenv            : {0} ({1})" -f (Split-Path -Leaf $EnvFile), $envState)
    Write-Host ("  ANTHROPIC_API_KEY : {0}" -f (Get-RedactedKeyStatus "ANTHROPIC_API_KEY"))
    Write-Host ("  OPENAI_API_KEY    : {0}" -f (Get-RedactedKeyStatus "OPENAI_API_KEY"))
    Write-Host ("  GEMINI_API_KEY    : {0}" -f (Get-RedactedKeyStatus "GEMINI_API_KEY"))
    Write-Host ("  DEEPSEEK_API_KEY  : {0}" -f (Get-RedactedKeyStatus "DEEPSEEK_API_KEY"))
    Write-Host ("  VLLM_BASE_URL     : {0}" -f $(if ($env:VLLM_BASE_URL) { $env:VLLM_BASE_URL } else { "<unset>" }))
    Write-Host ("  FALKORDB          : {0}:{1}" -f $falkorHost, $falkorPort)
    Write-Host ("  HTTP_PROXY        : {0}" -f $(if ($env:HTTP_PROXY) { $env:HTTP_PROXY } else { "<direct>" }))
    Write-Host ("  HTTPS_PROXY       : {0}" -f $(if ($env:HTTPS_PROXY) { $env:HTTPS_PROXY } else { "<direct>" }))
    Write-Host ("  ALL_PROXY         : {0}" -f $(if ($env:ALL_PROXY) { $env:ALL_PROXY } else { "<direct>" }))
    Write-Host ("  NO_PROXY          : {0}" -f $(if ($env:NO_PROXY) { $env:NO_PROXY } else { "<unset>" }))
    Write-Host ("  HF_ENDPOINT       : {0}" -f $(if ($env:HF_ENDPOINT) { $env:HF_ENDPOINT } else { "<default>" }))
    Write-Host ("  HF_HOME           : {0}" -f $(if ($env:HF_HOME) { $env:HF_HOME } else { "<unset>" }))
}

Remove-Item Function:\Strip-EnvQuotes, Function:\Ensure-LoopbackNoProxy, Function:\Get-RedactedKeyStatus -ErrorAction SilentlyContinue
