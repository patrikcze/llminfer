<#
.SYNOPSIS
    PowerShell Invoke-RestMethod interoperability verification script for llminfer on Windows 11 x64.
    Validates HTTP/HTTPS endpoints with strict certificate verification (never skips TLS validation).
#>
param(
    [Parameter(Mandatory = $true)][string]$BaseUrl,
    [Parameter(Mandatory = $true)][string]$ApiKey,
    [string]$Model = "default"
)

$ErrorActionPreference = "Stop"

Write-Host "[1/5] GET /health/ready"
$ready = Invoke-RestMethod -Uri "$BaseUrl/health/ready" -Method Get
if ($ready.status -ne "ready") { throw "Server not ready" }

$openaiHeaders = @{ Authorization = "Bearer $ApiKey" }
$anthHeaders   = @{ "x-api-key" = $ApiKey; "anthropic-version" = "2023-06-01" }

Write-Host "[2/5] GET /v1/models"
$models = Invoke-RestMethod -Uri "$BaseUrl/v1/models" -Headers $openaiHeaders -Method Get
if ($models.object -ne "list") { throw "Unexpected models response" }

Write-Host "[3/5] POST /v1/chat/completions"
$chatBody = @{
    model       = $Model
    messages    = @(@{ role = "user"; content = "Say hello." })
    max_tokens  = 16
    temperature = 0
} | ConvertTo-Json -Depth 5
$chat = Invoke-RestMethod -Uri "$BaseUrl/v1/chat/completions" -Headers $openaiHeaders -Method Post -ContentType "application/json" -Body $chatBody
if ($chat.object -ne "chat.completion") { throw "Unexpected chat completion object" }

Write-Host "[4/5] POST /v1/responses"
$respBody = @{
    model             = $Model
    input             = "Say ok."
    max_output_tokens = 12
    temperature       = 0
} | ConvertTo-Json -Depth 5
$resp = Invoke-RestMethod -Uri "$BaseUrl/v1/responses" -Headers $openaiHeaders -Method Post -ContentType "application/json" -Body $respBody
if ($resp.object -ne "response") { throw "Unexpected responses object" }

Write-Host "[5/5] POST /v1/messages (Anthropic)"
$anthBody = @{
    model       = $Model
    max_tokens  = 12
    temperature = 0
    messages    = @(@{ role = "user"; content = "Say ok." })
} | ConvertTo-Json -Depth 5
$anth = Invoke-RestMethod -Uri "$BaseUrl/v1/messages" -Headers $anthHeaders -Method Post -ContentType "application/json" -Body $anthBody
if ($anth.type -ne "message") { throw "Unexpected Anthropic message object" }

Write-Host "ALL 5 POWERSHELL INVOKE-RESTMETHOD CHECKS PASSED"
