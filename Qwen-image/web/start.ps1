param(
    [ValidateSet('preview', 'dev')][string]$Mode = 'preview',
    [string]$NodePath = '',
    [switch]$SkipBuild
)
$ErrorActionPreference = 'Stop'
$minimumVersion = [version]'22.23.4'
$candidates = @()
if ($NodePath) { $candidates += $NodePath }
$systemNode = Get-Command node.exe -ErrorAction SilentlyContinue
if ($systemNode) { $candidates += $systemNode.Source }
$portableRoot = Join-Path $env:TEMP 'node22'
if (Test-Path -LiteralPath $portableRoot) {
    $candidates += @(Get-ChildItem -LiteralPath $portableRoot -Directory | ForEach-Object { Join-Path $_.FullName 'node.exe' })
}
$selectedNode = $null
foreach ($candidate in ($candidates | Select-Object -Unique)) {
    if (-not (Test-Path -LiteralPath $candidate)) { continue }
    try {
        $versionText = (& $candidate --version).Trim().TrimStart('v')
        if ([version]$versionText -ge $minimumVersion) { $selectedNode = $candidate; break }
    } catch { continue }
}
if (-not $selectedNode) { throw 'Node.js >= 22.23.4 is required. Install it or pass -NodePath.' }

# Resolve a complete npm installation before changing PATH; portable Node may lack npm files.
$npmCommand = Get-Command npm.cmd -ErrorAction SilentlyContinue
$npmCandidates = @()
if ($npmCommand) { $npmCandidates += (Join-Path (Split-Path $npmCommand.Source) 'node_modules\npm\bin\npm-cli.js') }
$npmCandidates += (Join-Path (Split-Path $selectedNode) 'node_modules\npm\bin\npm-cli.js')
$npmCli = $npmCandidates | Where-Object {
    (Test-Path -LiteralPath $_) -and (Test-Path -LiteralPath (Join-Path (Split-Path (Split-Path $_)) 'lib\commands\ci.js'))
} | Select-Object -First 1
if (-not $npmCli) { throw 'A complete npm installation is required.' }
$env:PATH = (Split-Path $selectedNode) + ';' + $env:PATH
Push-Location $PSScriptRoot
try {
    if (-not (Test-Path -LiteralPath 'node_modules\astro\package.json')) {
        & $selectedNode $npmCli ci --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) { throw 'npm ci failed.' }
    }
    $astroPackage = Get-Content -LiteralPath 'node_modules\astro\package.json' -Raw | ConvertFrom-Json
    $astroRelative = if ($astroPackage.bin -is [string]) { $astroPackage.bin } else { $astroPackage.bin.astro }
    $astroCli = Join-Path $PSScriptRoot (Join-Path 'node_modules\astro' $astroRelative)
    if ($Mode -eq 'dev') {
        & $selectedNode 'scripts/prepare-assets.mjs'
        if ($LASTEXITCODE -ne 0) { throw 'Preparing reader assets failed.' }
    } elseif (-not $SkipBuild -or -not (Test-Path -LiteralPath 'dist\index.html')) {
        & $selectedNode $npmCli run build
        if ($LASTEXITCODE -ne 0) { throw 'Reader build failed.' }
    }
    Write-Host 'Qwen-Image reader: http://127.0.0.1:4322/'
    & $selectedNode $astroCli $Mode --host 127.0.0.1 --port 4322
} finally {
    Pop-Location
}
