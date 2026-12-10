<#
.SYNOPSIS  Put the staged Nodus builds in place (STAGED_NODUS_BUILDS.md). Only while the stack is down: Apache-Service.ps1
-Restart and -Start call it between stopping and starting. A tree is installed whole or not at all.

For each tree with a next.json (Stage-NodusBuild.ps1): every staged file must still have the sha256 its stage.json
names, and every live file it replaces must be free (no process holds it). Then the live files it replaces are copied
to <record>\replaced\, the staged files are copied over them, <record>\installed.json records what was done, and
next.json becomes current.json (the one before it, previous.json). Anything refused leaves the live tree as it was and
next.json where it is, for the next restart; the exit code is then 2.

  .\Install-StagedNodus.ps1            install what is staged
  .\Install-StagedNodus.ps1 -Check     say what it would do and whether anything holds the files; change nothing
  .\Install-StagedNodus.ps1 -Rollback  put back what the current install replaced (stack down), current -> next
#>
param([ValidateSet('all', 'service', 'router')][string]$Tree = 'all',
      [string]$StateDir = $(if ($env:MEOWDOKU_STATE_DIR) { $env:MEOWDOKU_STATE_DIR } else { 'C:\dev\Powershell\srv\state' }),
      [switch]$Check, [switch]$Rollback)
$ErrorActionPreference = 'Stop'
$StagedRoot = Join-Path $StateDir 'products\nodus-staged'
if (-not (Test-Path -LiteralPath $StagedRoot)) { Write-Host 'Nothing staged.'; exit 0 }

function Test-Free([string]$path) {
    if (-not (Test-Path -LiteralPath $path)) { return $true }
    try { $s = [IO.File]::Open($path, 'Open', 'ReadWrite', 'None'); $s.Close(); return $true } catch { return $false }
}
function Read-Json([string]$path) { Get-Content -LiteralPath $path -Raw | ConvertFrom-Json }

$refused = $false
$trees = Get-ChildItem -LiteralPath $StagedRoot -Directory | Where-Object { $Tree -eq 'all' -or $_.Name -eq $Tree }
foreach ($t in $trees) {
    $name = $t.Name
    $pointer = Join-Path $t.FullName $(if ($Rollback) { 'current.json' } else { 'next.json' })
    if (-not (Test-Path -LiteralPath $pointer)) { continue }
    $record = (Read-Json $pointer).record
    $recordDir = Join-Path $t.FullName $record
    $stage = Read-Json (Join-Path $recordDir 'stage.json')
    $live = $stage.live_dir

    if ($Rollback) {
        $installed = Read-Json (Join-Path $recordDir 'installed.json')
        $held = @($stage.files | ForEach-Object { Join-Path $live $_.name } | Where-Object { -not (Test-Free $_) })
        if ($held) { Write-Warning "${name}: not rolled back, held by a running process: $($held -join ', ')"; $refused = $true; continue }
        if ($Check) { Write-Host "${name}: would put back $(@($installed.replaced).Count) files and remove $(@($installed.added).Count)"; continue }
        foreach ($f in @($installed.replaced)) { Copy-Item -LiteralPath (Join-Path $recordDir "replaced\$f") -Destination (Join-Path $live $f) -Force }
        foreach ($f in @($installed.added)) { Remove-Item -LiteralPath (Join-Path $live $f) -ErrorAction SilentlyContinue }
        Move-Item -LiteralPath $pointer -Destination (Join-Path $t.FullName 'next.json') -Force
        $prev = Join-Path $t.FullName 'previous.json'
        if (Test-Path -LiteralPath $prev) { Move-Item -LiteralPath $prev -Destination (Join-Path $t.FullName 'current.json') -Force }
        Write-Host "${name}: rolled back $record (it is staged again; Stage-NodusBuild.ps1 or a new stage replaces it)"
        continue
    }

    # The staged files as frozen, and the live files free.
    $bad = @($stage.files | Where-Object {
        $p = Join-Path $recordDir "files\$($_.name)"
        -not (Test-Path -LiteralPath $p) -or (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash -ne $_.sha256 })
    if ($bad) { Write-Warning "${name}: not installed, staged files changed since staging: $(($bad | ForEach-Object name) -join ', ')"; $refused = $true; continue }
    $held = @($stage.files | ForEach-Object { Join-Path $live $_.name } | Where-Object { -not (Test-Free $_) })
    if ($held) { Write-Warning "${name}: not installed, held by a running process: $($held -join ', ')"; $refused = $true; continue }
    $commit = $stage.commit.Substring(0, 8)
    if ($Check) { Write-Host "${name}: would install $record (commit $commit, $(@($stage.files).Count) files) into $live; nothing holds them"; continue }

    $replaced = @(); $added = @(); $copied = @()
    $installedPath = Join-Path $recordDir 'installed.json'
    $current = Join-Path $t.FullName 'current.json'
    $previous = Join-Path $t.FullName 'previous.json'
    $publicationPaths = @($pointer, $current, $previous, $installedPath)
    $before = @{}
    foreach ($path in $publicationPaths) {
        $before[$path] = if (Test-Path -LiteralPath $path) { [IO.File]::ReadAllBytes($path) } else { $null }
    }

    try {
        New-Item -ItemType Directory -Force -Path (Join-Path $recordDir 'replaced') | Out-Null
        foreach ($f in $stage.files) {
            $target = Join-Path $live $f.name
            if (Test-Path -LiteralPath $target) {
                $backup = Join-Path $recordDir "replaced\$($f.name)"
                if (Test-Path -LiteralPath $backup) {
                    if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne
                        (Get-FileHash -LiteralPath $backup -Algorithm SHA256).Hash) {
                        throw "the existing replacement backup for $($f.name) differs from the live file"
                    }
                } else {
                    # Publish only a complete backup. A failed copy must leave retry free to back up the live file.
                    $pendingBackup = "$backup.$([guid]::NewGuid().ToString('N')).tmp"
                    try {
                        Copy-Item -LiteralPath $target -Destination $pendingBackup
                        [IO.File]::Move($pendingBackup, $backup)
                    } finally {
                        [IO.File]::Delete($pendingBackup)
                    }
                }
                $replaced += $f.name
            } else { $added += $f.name }
        }

        foreach ($f in $stage.files) {
            $copied += $f.name
            Copy-Item -LiteralPath (Join-Path $recordDir "files\$($f.name)") -Destination (Join-Path $live $f.name) -Force
        }
        [ordered]@{ installed_at = (Get-Date).ToString('o'); replaced = $replaced; added = $added } | ConvertTo-Json |
            Set-Content -LiteralPath $installedPath -Encoding utf8
        if (Test-Path -LiteralPath $current) { Move-Item -LiteralPath $current -Destination $previous -Force }
        Move-Item -LiteralPath $pointer -Destination $current -Force
    } catch {
        $failure = $_.Exception.Message
        $restoreErrors = @()
        foreach ($f in $copied) {
            $target = Join-Path $live $f
            try {
                if ($replaced -contains $f) {
                    Copy-Item -LiteralPath (Join-Path $recordDir "replaced\$f") -Destination $target -Force
                } elseif (Test-Path -LiteralPath $target) {
                    Remove-Item -LiteralPath $target -Force
                }
            } catch { $restoreErrors += "$($f): $($_.Exception.Message)" }
        }
        foreach ($path in $publicationPaths) {
            try {
                $oldBytes = $before[$path]
                if ($null -eq $oldBytes) {
                    if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Force }
                } elseif (-not (Test-Path -LiteralPath $path) -or
                          [Convert]::ToBase64String([IO.File]::ReadAllBytes($path)) -cne
                          [Convert]::ToBase64String($oldBytes)) {
                    [IO.File]::WriteAllBytes($path, $oldBytes)
                }
            } catch { $restoreErrors += "$($path): $($_.Exception.Message)" }
        }
        if ($restoreErrors) { throw "$($name): install failed ($failure); restoration incomplete: $($restoreErrors -join '; ')" }
        Write-Warning "$($name): install failed ($failure); live files and pointers were put back"
        $refused = $true; continue
    }
    Write-Host "${name}: installed $record (commit $commit, $(@($stage.files).Count) files) into $live"
}
if ($refused) { exit 2 }
exit 0
