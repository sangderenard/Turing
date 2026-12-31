<#
.SYNOPSIS  Stage a Nodus build for the next restart (STAGED_NODUS_BUILDS.md). Safe while the stack runs.

The live stack loads its Nodus binaries from build trees (instances.json): nodus\build-service\Release (the messenger's
nodus_headless.dll, the UI mirror's canvas_tables.dll, the libraries plugin rows link) and nodus\build-router\Release
(udp_router.exe). Building in those trees while the stack runs collides with the files its processes hold. This builds
the same sources in a sibling tree, <live tree>-stage, configured from the live tree's own CMakeCache, and freezes the
outputs that differ from the live ones into a staged record:

  <state>\products\nodus-staged\<tree>\<commit8>-<yyyyMMdd-HHmmss>\files\...   the files, as built
  <state>\products\nodus-staged\<tree>\<record>\stage.json                      source, commit, live dir, sha256 each
  <state>\products\nodus-staged\<tree>\next.json                                the record the next restart installs

Install-StagedNodus.ps1 puts the record in place while the stack is down; Apache-Service.ps1 -Restart and -Start call it
between stopping and starting. Staging again before the restart replaces next.json; nothing live changes here.

  .\Stage-NodusBuild.ps1                   both trees
  .\Stage-NodusBuild.ps1 -Tree service     one tree
  .\Stage-NodusBuild.ps1 -Status           what is staged and what is installed
#>
param([ValidateSet('all', 'service', 'router')][string]$Tree = 'all',
      [string]$Workspace = 'C:\dev\Powershell',
      [string]$StateDir = $(if ($env:MEOWDOKU_STATE_DIR) { $env:MEOWDOKU_STATE_DIR } else { 'C:\dev\Powershell\srv\state' }),
      [string]$CleanSource,
      [string]$SourceCommit,
      [string]$BuildRoot,
      [switch]$Status)
$ErrorActionPreference = 'Stop'
if ($CleanSource -and (-not $BuildRoot -or $SourceCommit -notmatch '^[0-9a-f]{40}$')) {
    throw 'A clean source snapshot needs its exact commit and a separate build root.'
}

# The live build trees and the targets whose outputs the stack loads. Each tree's other outputs (tests) are not staged.
$Trees = [ordered]@{
    service = @{ Live = 'nodus\build-service'; Targets = @('nodus_headless', 'canvas_tables') }
    router  = @{ Live = 'nodus\build-router';  Targets = @('udp_router') }
}
# The configure options a stage tree takes from its live tree's CMakeCache (those present there). The vcpkg tree is the
# live tree's, read only: manifest install is off in the stage tree, so a package the manifest gained since the live
# tree was configured fails the stage configure instead of changing the live tree's dependencies.
$CarriedOptions = @('CMAKE_TOOLCHAIN_FILE', 'VCPKG_INSTALLED_DIR', 'VCPKG_TARGET_TRIPLET', 'VCPKG_MANIFEST_DIR',
                    'NODUS_ENABLE_TORCH', 'NODUS_OPENSSL_ROOT', 'NODUS_PYTHON_EXECUTABLE', 'NODUS_TENSOR_CALCULATOR_ROOT',
                    'NODUS_CUDA_TOOLKIT_ROOT', 'Python3_EXECUTABLE')
$StagedKinds = @('.dll', '.exe', '.lib')
$StagedRoot = Join-Path $StateDir 'products\nodus-staged'

function Read-Cache([string]$cache) {
    $values = @{}
    foreach ($line in Get-Content -LiteralPath $cache) {
        if ($line -match '^([A-Za-z0-9_\-\.]+):([A-Z]+)=(.*)$') { $values[$Matches[1]] = @{ Type = $Matches[2]; Value = $Matches[3] } }
    }
    $values
}

function Show-Status {
    foreach ($name in $Trees.Keys) {
        $dir = Join-Path $StagedRoot $name
        foreach ($which in 'next', 'current', 'previous') {
            $p = Join-Path $dir "$which.json"
            if (Test-Path -LiteralPath $p) {
                $r = Get-Content -LiteralPath $p -Raw | ConvertFrom-Json
                $s = Get-Content -LiteralPath (Join-Path $dir "$($r.record)\stage.json") -Raw | ConvertFrom-Json
                Write-Host ("{0,-8} {1,-9} {2}  commit {3}{4}, {5} files, staged {6}" -f $name, $which, $r.record, $s.commit.Substring(0, 8),
                            $(if ($s.dirty) { ' (dirty)' } else { '' }), @($s.files).Count, $s.staged_at)
            } elseif ($which -ne 'previous') { Write-Host ("{0,-8} {1,-9} none" -f $name, $which) }
        }
    }
}
if ($Status) { Show-Status; exit 0 }

$names = if ($Tree -eq 'all') { @($Trees.Keys) } else { @($Tree) }
foreach ($name in $names) {
    $t = $Trees[$name]
    $live = Join-Path $Workspace $t.Live
    $stage = "$live-stage"
    $liveCache = Join-Path $live 'CMakeCache.txt'
    if (-not (Test-Path -LiteralPath $liveCache)) { throw "${name}: no live tree at $live (no CMakeCache.txt)" }
    $cache = Read-Cache $liveCache
    $source = $cache['CMAKE_HOME_DIRECTORY'].Value
    $targets = @($t.Targets)
    if ($CleanSource) {
        $source = if ($name -eq 'router') { Join-Path $CleanSource 'tools/udp_router' } else { $CleanSource }
        $stage = Join-Path $BuildRoot $name
        if ($name -eq 'service') { $targets += @('nodus_python_row', 'nodus_row_host') }
    }

    # Configure the stage tree once, as the live tree is configured.
    if (-not (Test-Path -LiteralPath (Join-Path $stage 'CMakeCache.txt'))) {
        $cfg = @('-S', $source, '-B', $stage, '-G', $cache['CMAKE_GENERATOR'].Value)
        if ($cache['CMAKE_GENERATOR_PLATFORM']) { $cfg += @('-A', $cache['CMAKE_GENERATOR_PLATFORM'].Value) }
        foreach ($key in $CarriedOptions) {
            if ($cache[$key]) { $cfg += "-D$key`:$($cache[$key].Type -replace '^UNINITIALIZED$', 'STRING')=$($cache[$key].Value)" }
        }
        if ($cache['VCPKG_INSTALLED_DIR']) { $cfg += '-DVCPKG_MANIFEST_INSTALL:BOOL=OFF' }
        Write-Host "`n>> ${name}: configure $stage" -ForegroundColor Cyan
        & cmake @cfg | Out-Host
        if ($LASTEXITCODE -ne 0) {
            Remove-Item -LiteralPath (Join-Path $stage 'CMakeCache.txt') -ErrorAction SilentlyContinue   # configure again next time
            throw "${name}: configure failed"
        }
    }

    # Build the declared targets from the source as it is now.
    $commit = if ($CleanSource) { $SourceCommit } else { (& git -C $source rev-parse HEAD).Trim() }
    $dirty = -not $CleanSource -and [bool](& git -C $source status --porcelain --untracked-files=no)
    Write-Host "`n>> ${name}: build $($targets -join ', ') at $($commit.Substring(0, 8))$(if ($dirty) { ' (uncommitted changes)' })" -ForegroundColor Cyan
    & cmake --build $stage --config Release --target @($targets) | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "${name}: build failed; nothing staged" }

    # What differs from the live tree's outputs: the files the next restart puts in place.
    $liveOut = Join-Path $live 'Release'
    $changed = @()
    foreach ($f in Get-ChildItem -LiteralPath (Join-Path $stage 'Release') -File | Where-Object { $StagedKinds -contains $_.Extension.ToLower() }) {
        $hash = (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash
        $target = Join-Path $liveOut $f.Name
        $liveHash = if (Test-Path -LiteralPath $target) { (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash } else { $null }
        if ($hash -ne $liveHash) { $changed += [pscustomobject]@{ name = $f.Name; sha256 = $hash; bytes = $f.Length; adds = ($null -eq $liveHash); path = $f.FullName } }
    }
    $treeDir = Join-Path $StagedRoot $name
    if (-not $changed -and -not $CleanSource) {
        Write-Host "${name}: the live tree already has these outputs; nothing staged."
        Remove-Item -LiteralPath (Join-Path $treeDir 'next.json') -ErrorAction SilentlyContinue
        continue
    }

    # Freeze them: the stage tree may be rebuilt before the restart; the record may not.
    $record = "$($commit.Substring(0, 8))-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
    $recordDir = Join-Path $treeDir $record
    New-Item -ItemType Directory -Force -Path (Join-Path $recordDir 'files') | Out-Null
    foreach ($c in $changed) { Copy-Item -LiteralPath $c.path -Destination (Join-Path $recordDir "files\$($c.name)") }
    $stageJson = [ordered]@{
        version = 1; tree = $name; live_dir = $liveOut; source = $source; commit = $commit; dirty = $dirty
        targets = $targets; staged_at = (Get-Date).ToString('o'); stage_tree = $stage
        files = @($changed | ForEach-Object { [ordered]@{ name = $_.name; sha256 = $_.sha256; bytes = $_.bytes; adds = $_.adds } })
    }
    $stageJson | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $recordDir 'stage.json') -Encoding utf8
    [ordered]@{ record = $record } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $treeDir 'next.json') -Encoding utf8
    Write-Host "${name}: staged $record ($($changed.Count) files: $(($changed | ForEach-Object name) -join ', ')); the next restart installs it."
}
Write-Host ''
Show-Status
