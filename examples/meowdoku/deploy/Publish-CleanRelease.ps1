[CmdletBinding()]
param(
    [string]$StateDir = $env:MEOWDOKU_STATE_DIR,
    [string]$Operator = $env:MEOWDOKU_OPERATOR
)
$ErrorActionPreference = 'Stop'

function Invoke-Checked([string]$Exe, [string[]]$Arguments) {
    $output = & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe exited with code $LASTEXITCODE" }
    return $output
}

function Same-Path([string]$Left, [string]$Right) {
    [IO.Path]::GetFullPath($Left) -eq [IO.Path]::GetFullPath($Right)
}

function Read-Json([string]$Path) {
    Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json -AsHashtable
}

function Get-Digest([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Get-LaunchSetting($Instance, [string]$Flag) {
    $index = [array]::IndexOf($Instance.args, $Flag)
    if ($index -lt 0 -or $index + 1 -ge $Instance.args.Count) {
        throw "Missing $Flag for $($Instance.name)"
    }
    return $Instance.args[$index + 1]
}

# The prepared Windows kernel whose recorded sources are exactly $Inputs, or a refusal. It is put down as the staged
# Nodus builds are: <products>/spectral-staged/next.json names a record folder holding stage.json and the module.
function Get-PreparedSpectral([string]$Products, [string]$Inputs) {
    $refusal = 'Prepare the native Spectral extension from the new default before reusing it in a release.'
    $treeDir = Join-Path $Products 'spectral-staged'
    $pointer = Join-Path $treeDir 'next.json'
    if (-not (Test-Path -LiteralPath $pointer -PathType Leaf)) { throw $refusal }
    $recordDir = Join-Path $treeDir (Read-Json $pointer).record
    $stage = Read-Json (Join-Path $recordDir 'stage.json')
    if (($stage.inputs -join "`n") -cne $Inputs) {
        throw "$refusal The prepared one in $recordDir was built from other sources."
    }
    $module = Join-Path $recordDir $stage.name
    if ((Get-Digest $module) -cne $stage.sha256) { throw "The prepared Spectral kernel does not match its receipt: $module" }
    return Get-Item -LiteralPath $module
}

function Format-PublishPath([string]$Path) {
    $Path.Replace('\', '/')
}

function Set-PathReplacement([string]$Old, [string]$New) {
    $oldKey = Format-PublishPath $Old
    $newValue = Format-PublishPath $New
    if ($replacements.ContainsKey($oldKey) -and $replacements[$oldKey] -ne $newValue) {
        throw "Conflicting replacement for $oldKey"
    }
    $replacements[$oldKey] = $newValue
}

if (-not $StateDir -or -not $Operator) { throw 'Use the existing STM operator and state configuration.' }
$StateDir = (Resolve-Path -LiteralPath $StateDir).Path
$policy = Read-Json (Join-Path $PSScriptRoot 'branch_policy.json')
$instancePath = Join-Path $PSScriptRoot 'instances.json'
$liveTuring = (Resolve-Path -LiteralPath $policy.repositories.turing.path).Path
$python = Join-Path $policy.repositories.workspace.path 'srv\python\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    $python = (Invoke-Checked 'py' @('-3.11', '-c', 'import sys; print(sys.executable)') | Select-Object -Last 1).Trim()
}
$credential = Join-Path $StateDir "secrets\operator_credentials\$Operator.secret"
$authArgs = @((Join-Path $liveTuring 'examples/meowdoku/authz.py'), 'script-auth',
    'Update-LiveCheckouts.ps1', '--user', $Operator, '--db', (Join-Path $StateDir 'sql/accounts.db'))
if (Test-Path -LiteralPath $credential -PathType Leaf) { $authArgs += @('--password-file', $credential) }
Invoke-Checked $python $authArgs | Out-Host

$products = Join-Path $StateDir 'products'
$lockPath = Join-Path $products 'stm-clean-publish.lock'
$lock = [IO.File]::Open($lockPath, 'OpenOrCreate', 'Write', 'None')
$envBefore = @{}
try {
    $manifestBefore = Get-Digest $instancePath
    $original = [IO.File]::ReadAllText($instancePath)
    $manifest = $original | ConvertFrom-Json -AsHashtable
    if (-not $manifest.Contains('instances')) { throw 'Expected the configured Windows instance registry.' }
    $channels = [ordered]@{'meowdoku-a' = 'stable'; 'meowdoku-dev' = 'dev'}
    $targets = @($manifest.instances | Where-Object { $_.name -in $channels.Keys -and $_.enabled -ne $false })
    if ($targets.Count -ne $channels.Count) { throw 'Expected the existing Stable and Dev Meowdoku instances.' }
    $oldSource = Split-Path -Parent ([string]$targets[0].code_root)
    if (-not (Test-Path -LiteralPath (Join-Path $oldSource 'source-versions.json') -PathType Leaf)) {
        throw 'Stable must name an existing clean release containing source-versions.json.'
    }
    foreach ($target in $targets) {
        if (-not (Same-Path (Split-Path -Parent ([string]$target.code_root)) $oldSource)) {
            throw 'Stable and Dev must share the source release before publishing.'
        }
    }
    $oldPins = @{}
    foreach ($pin in (Read-Json (Join-Path $oldSource 'source-versions.json'))) { $oldPins[$pin.Name] = $pin.Commit }

    $pins = [ordered]@{}
    foreach ($entry in $policy.repositories.GetEnumerator()) {
        $source = $entry.Value.path
        $ref = 'refs/heads/' + $entry.Value.default
        # Fetch objects only. No checkout, merge, stash, or index update in the active tree.
        $advertised = (Invoke-Checked 'git' @('-C', $source, 'ls-remote', '--exit-code', $policy.remote, $ref)) -split '\s+'
        if ($advertised[0] -notmatch '^[0-9a-f]{40}$' -or $advertised[1] -ne $ref) {
            throw "Could not pin the GitHub default for $($entry.Key)"
        }
        Invoke-Checked 'git' @('-C', $source, 'fetch', '--quiet', '--no-tags', '--no-write-fetch-head', $policy.remote, $advertised[0])
        $pins[$entry.Key] = $advertised[0]
    }

    # The clean source archives do not contain the installed native products.
    $stageNodus = $false
    foreach ($tree in 'service','router') {
        $treeDir = Join-Path $products "nodus-staged/$tree"
        $pointer = Join-Path $treeDir 'next.json'
        if (-not (Test-Path -LiteralPath $pointer)) { $pointer = Join-Path $treeDir 'current.json' }
        $nativeStage = Read-Json (Join-Path $treeDir ((Read-Json $pointer).record + '/stage.json'))
        if ($nativeStage.commit -ne $pins.nodus -or $nativeStage.dirty) {
            $stageNodus = $true
        }
    }
    # The compiled kernels carry over while what they are built from (csrc/CMakeLists.txt: csrc and third_party/fftfree) is
    # the same in both commits. Any change there needs a module prepared from the new sources (Get-PreparedSpectral).
    $spectralInputs = @(foreach ($commit in $oldPins['spectral-analyzer'], $pins['spectral-analyzer']) {
        (Invoke-Checked 'git' @('-C', $policy.repositories['spectral-analyzer'].path, 'ls-tree', $commit, '--', 'csrc', 'third_party/fftfree')) -join "`n"
    })
    if (-not $spectralInputs[1]) { throw 'The new Spectral default has no native sources.' }
    $extension = @(if ($spectralInputs[0] -ceq $spectralInputs[1]) {
        Get-ChildItem -LiteralPath (Join-Path $oldSource 'spectral-analyzer') -File -Filter '_spectral_kernels*.pyd'
    } else {
        Get-PreparedSpectral $products $spectralInputs[1]
    })
    if ($extension.Count -ne 1) { throw 'Expected one existing matching Windows Spectral kernel.' }

    $label = 'release-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + $pins.turing.Substring(0, 8)
    $release = Join-Path $products $label
    $sourceRoot = Join-Path $release 'source'
    $webRoot = Join-Path $release 'web'
    $versions = foreach ($entry in $pins.GetEnumerator()) {
        $name = $entry.Key
        $source = $policy.repositories[$name].path
        $relative = if ($name -eq 'workspace') { '' } else { $name }
        $directory = if ($relative) { Join-Path $sourceRoot $relative } else { $sourceRoot }
        New-Item -ItemType Directory -Path $directory -Force | Out-Null
        $archive = Join-Path $release "$name.zip"
        Invoke-Checked 'git' @('-C', $source, 'archive', '--format=zip', "--output=$archive", $entry.Value)
        Expand-Archive -LiteralPath $archive -DestinationPath $directory
        Remove-Item -LiteralPath $archive
        [ordered]@{ Name = $name; Commit = $entry.Value; Relative = $relative }
    }
    $versions | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $sourceRoot 'source-versions.json') -Encoding utf8

    if ($stageNodus) {
        & (Join-Path $PSScriptRoot 'Stage-NodusBuild.ps1') -Workspace $policy.repositories.workspace.path -StateDir $StateDir `
            -CleanSource (Join-Path $sourceRoot 'nodus') -SourceCommit $pins.nodus -BuildRoot (Join-Path $release 'nodus-build')
    }

    $newSpectral = Join-Path $sourceRoot 'spectral-analyzer'
    Copy-Item -LiteralPath $extension[0].FullName -Destination $newSpectral
    $newTuring = Join-Path $sourceRoot 'turing'
    $newSpeakToMe = Join-Path $sourceRoot 'speaktome'
    $exporter = Join-Path $newTuring 'examples/meowdoku/web_export.py'
    $envPublish = @{
        PYTHONUTF8 = '1'
        SPEAKTOME_REPO = $newSpeakToMe
        SPECTRAL_ANALYZER_ROOT = $newSpectral
        NODUS_TENSOR_CORE = $targets[0].env.NODUS_TENSOR_CORE
    }
    foreach ($name in $envPublish.Keys) {
        $envBefore[$name] = [Environment]::GetEnvironmentVariable($name)
        [Environment]::SetEnvironmentVariable($name, $envPublish[$name])
    }
    $replacements = @{}
    $webReceipts = [ordered]@{}
    foreach ($target in $targets) {
        $channel = $channels[$target.name]
        $oldWeb = Get-LaunchSetting $target '--web-dir'
        $newWeb = Join-Path $webRoot $channel
        New-Item -ItemType Directory -Path $newWeb -Force | Out-Null
        Get-ChildItem -LiteralPath $oldWeb -Force | Copy-Item -Destination $newWeb -Recurse -Force
        $board = Join-Path $oldWeb 'boards.json'
        $boardsDigest = Get-Digest $board
        $log = Join-Path $release "$channel-export.log"
        Push-Location -LiteralPath $newTuring
        try {
            & $python $exporter --skip-boards --out $newWeb *> $log
            if ($LASTEXITCODE -ne 0) { throw "Web export failed for $channel. See $log" }
        } finally { Pop-Location }
        if ((Get-Digest (Join-Path $newWeb 'boards.json')) -ne $boardsDigest) {
            throw "$channel board catalogue changed during export."
        }
        $shaders = [ordered]@{}
        foreach ($name in 'base_material.webgl.vert.glsl','base_material.webgl.frag.glsl','base_material.webgl.studio.vert.glsl','base_material.webgl.shadow.frag.glsl') {
            $shaders[$name] = Get-Digest (Join-Path $newWeb "shaders/$name")
        }
        $webReceipts[$channel] = [ordered]@{ Path = Format-PublishPath $newWeb; BoardsSHA256 = $boardsDigest; Shaders = $shaders }
        Set-PathReplacement $target.code_root $newTuring
        Set-PathReplacement $target.speaktome_root $newSpeakToMe
        Set-PathReplacement $target.env.SPECTRAL_ANALYZER_ROOT $newSpectral
        Set-PathReplacement $oldWeb $newWeb
        if ('--studio-assets' -in $target.args) {
            $assets = Join-Path $newWeb 'assets.json'
            if (-not (Test-Path -LiteralPath $assets -PathType Leaf)) { throw "Missing $channel Studio assets." }
            Set-PathReplacement (Get-LaunchSetting $target '--studio-assets') $assets
        }
    }
    Push-Location -LiteralPath $newTuring
    try {
        Invoke-Checked $python @((Join-Path $newTuring 'examples/meowdoku/server.py'), '--help') |
            Set-Content -LiteralPath (Join-Path $release 'server-smoke.log')
    } finally { Pop-Location }

    # Change only the exact JSON path values in the live registry. Preserve unrelated edits and formatting.
    $matchesChanged = @{}
    $candidate = [regex]::Replace($original, '"(?:\\.|[^"\\])*"', {
        param($match)
        $quoted = $match.Value
        if (-not $quoted.Contains('/') -and -not $quoted.Contains('\')) { return $quoted }
        $value = Format-PublishPath ($quoted | ConvertFrom-Json)
        if (-not $replacements.ContainsKey($value)) { return $quoted }
        $matchesChanged[$value] = $true
        return ConvertTo-Json $replacements[$value] -Compress
    })
    if ($matchesChanged.Count -ne $replacements.Count) { throw 'The launch registry paths changed while planning the release.' }
    $next = $candidate | ConvertFrom-Json -AsHashtable
    for ($i = 0; $i -lt $manifest.instances.Count; $i++) {
        $before = $manifest.instances[$i]
        if ($before.name -notin $channels.Keys -and
            (ConvertTo-Json $before -Depth 40 -Compress) -cne (ConvertTo-Json $next.instances[$i] -Depth 40 -Compress)) {
            throw "Unexpected launch change for $($before.name)"
        }
    }

    $receipt = [ordered]@{ Source = $pins; Web = $webReceipts; SpectralKernelSHA256 = Get-Digest $extension[0].FullName }
    $receipt | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $release 'publish.json') -Encoding utf8
    if ((Get-Digest $instancePath) -ne $manifestBefore) { throw 'The launch registry changed during export. Publish again.' }
    $temp = Join-Path (Split-Path -Parent $instancePath) "instances.$label.tmp"
    $bom = [IO.File]::ReadAllBytes($instancePath) | Select-Object -First 3
    [IO.File]::WriteAllText($temp, $candidate, [Text.UTF8Encoding]::new(($bom -join ',') -eq '239,187,191'))
    $rollback = Join-Path $StateDir "backups/instances.before-$label.json"
    [IO.File]::Replace($temp, $instancePath, $rollback)
    Write-Host "Published clean defaults for the next Windows restart: $release"
    $pins.GetEnumerator() | Format-Table Name, Value -AutoSize | Out-Host
    Write-Host "Receipt: $release/publish.json"
} finally {
    foreach ($name in $envBefore.Keys) { [Environment]::SetEnvironmentVariable($name, $envBefore[$name]) }
    $lock.Dispose()
}
