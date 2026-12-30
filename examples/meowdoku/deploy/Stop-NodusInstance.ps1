<#
.SYNOPSIS  Every Nodus program on this PC, whoever started it and whether or not it is on the graph page; and stops them.

  Stop-NodusInstance.ps1                 what runs, numbered
  Stop-NodusInstance.ps1 -Stop 2         that one, with the window and the helpers that belong to it
  Stop-NodusInstance.ps1 -Stop blank     every one with that in its name
  Stop-NodusInstance.ps1 -Stop all       all of them, except Meowdoku's own Nodus: that is part of the site (stm stop)
  -WhatIf with any of them               says what it would stop, and stops nothing

A host is asked first, as Ctrl+C asks it, and saves; one that does not answer in 20 seconds, or belongs to another
session, is ended (it saves a change within two seconds of it, so nothing older is lost). One that the web service
supervises is stopped by the service, or it would only be started again; it stays off until it is started or the
service restarts (instances.json, "enabled": false, keeps it off then too).
#>
param([string]$Stop = '', [switch]$WhatIf, [string]$StateDir = $env:MEOWDOKU_STATE_DIR, [string]$User = $env:MEOWDOKU_OPERATOR)
$ErrorActionPreference = 'Stop'
if (-not $StateDir) { $StateDir = 'C:\dev\Powershell\srv\state' }
if (-not $User) { $User = 'admin' }
$OwnNodus = 'nodus-messenger'      # the one that serves the graph page
$Python = 'C:\dev\Powershell\srv\python\python.exe'
$Meowdoku = Split-Path $PSScriptRoot -Parent

function Get-Supervised {
    $code = @'
import json, sqlite3, sys
db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
print(json.dumps([dict(zip(("name", "pid"), r)) for r in db.execute("SELECT name, pid FROM service_instances WHERE state = 'running' AND pid IS NOT NULL")]))
'@
    try { $code | & $Python -B - (Join-Path $StateDir 'sql\accounts.db') | ConvertFrom-Json } catch { Write-Warning "the web service's instance list could not be read: $_" }
}

function Get-NodusProgram {
    $loaded = @{}      # everything that has the library in it, under whatever name
    tasklist /m 'nodus_headless*' /fo csv /nh 2>$null | ConvertFrom-Csv -Header Name, Id, Modules | Where-Object { $_.Id -match '^\d+$' } | ForEach-Object { $loaded[[int]$_.Id] = $true }
    $all = Get-CimInstance Win32_Process
    $service = @{}; Get-Supervised | ForEach-Object { $service[[int]$_.pid] = $_.name }
    $parent = @{}; $all | ForEach-Object { $parent[[int]$_.ProcessId] = [int]$_.ParentProcessId }
    $found = foreach ($p in $all) {
        $id = [int]$p.ProcessId; $line = "$($p.CommandLine)"
        $kind = if ($p.Name -eq 'studio_shell.exe') { 'window' }
                elseif ($p.Name -eq 'frontend_shell.exe' -or $loaded[$id]) { 'host' }
                elseif ($line -match 'own_nodus_publish\s+(\d+)|house_remote\.py') { 'helper' } else { continue }
        $canvas = if ($line -match '(?:--canvas|--game)[= ]+"?([^"]+?\.canvas)') { $Matches[1] } elseif ($line -match '"--game=([^"]+)"') { $Matches[1] } else { '' }
        $named = $service[$id]; if (-not $named) { $named = $service[$parent[$id]] }
        [pscustomobject]@{ No = 0; Name = if ($named) { $named } elseif ($canvas) { [IO.Path]::GetFileNameWithoutExtension($canvas) -replace '\.head$', '' } else { $p.Name }
            Kind = $kind; Started = $p.CreationDate; Pid = $id; Service = "$named"; Folder = if ($canvas) { Split-Path $canvas -Parent } else { '' }
            Serves = if ($line -match '--serve-graph\s+(\d+)') { $Matches[1] } else { '' }; For = if ($line -match 'own_nodus_publish\s+(\d+)') { $Matches[1] } else { '' } }
    }
    # A helper carries the name of the host it sends for.
    foreach ($h in $found | Where-Object For) { $o = $found | Where-Object { $_.Serves -eq $h.For } | Select-Object -First 1; if ($o) { $h.Name = $o.Name; $h.Folder = $o.Folder } }
    $n = 0; $found | Sort-Object Started | ForEach-Object { $_.No = ++$n; $_ }
}

function Stop-NodusHost([int]$Id) {
    # From a process of its own: it has to leave its console for the host's.
    $ask = @'
param([int]$Target)
Add-Type -Namespace N -Name C -MemberDefinition '[DllImport("kernel32.dll")] public static extern bool FreeConsole(); [DllImport("kernel32.dll")] public static extern bool AttachConsole(uint p); [DllImport("kernel32.dll")] public static extern uint GetConsoleProcessList(uint[] p, uint n); [DllImport("kernel32.dll")] public static extern bool SetConsoleCtrlHandler(System.IntPtr p, bool add); [DllImport("kernel32.dll")] public static extern bool GenerateConsoleCtrlEvent(uint c, uint g);'
[void][N.C]::FreeConsole(); if (-not [N.C]::AttachConsole($Target)) { exit 3 }
$ids = [uint32[]]::new(64); $count = [N.C]::GetConsoleProcessList($ids, 64)
$others = $ids[0..($count - 1)] | Where-Object { $_ -notin $PID, $Target } | Where-Object { (Get-Process -Id $_ -ErrorAction SilentlyContinue).ProcessName -in 'pwsh', 'powershell', 'cmd', 'python', 'studio_shell', 'bash' }
if ($others) { exit 4 }      # somebody's own console: the signal would reach them too
[void][N.C]::SetConsoleCtrlHandler([IntPtr]::Zero, $true); if (-not [N.C]::GenerateConsoleCtrlEvent(0, 0)) { exit 5 }
Start-Sleep -Milliseconds 300
'@
    $p = Get-Process -Id $Id -ErrorAction SilentlyContinue; if (-not $p) { return 'had ended already' }
    $file = Join-Path ([IO.Path]::GetTempPath()) "stop-nodus-$PID-$Id.ps1"
    try {
        [IO.File]::WriteAllText($file, $ask)
        $a = Start-Process pwsh -ArgumentList '-NoProfile', '-File', "`"$file`"", '-Target', $Id -WindowStyle Hidden -PassThru
        if ($a.WaitForExit(15000) -and $a.ExitCode -eq 0 -and $p.WaitForExit(20000)) { return 'stopped' }
    } finally { Remove-Item -LiteralPath $file -ErrorAction SilentlyContinue }
    if (-not $p.HasExited) { $p.Kill($true); if (-not $p.WaitForExit(10000)) { return 'DID NOT END' } }
    'ended'
}

function Stop-Supervised([string]$Name) {
    $code = @'
import sqlite3, sys
sys.path.insert(0, sys.argv[1])
from meowdoku import instance_control
db = sqlite3.connect(sys.argv[2], isolation_level=None, timeout=10); db.row_factory = sqlite3.Row
who = db.execute("SELECT id FROM users WHERE username = ? COLLATE NOCASE", (sys.argv[3],)).fetchone()
known = [r[0] for r in db.execute("SELECT name FROM service_instances")]
print(instance_control.request(db, instance=sys.argv[4], action="shutdown", user_id=who[0], username=sys.argv[3], reason="stopped with stm nodus", known=known, after_jobs=False)["id"])
'@
    $id = $code | & $Python -B - (Split-Path $Meowdoku -Parent) (Join-Path $StateDir 'sql\accounts.db') $User $Name
    if ($LASTEXITCODE) { return 'the web service was not asked (see above)' }
    "the web service is asked to stop it (request $id)"
}

$programs = @(Get-NodusProgram)
if (-not $Stop) {
    if (-not $programs) { 'No Nodus program is running on this PC.'; return }
    $programs | Format-Table No, Name, Kind, @{ n = 'Started'; e = { '{0:ddd HH:mm}' -f $_.Started } }, Pid, @{ n = 'Kept by'; e = { if ($_.Service) { 'web service' } else { '' } } } -AutoSize | Out-String | ForEach-Object Trim
    "`nstm nodus stop <number, name or all>"
    return
}
$chosen = @(if ($Stop -eq 'all') { $programs | Where-Object Service -ne $OwnNodus }
            elseif ($Stop -match '^\d+$') { $programs | Where-Object No -eq ([int]$Stop) }
            else { $programs | Where-Object { $_.Name -like "*$($Stop -replace '[\[\]*?]', '')*" } })
if (-not $chosen) { "Nothing to stop for '$Stop'."; return }
if ($chosen | Where-Object Service -eq $OwnNodus) { throw "$OwnNodus is Meowdoku's own Nodus, a part of the site: stm stop ends the whole site." }
# What belongs to a chosen one goes with it: its window, its host, its helpers. Another host out of the same folder does not.
$chosen = @($programs | Where-Object { $p = $_; $p.Service -ne $OwnNodus -and ($p -in $chosen -or
    ($p.Folder -and ($chosen | Where-Object { $_.Folder -eq $p.Folder -and $_.Kind -ne $p.Kind }))) })
if ($WhatIf) { $chosen | ForEach-Object { 'would stop {0} ({1}, {2}{3})' -f $_.Name, $_.Kind, $_.Pid, $(if ($_.Service) { ', by the web service' }) }; return }
foreach ($name in $chosen.Service | Where-Object { $_ } | Sort-Object -Unique) { '{0}: {1}' -f $name, (Stop-Supervised $name) }
$mine = @($chosen | Where-Object { -not $_.Service })
foreach ($one in @($mine | Where-Object Kind -eq 'window') + @($mine | Where-Object Kind -eq 'host') + @($mine | Where-Object Kind -eq 'helper')) {
    $how = try {
        if ($one.Kind -eq 'host') { Stop-NodusHost $one.Pid }
        else {
            $p = Get-Process -Id $one.Pid -ErrorAction SilentlyContinue
            if (-not $p) { 'had ended already' }
            elseif ($one.Kind -eq 'window' -and $p.CloseMainWindow() -and $p.WaitForExit(6000)) { 'closed' }
            else { $p.Kill(); if ($p.WaitForExit(8000)) { 'ended' } else { 'DID NOT END' } }
        }
    } catch { "NOT STOPPED: $($_.Exception.Message)" }
    '{0} ({1}, {2}): {3}' -f $one.Name, $one.Kind, $one.Pid, $how
}
