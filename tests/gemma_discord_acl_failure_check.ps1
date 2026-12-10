param([Parameter(Mandatory)][string]$Installer)
$ErrorActionPreference = 'Stop'
$tokens = $null; $errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($Installer, [ref]$tokens, [ref]$errors)
if ($errors) { throw "Start-Gemma.ps1 does not parse" }
$function = $ast.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
                              $node.Name -eq 'Install-DiscordTokenFile' }, $true)
if (-not $function) { throw 'Install-DiscordTokenFile missing' }
. ([scriptblock]::Create($function.Extent.Text))
$folder = Join-Path ([IO.Path]::GetTempPath()) ("gemma-acl-check-$([guid]::NewGuid().ToString('N'))")
New-Item -ItemType Directory -Path $folder | Out-Null
try {
    $source = Join-Path $folder 'source.txt'; $target = Join-Path $folder 'discord.token'
    Set-Content -LiteralPath $source -Value 'dummy-new-token' -NoNewline
    Set-Content -LiteralPath $target -Value 'dummy-old-token' -NoNewline
    function Set-Acl { throw 'forced ACL failure' }
    $failed = $false
    try { Install-DiscordTokenFile $source $target 'agents-gemma' } catch {
        if ($_.Exception.Message -ne 'forced ACL failure') { throw }
        $failed = $true
    }
    if (-not $failed) { throw 'ACL failure did not stop installation' }
    if ((Get-Content -Raw -LiteralPath $target) -ne 'dummy-old-token') { throw 'previous token was changed' }
    if (Get-ChildItem -LiteralPath $folder -Filter 'discord-token-*.tmp') { throw 'staged file was not removed' }
    'ACL failure preserved previous token'
} finally {
    Remove-Item -LiteralPath $folder -Recurse -Force
}
