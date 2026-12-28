& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'
    $tag = '@TAG@'
    $base = "https://github.com/unfallenwill/jingwei/releases/download/$tag"
    $bin = Join-Path $env:LOCALAPPDATA 'Programs\jingwei'
    $exe = Join-Path $bin 'jingwei.exe'
    $config = Join-Path $env:USERPROFILE '.jingwei\settings.json'
    # The machine environment reports the native CPU even in an emulated shell.
    $cpu = [Environment]::GetEnvironmentVariable('PROCESSOR_ARCHITECTURE', 'Machine')
    if (!$cpu) { $cpu = $env:PROCESSOR_ARCHITEW6432 }
    if (!$cpu) { $cpu = $env:PROCESSOR_ARCHITECTURE }
    $arch = switch ($cpu) {
        AMD64 { 'x86_64' }
        ARM64 { 'aarch64' }
        default { throw "Unsupported CPU $cpu. See https://github.com/unfallenwill/jingwei/blob/main/docs/development.md" }
    }
    $asset = "jingwei-windows-$arch.exe"
    [void][IO.Directory]::CreateDirectory($bin)
    $tmp = Join-Path $bin ([IO.Path]::GetRandomFileName())
    [void][IO.Directory]::CreateDirectory($tmp)

    function Fetch($name) {
        $file = Join-Path $tmp $name
        Invoke-WebRequest -UseBasicParsing -Uri "$base/$name" -OutFile $file
        if ($name -eq 'SHA256SUMS') { return }
        $lines = @(Get-Content -LiteralPath (Join-Path $tmp 'SHA256SUMS') -Encoding UTF8 |
            Where-Object { $_ -cmatch ('^[0-9a-f]{64}  ' + [regex]::Escape($name) + '$') })
        $sha = [Security.Cryptography.SHA256]::Create()
        try {
            $hash = [BitConverter]::ToString($sha.ComputeHash([IO.File]::ReadAllBytes($file))).Replace('-', '')
        } finally { $sha.Dispose() }
        if ($lines.Count -ne 1 -or $hash -ne $lines[0].Substring(0,64)) {
            throw "SHA-256 mismatch: $name"
        }
    }

    function Add-Bin($paths) {
        foreach ($item in ($paths -split ';')) {
            if ([Environment]::ExpandEnvironmentVariables($item.Trim('"')).TrimEnd('\') -eq $bin) { return $paths }
        }
        if (!$paths) { return $bin }
        return $paths.TrimEnd(';') + ';' + $bin
    }

    function Update-Path {
        $user = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
        try {
            $old = $user.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
            $new = Add-Bin $old
            if ($new -ne $old) {
                $kind = if ($old) { $user.GetValueKind('Path') } else { 'ExpandString' }
                $user.SetValue('Path', $new, $kind)
            }
        } finally { $user.Dispose() }
        $env:Path = Add-Bin $env:Path
    }

    function Configure {
        $template = [IO.File]::ReadAllText((Join-Path $tmp 'settings.example.json'))
        if (![Environment]::UserInteractive -or [Console]::IsInputRedirected -or
            (Read-Host 'Configure your model? [Y/n]') -match '^(n|no)$') { return $template }
        $url = Read-Host 'Base URL [https://api.anthropic.com]'
        if (!$url) { $url = 'https://api.anthropic.com' }
        if ($url -notmatch '^https?://[^/@?#\s]+(/[^?#\s]*)?$' -or ![Uri]::IsWellFormedUriString($url, 'Absolute')) {
            throw 'Invalid base URL. Re-run the installer.'
        }
        $model = Read-Host 'Model ID'
        if (!$model -or $model -match '[\s\p{Cc}]') { throw 'Invalid model ID. Re-run the installer.' }
        $secret = Read-Host 'API key' -AsSecureString
        try {
            $key = [Net.NetworkCredential]::new('', $secret).Password
            if ([string]::IsNullOrWhiteSpace($key) -or $key -match '\p{Cc}') { throw 'Invalid API key.' }
            $settings = $template | ConvertFrom-Json
            $settings.default_model = "main/$model"
            $provider = $settings.providers.main
            $provider.base_url = $url
            $provider.api_key = $key
            $provider.models = @{ $model = $provider.models.YOUR_MODEL }
            return ($settings | ConvertTo-Json -Depth 10)
        } finally { $secret.Dispose() }
    }

    try {
        Fetch SHA256SUMS
        Fetch $asset
        $create = !(Test-Path -LiteralPath $config)
        if ($create) { Fetch settings.example.json }
        $newExe = Join-Path $tmp $asset
        if ((& $newExe --version) -ne "jingwei $($tag.Substring(1))" -or $LASTEXITCODE) {
            throw 'Invalid executable version.'
        }
        try {
            if ([IO.File]::Exists($exe)) { [IO.File]::Replace($newExe, $exe, (Join-Path $tmp 'previous.exe')) }
            else { [IO.File]::Move($newExe, $exe) }
        } catch { throw "Cannot install $exe. Close running jingwei processes and retry. $_" }
        Write-Host "Installed jingwei $tag at $exe"
        Update-Path
        if ($create) {
            $json = Configure
            [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($config))
            $file = [IO.File]::Open($config, 'CreateNew', 'Write', 'None')
            try {
                $bytes = [Text.Encoding]::UTF8.GetBytes($json)
                $file.Write($bytes, 0, $bytes.Length)
            } finally { $file.Dispose() }
            if ($json.Contains('YOUR_API_KEY')) { Write-Host "Edit $config before starting jingwei." }
            else { Write-Host "Saved $config" }
        } else { Write-Host "Kept existing $config" }
        Write-Host 'Run jingwei in your project.'
    } finally { Remove-Item -LiteralPath $tmp -Recurse -Force }
}
