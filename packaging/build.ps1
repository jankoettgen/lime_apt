<#
.SYNOPSIS
Builds the Windows program dist\LIME\LIME.exe with PyInstaller (packaging\lime.spec), issue #60.

.PARAMETER SelfTest
Afterwards run "LIME.exe --self-test" and fail if it does not exit with 0.

.PARAMETER AllowNoGl
With -SelfTest: skip the 3D views when there is no usable OpenGL (LIME.exe --allow-no-gl) instead
of failing. Only for the GitHub workflow, whose runner has no graphics card; a local build keeps
the 3D views mandatory.

.PARAMETER Setup
Afterwards build the installer dist\LIME-<version>-setup.exe with Inno Setup (packaging\lime.iss).
ISCC.exe is looked up in $env:ISCC, the usual Inno Setup 6 folders and PATH.

.PARAMETER KeepUnused
Leave the unused Qt modules and packages in (only to compare sizes).

.EXAMPLE
powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -SelfTest -Setup
#>
param(
    [switch]$SelfTest,
    [switch]$AllowNoGl,
    [switch]$Setup,
    [switch]$KeepUnused
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    if ($KeepUnused) { $env:LIME_EXCLUDE_UNUSED = '0' } else { $env:LIME_EXCLUDE_UNUSED = '1' }

    uv sync --extra gui --group freeze
    if ($LASTEXITCODE -ne 0) { throw "uv sync failed ($LASTEXITCODE)" }

    # The user guide goes into the program as it is in docs\user_guide (issue #118): it must be
    # what docs\user_guide.md gives.
    uv run --group docs python packaging\build_user_guide.py --check
    if ($LASTEXITCODE -ne 0) { throw "docs\user_guide\index.html is not current: run packaging\build_user_guide.py" }

    $started = Get-Date
    uv run --extra gui --group freeze python -m PyInstaller --noconfirm --clean packaging\lime.spec
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed ($LASTEXITCODE)" }
    $seconds = [int]((Get-Date) - $started).TotalSeconds

    $dist = Join-Path $root 'dist\LIME'
    $files = Get-ChildItem $dist -Recurse -File
    $mb = [math]::Round(($files | Measure-Object Length -Sum).Sum / 1MB, 1)
    Write-Host "Built $dist in $seconds s: $($files.Count) files, $mb MB"

    # Before the self-test and the installer: the notices are there, the libraries that must not be
    # shipped are not (packaging\check_dist.py; the same check runs locally and in the workflow).
    uv run python (Join-Path $root 'packaging\check_dist.py') $dist
    if ($LASTEXITCODE -ne 0) { throw "check_dist.py found deviations in $dist ($LASTEXITCODE)" }

    if ($SelfTest) {
        # LIME.exe is a windowed program: Start-Process -Wait is what waits for it and yields its
        # exit code. The self-test writes its progress into the log (Help -> Open log folder).
        $arguments = @('--self-test')
        if ($AllowNoGl) { $arguments += '--allow-no-gl' }
        $process = Start-Process -FilePath (Join-Path $dist 'LIME.exe') -ArgumentList $arguments -Wait -PassThru
        $log = Join-Path $env:LOCALAPPDATA 'lime-apt\lime-apt\logs\lime-apt.log'
        $lines = @()
        if (Test-Path $log) {
            # This run's part of the log: from its last "Self-test of LIME" line on.
            $lines = @(Get-Content $log -Encoding UTF8)
            $start = 0
            for ($i = $lines.Count - 1; $i -ge 0; $i--) { if ($lines[$i] -match 'Self-test of LIME') { $start = $i; break } }
            $lines = $lines[$start..($lines.Count - 1)]
            $lines | Select-Object -Last 40
        }
        if ($env:GITHUB_STEP_SUMMARY) {
            # The job summary on GitHub: result, OpenGL, and above all a skip of the 3D views.
            $summary = @('### Self-test of LIME.exe', '', "Exit code: $($process.ExitCode)", '')
            $summary += $lines | Where-Object { $_ -match '3D views skipped|OpenGL|Self-test (passed|FAILED)' } |
                ForEach-Object { '- ' + ($_ -replace '^\S+ \S+ ', '') }
            [IO.File]::AppendAllText($env:GITHUB_STEP_SUMMARY, ($summary -join "`n") + "`n", (New-Object Text.UTF8Encoding $false))
        }
        if ($process.ExitCode -ne 0) { throw "Self-test failed (exit code $($process.ExitCode))" }
        Write-Host 'Self-test passed'
    }

    if ($Setup) {
        $iscc = @(
            $env:ISCC,
            (Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 6\ISCC.exe'),
            (Join-Path ${env:ProgramFiles(x86)} 'Inno Setup 6\ISCC.exe'),
            (Join-Path $env:ProgramFiles 'Inno Setup 6\ISCC.exe'),
            (Get-Command ISCC.exe -ErrorAction SilentlyContinue).Source
        ) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
        if (-not $iscc) { throw 'ISCC.exe (Inno Setup 6) not found; install it or set $env:ISCC' }

        # The version of the package that was frozen; the file properties of the setup take only
        # digits (0.15.0.dev0 -> 0.15.0).
        $version = uv run --extra gui --group freeze python -c "import importlib.metadata as m; print(m.version('lime-apt'))"
        if ($LASTEXITCODE -ne 0 -or -not $version) { throw 'Could not read the version of lime-apt' }
        $version = "$version".Trim()
        $numeric = [regex]::Match($version, '^\d+(\.\d+){0,3}').Value

        & $iscc /Q "/DAppVersion=$version" "/DAppVersionNumeric=$numeric" (Join-Path $root 'packaging\lime.iss')
        if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed ($LASTEXITCODE)" }
        $installer = Get-Item (Join-Path $root "dist\LIME-$version-setup.exe")
        Write-Host "Built $($installer.FullName): $([math]::Round($installer.Length / 1MB, 1)) MB"
        if ($env:GITHUB_OUTPUT) {
            # For the workflow (.github/workflows/installer.yml); UTF-8 without BOM.
            $outputs = "version=$version`nsetup=$($installer.FullName)`n"
            [IO.File]::AppendAllText($env:GITHUB_OUTPUT, $outputs, (New-Object Text.UTF8Encoding $false))
        }
    }
}
finally {
    Remove-Item Env:LIME_EXCLUDE_UNUSED -ErrorAction SilentlyContinue
    Pop-Location
}
