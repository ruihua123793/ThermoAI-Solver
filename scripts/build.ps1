param(
    [string]$Python = '',
    [switch]$CppOnly,
    [switch]$NativeCUDA,
    [ValidateRange(1, 256)][int]$Jobs = 4
)
$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
$buildRoot = Join-Path $projectRoot 'build'
$callerRoot = (Get-Location).ProviderPath

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE" }
}

function Test-SamePath {
    param([string]$First, [string]$Second)
    if (-not $First -or -not $Second) { return $false }
    return [string]::Equals(
        [IO.Path]::GetFullPath($First).TrimEnd([char[]]'\/'),
        [IO.Path]::GetFullPath($Second).TrimEnd([char[]]'\/'),
        [StringComparison]::OrdinalIgnoreCase)
}

try {
    if (-not $CppOnly) {
        if (-not $Python) {
            $localPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
            $Python = if (Test-Path -LiteralPath $localPython) { $localPython } else { 'python' }
        } elseif (-not [IO.Path]::IsPathRooted($Python) -and ($Python.Contains('\') -or $Python.Contains('/'))) {
            $Python = Join-Path $callerRoot $Python
        }
        $Python = (Get-Command -Name $Python -CommandType Application -ErrorAction Stop).Source
    }
    if (Test-Path -LiteralPath $buildRoot) {
        $resolvedBuild = (Resolve-Path -LiteralPath $buildRoot).ProviderPath
        if (-not (Test-SamePath $resolvedBuild (Join-Path $projectRoot 'build')) -or
            -not $resolvedBuild.StartsWith($projectRoot + [IO.Path]::DirectorySeparatorChar,
                                           [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Build directory must be inside the project'
        }
        $buildItems = @(Get-Item -LiteralPath $resolvedBuild -Force) +
                      @(Get-ChildItem -LiteralPath $resolvedBuild -Recurse -Force)
        if (@($buildItems | Where-Object { ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0 }).Count) {
            throw 'Build directory must not contain a junction or symbolic link'
        }
        $cacheFile = Join-Path $buildRoot 'CMakeCache.txt'
        if (Test-Path -LiteralPath $cacheFile) {
            $cache = @{}
            foreach ($line in Get-Content -LiteralPath $cacheFile -Encoding UTF8) {
                if ($line -match '^(CMAKE_HOME_DIRECTORY|CMAKE_CACHEFILE_DIR|Python_EXECUTABLE):[^=]*=(.*)$') {
                    $cache[$matches[1]] = $matches[2]
                }
            }
            $resetBuild = -not (Test-SamePath $cache['CMAKE_HOME_DIRECTORY'] $projectRoot)
            $resetBuild = $resetBuild -or -not (Test-SamePath $cache['CMAKE_CACHEFILE_DIR'] $buildRoot)
            if (-not $CppOnly -and $cache.ContainsKey('Python_EXECUTABLE')) {
                $resetBuild = $resetBuild -or -not (Test-SamePath $cache['Python_EXECUTABLE'] $Python)
            }
            if ($resetBuild) { Remove-Item -LiteralPath $resolvedBuild -Recurse -Force }
        }
    }
    $pythonOption = if ($CppOnly) { 'OFF' } else { 'ON' }
    $cudaOption = if ($NativeCUDA) { 'ON' } else { 'OFF' }
    $configure = @('-S', $projectRoot, '-B', $buildRoot, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
                   '-DTHERMOAI_BUILD_CLI=ON', "-DTHERMOAI_BUILD_PYTHON=$pythonOption", "-DTHERMOAI_ENABLE_CUDA=$cudaOption")
    if (-not $CppOnly) { $configure += "-DPython_EXECUTABLE=$Python" }
    Invoke-Checked 'cmake' $configure
    Invoke-Checked 'cmake' @('--build', $buildRoot, '--parallel', "$Jobs")
} catch {
    Write-Error -ErrorRecord $_ -ErrorAction Continue
    exit 1
}
