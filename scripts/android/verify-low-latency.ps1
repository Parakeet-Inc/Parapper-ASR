param(
    [Parameter(Mandatory = $true)][string]$Serial,
    [ValidateSet("Input", "Output")][string]$Direction = "Input"
)
$ErrorActionPreference = "Stop"
# Start microphone recognition / local playback in the app before running.
# Check the actual granted AAudio mode, rather than the requested builder flag.
$AudioLog = & adb -s $Serial shell run-as com.parakeet_inc.parapper cat logs/Parapper.log
if ($LASTEXITCODE -ne 0) { throw "Cannot read Android application log." }
$ActualStream = $AudioLog | Select-String "AAudio ${Direction}:" | Select-Object -Last 1
if (-not $ActualStream) { throw "No AAudio $Direction diagnostic. Start the updated app's audio stream first." }
if ($ActualStream.Line -notmatch 'performance=LowLatency\b') {
    throw "Device did not grant low latency: $($ActualStream.Line)"
}
Write-Output $ActualStream.Line
