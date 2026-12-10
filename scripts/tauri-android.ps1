$ErrorActionPreference = "Stop"

if ($args.Count -lt 1 -or $args[0] -notin @("init", "prepare", "check", "dev", "build", "apk-release")) {
    throw "Usage: scripts/tauri-android.ps1 <init|prepare|check|dev|build> [tauri android args...] or apk-release [--ci]"
}
$AndroidCommand = $args[0]
$AndroidArgs = @($args | Select-Object -Skip 1 | Where-Object { $_ -ne "--" })
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$AndroidRoot = Join-Path $RepoRoot "src-tauri/gen/android"
$AndroidConfig = Get-Content -LiteralPath (Join-Path $RepoRoot "src-tauri/tauri.android.conf.json") -Raw | ConvertFrom-Json
$MinSdkVersion = $AndroidConfig.bundle.android.minSdkVersion

if ($AndroidCommand -eq "apk-release" -and ($AndroidArgs | Where-Object { $_ -ne "--ci" })) {
    throw "apk-release accepts --ci. Use build to pass other Tauri build options."
}

function Sign-LocalReleaseApk($ApkSigner, $DebugKeystore) {
    $ReleaseDir = Join-Path $AndroidRoot "app/build/outputs/apk/universal/release"
    $UnsignedApk = Join-Path $ReleaseDir "app-universal-release-unsigned.apk"
    $SignedApk = Join-Path $ReleaseDir "app-universal-release-local.apk"
    if (-not (Test-Path -LiteralPath $UnsignedApk -PathType Leaf)) {
        throw "Release build did not produce $UnsignedApk."
    }
    $TemporaryApk = Join-Path $ReleaseDir "release-$([guid]::NewGuid()).apk"
    try {
        # Use the standard Android debug key so developers can update their local APK.
        & $ApkSigner sign --ks $DebugKeystore --ks-key-alias androiddebugkey --ks-pass pass:android --key-pass pass:android --v4-signing-enabled false --out $TemporaryApk $UnsignedApk
        if ($LASTEXITCODE -ne 0) { throw "Could not sign the local release APK." }
        & $ApkSigner verify $TemporaryApk
        if ($LASTEXITCODE -ne 0) { throw "Local release APK signature verification failed." }
        Move-Item -LiteralPath $TemporaryApk -Destination $SignedApk -Force
    } finally {
        if (Test-Path -LiteralPath $TemporaryApk) { Remove-Item -LiteralPath $TemporaryApk }
    }
    Write-Output "Signed local release APK: $SignedApk"
}

function Update-AndroidProject {
    $AppRoot = Join-Path $AndroidRoot "app"
    $AppMain = Join-Path $AppRoot "src/main"
    if (-not (Test-Path -LiteralPath $AppMain -PathType Container)) {
        throw "Android project not found. Run pnpm android:init first."
    }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot "android/AndroidManifest.xml") -Destination $AppMain
    $KotlinDir = Join-Path $AppMain "java/com/parakeet_inc/parapper"
    foreach ($Source in @("MainActivity.kt", "MicrophonePermissionPlugin.kt", "RecognitionForegroundService.kt", "CaptionScannerPlugin.kt")) {
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot "android/$Source") -Destination $KotlinDir
    }
    $ResDir = Join-Path $AppMain "res"
    $IconDir = Join-Path $AndroidRoot "parapper-app-icons"
    New-Item -ItemType Directory -Path $IconDir -Force | Out-Null
    & pnpm --dir $RepoRoot tauri icon (Join-Path $PSScriptRoot "android/launcher-icon.json") --output $IconDir
    if ($LASTEXITCODE -ne 0) { throw "Could not generate the Android launcher icon." }
    Copy-Item -Path (Join-Path $IconDir "android/*") -Destination $ResDir -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot "android/res") -Destination $AppMain -Recurse -Force
    $UnusedFileProviderPaths = Join-Path $ResDir "xml/file_paths.xml"
    if (Test-Path -LiteralPath $UnusedFileProviderPaths -PathType Leaf) {
        Remove-Item -LiteralPath $UnusedFileProviderPaths
    }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot "android/proguard-rules.pro") -Destination $AppRoot

    $GradlePath = Join-Path $AndroidRoot "app/build.gradle.kts"
    $Gradle = Get-Content -LiteralPath $GradlePath -Raw
    $MinSdkAssignment = '(?m)^[ \t]*minSdk[ \t]*=[ \t]*\d+[ \t]*\r?$'
    if ($Gradle -notmatch $MinSdkAssignment) { throw "Could not find minSdk in $GradlePath." }
    $Gradle = $Gradle -replace $MinSdkAssignment, "        minSdk = $MinSdkVersion"
    # Remove the old trial's sherpa libraries, which contain an incompatible ORT.
    $Gradle = $Gradle -replace '(?s)\s*sourceSets\s*\{\s*getByName\("main"\)\s*\{\s*jniLibs.srcDir\(rootProject.file\("[^"\r\n]*sherpa-onnx-android[^"\r\n]*"\)\)\s*\}\s*\}', ''
    if ($Gradle -match 'sherpa-onnx-android') { throw "Remove the legacy sherpa jniLibs configuration from $GradlePath." }
    if ($Gradle -notmatch 'com.journeyapps:zxing-android-embedded:') {
        $Gradle = $Gradle.Replace('dependencies {', 'dependencies {' + "`n" + '    implementation("com.journeyapps:zxing-android-embedded:4.3.0")')
    }
    if ($Gradle -notmatch 'com.microsoft.onnxruntime:onnxruntime-android:') {
        $Gradle = $Gradle.Replace('dependencies {', 'dependencies {' + "`n" + '    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.24.3")')
    } elseif ($Gradle -notmatch 'com.microsoft.onnxruntime:onnxruntime-android:1.24.3"') {
        throw "Unexpected ONNX Runtime version in $GradlePath; this branch requires 1.24.3."
    }
    [IO.File]::WriteAllText($GradlePath, $Gradle, [Text.UTF8Encoding]::new($false))
}

if ($AndroidCommand -eq "prepare") {
    Update-AndroidProject
    exit 0
}

if (-not $env:ANDROID_HOME) { $env:ANDROID_HOME = Join-Path $env:USERPROFILE "AppData/Local/Android/Sdk" }
if (-not $env:ANDROID_SDK_ROOT) { $env:ANDROID_SDK_ROOT = $env:ANDROID_HOME }
if ($AndroidCommand -eq "apk-release") {
    $AndroidUserDir = $env:ANDROID_USER_HOME
    if (-not $AndroidUserDir) { $AndroidUserDir = Join-Path $env:USERPROFILE ".android" }
    $DebugKeystore = Join-Path $AndroidUserDir "debug.keystore"
    if (-not (Test-Path -LiteralPath $DebugKeystore -PathType Leaf)) {
        throw "No debug keystore at $DebugKeystore. Run pnpm android:apk once to create it."
    }
    $BuildToolsDir = Join-Path $env:ANDROID_HOME "build-tools"
    $ApkSigner = Get-ChildItem -LiteralPath $BuildToolsDir -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^\d+\.\d+\.\d+$' -and (Test-Path -LiteralPath (Join-Path $_.FullName "apksigner.bat") -PathType Leaf) } |
        Sort-Object { [version]$_.Name } -Descending |
        Select-Object -First 1 |
        ForEach-Object { Join-Path $_.FullName "apksigner.bat" }
    if (-not $ApkSigner) { throw "Install Android SDK Build Tools with apksigner under $BuildToolsDir." }
}
if (-not $env:NDK_HOME) {
    if ($env:ANDROID_NDK_HOME) { $env:NDK_HOME = $env:ANDROID_NDK_HOME }
    else {
        $Ndk = Get-ChildItem -LiteralPath (Join-Path $env:ANDROID_HOME "ndk") -Directory |
            Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
        if ($null -eq $Ndk) { throw "Install the Android NDK in Android Studio or set NDK_HOME." }
        $env:NDK_HOME = $Ndk.FullName
    }
}
$env:ANDROID_NDK_HOME = $env:NDK_HOME
$env:ANDROID_NDK_ROOT = $env:NDK_HOME
$Toolchain = Join-Path $env:NDK_HOME "toolchains/llvm/prebuilt/windows-x86_64/bin"
$Clang = Join-Path $Toolchain "aarch64-linux-android${MinSdkVersion}-clang.cmd"
if (-not (Test-Path -LiteralPath $Clang)) { throw "Android arm64 compiler not found: $Clang" }
$env:PATH = "$Toolchain;$env:PATH"
$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = $Clang
$env:CC_aarch64_linux_android = $Clang
$env:AR_aarch64_linux_android = Join-Path $Toolchain "llvm-ar.exe"

Push-Location $RepoRoot
try {
    if ($AndroidCommand -eq "check") {
        & cargo check -p parapper --lib --target aarch64-linux-android @AndroidArgs
    } elseif ($AndroidCommand -eq "init") {
        & pnpm tauri android init @AndroidArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        Update-AndroidProject
    } else {
        Update-AndroidProject
        if ($AndroidCommand -in @("build", "apk-release")) {
            & pnpm tauri android build --target aarch64 --apk true --aab false @AndroidArgs
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            if ($AndroidCommand -eq "apk-release") { Sign-LocalReleaseApk $ApkSigner $DebugKeystore }
        } else {
            & pnpm tauri android dev @AndroidArgs
        }
    }
    $AndroidExitCode = $LASTEXITCODE
} finally { Pop-Location }
exit $AndroidExitCode
