param(
    [Parameter(Mandatory)][string]$Sdk,
    [Parameter(Mandatory)][string]$Jdk,
    [string]$Output = (Join-Path ([IO.Path]::GetTempPath()) 'Biped-R10-Android')
)
$ErrorActionPreference = 'Stop'

function Invoke-AndroidTool([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program (exit $LASTEXITCODE)" }
}

$android = Join-Path $Sdk 'platforms/android-35/android.jar'
$tools = Join-Path $Sdk 'build-tools/35.0.0'
$bin = Join-Path $Jdk 'bin'
$java = Join-Path $bin 'java.exe'
$source = Join-Path $PSScriptRoot 'src'
$work = Join-Path $Output ([guid]::NewGuid().ToString())
$classes = Join-Path $work 'classes'
$apk = Join-Path $Output 'Biped-R10.apk'
$key = Join-Path $Output 'r10-debug.jks'

New-Item -ItemType Directory -Path $classes -Force | Out-Null
try {
    $sources = @(Get-ChildItem -LiteralPath $source -Filter '*.java' -Recurse).FullName
    Invoke-AndroidTool (Join-Path $bin 'javac.exe') (@('-encoding','UTF-8','--release','8','-classpath',$android,'-d',$classes) + $sources)
    $code = Join-Path $work 'code.jar'
    Invoke-AndroidTool (Join-Path $bin 'jar.exe') @('cf',$code,'-C',$classes,'.')
    Invoke-AndroidTool $java @('-cp',(Join-Path $tools 'lib/d8.jar'),'com.android.tools.r8.D8','--min-api','31','--lib',$android,'--output',$work,$code)
    $base = Join-Path $work 'base.apk'
    Invoke-AndroidTool (Join-Path $tools 'aapt2.exe') @('link','-I',$android,'--manifest',(Join-Path $PSScriptRoot 'AndroidManifest.xml'),'-o',$base)
    Invoke-AndroidTool (Join-Path $bin 'jar.exe') @('uf',$base,'-C',$work,'classes.dex')
    $aligned = Join-Path $work 'aligned.apk'
    Invoke-AndroidTool (Join-Path $tools 'zipalign.exe') @('-f','4',$base,$aligned)
    if (!(Test-Path -LiteralPath $key)) {
        Invoke-AndroidTool (Join-Path $bin 'keytool.exe') @('-genkeypair','-keystore',$key,'-storepass','android','-keypass','android','-alias','r10debug','-keyalg','RSA','-keysize','2048','-validity','3650','-dname','CN=Biped R10 Local Debug')
    }
    $signer = Join-Path $tools 'lib/apksigner.jar'
    Invoke-AndroidTool $java @('-jar',$signer,'sign','--ks',$key,'--ks-pass','pass:android','--ks-key-alias','r10debug','--out',$apk,$aligned)
    Invoke-AndroidTool $java @('-jar',$signer,'verify','--print-certs',$apk)
    Get-Item -LiteralPath $apk
} finally {
    $resolved = (Resolve-Path -LiteralPath $work).Path
    $root = (Resolve-Path -LiteralPath $Output).Path.TrimEnd('\') + '\'
    if ($resolved.StartsWith($root, [StringComparison]::OrdinalIgnoreCase)) {
        Remove-Item -LiteralPath $resolved -Recurse -Force
    }
}
