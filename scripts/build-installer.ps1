<#
.SYNOPSIS
    流语 Windows 安装程序本地一键构建脚本（调用本机 Cargo 与 NSIS）。
.PARAMETER SkipBuild
    跳过 cargo build --release，直接复用现有 target\release 产物打包。
.PARAMETER OutDir
    安装包输出目录，默认项目根目录下的 dist。
#>
param(
    [switch]$SkipBuild,
    [string]$OutDir = "dist"
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($OutDir)) {
    throw "参数 OutDir 不能为空白"
}

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $ProjectRoot
try {
    # 从 Cargo.toml 读取唯一版本号并校验三位数字格式，避免 NSIS VIProductVersion 报错
    $CargoTomlPath = Join-Path $ProjectRoot "Cargo.toml"
    $CargoToml = Get-Content -LiteralPath $CargoTomlPath -Raw -Encoding UTF8
    if ($CargoToml -match '(?m)^version\s*=\s*"([^"]+)"') {
        $Version = $Matches[1].Trim()
    } else {
        throw "无法从 Cargo.toml 解析应用版本号"
    }
    if ($Version -notmatch '^\d+\.\d+\.\d+$') {
        throw "Cargo.toml 版本号 '$Version' 不符合三段数字格式（例如 0.3.0），无法写入 Windows 安装包版本资源"
    }

    if (-not $SkipBuild) {
        Write-Host "[1/3] 正在编译发行版可执行文件（v$Version）……" -ForegroundColor Cyan
        cargo build --release
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build --release 编译失败，退出码：$LASTEXITCODE"
        }
    } else {
        Write-Host "[1/3] 已指定 -SkipBuild，直接复用现有 target\release 产物（v$Version）" -ForegroundColor Cyan
    }

    # 校验必要发行文件与图标齐全
    $ReleaseDir = Join-Path $ProjectRoot "target\release"
    $RequiredFiles = @(
        (Join-Path $ReleaseDir "liuyu.exe"),
        (Join-Path $ReleaseDir "sherpa-onnx-c-api.dll"),
        (Join-Path $ReleaseDir "onnxruntime.dll"),
        (Join-Path $ProjectRoot "assets\icon.ico"),
        (Join-Path $ProjectRoot "installer\liuyu.nsi")
    )
    foreach ($f in $RequiredFiles) {
        if (-not (Test-Path -LiteralPath $f)) {
            throw "缺少打包所需文件：$f"
        }
    }

    # 自动定位本机 NSIS 编译器（仅匹配真实可执行程序，防止同名别名干扰）
    $PathMakensis = Get-Command makensis -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source
    $MakensisCandidates = @(
        $PathMakensis,
        "C:\Program Files (x86)\NSIS\makensis.exe",
        "C:\Program Files\NSIS\makensis.exe"
    ) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }

    $Makensis = $MakensisCandidates | Select-Object -First 1
    if (-not $Makensis) {
        throw "未找到本机 NSIS 编译器 makensis.exe，请先安装 NSIS 3.x"
    }

    $OutDirAbs = if ([System.IO.Path]::IsPathRooted($OutDir)) {
        $OutDir
    } else {
        Join-Path $ProjectRoot $OutDir
    }
    New-Item -ItemType Directory -Path $OutDirAbs -Force | Out-Null

    $OutFile = Join-Path $OutDirAbs "Liuyu-Setup-$Version-x64.exe"
    $NsiScript = Join-Path $ProjectRoot "installer\liuyu.nsi"

    # 若已有同名旧安装包先安全清理，防止失败时误将旧包当成新产出
    if (Test-Path -LiteralPath $OutFile) {
        Add-Type -AssemblyName Microsoft.VisualBasic
        [Microsoft.VisualBasic.FileIO.FileSystem]::DeleteFile($OutFile, 'OnlyErrorDialogs', 'SendToRecycleBin')
    }

    Write-Host "[2/3] 正在使用 NSIS 生成安装包：$OutFile" -ForegroundColor Cyan
    & $Makensis /INPUTCHARSET UTF8 "/DAPP_VERSION=$Version" "/DOUT_FILE=$OutFile" $NsiScript
    if ($LASTEXITCODE -ne 0) {
        throw "makensis 打包失败，退出码：$LASTEXITCODE"
    }

    if (-not (Test-Path -LiteralPath $OutFile)) {
        throw "未生成预期安装包：$OutFile"
    }

    $Item = Get-Item -LiteralPath $OutFile
    if ($Item.Length -le 0) {
        throw "生成的安装包体积异常（0 字节）：$OutFile"
    }
    $SizeMB = [math]::Round($Item.Length / 1MB, 2)
    $Hash = (Get-FileHash -LiteralPath $OutFile -Algorithm SHA256).Hash

    Write-Host "[3/3] 打包完成！" -ForegroundColor Green
    Write-Host "  文件：$($Item.FullName)"
    Write-Host "  体积：$SizeMB MB"
    Write-Host "  SHA-256：$Hash"
} finally {
    Pop-Location
}
