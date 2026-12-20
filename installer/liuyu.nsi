; 流语 Windows 原生安装向导脚本（NSIS 3.x Unicode + MUI2 + LZMA 固态压缩）
; 仅使用当前用户权限安装至 %LOCALAPPDATA%\Programs\Liuyu，支持无缝覆盖升级与数据保护。

Unicode True
ManifestDPIAware true
ManifestDPIAwareness PerMonitorV2
SetCompressor /SOLID lzma

!include "MUI2.nsh"
!include "LogicLib.nsh"
!include "nsDialogs.nsh"

!ifndef APP_VERSION
  !define APP_VERSION "0.4.0"
!endif
!ifndef OUT_FILE
  !define OUT_FILE "..\dist\Liuyu-Setup-${APP_VERSION}-x64.exe"
!endif

!define APP_NAME "流语"
!define APP_EN_NAME "Liuyu"
!define APP_EXE "liuyu.exe"
!define APP_PUBLISHER "日常无语者 / SilentPerson"
!define APP_URL "https://github.com/Speechlessmanbilibili/liuyu"
!define UNINST_REG_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_EN_NAME}"
!define AUTOSTART_REG_KEY "Software\Microsoft\Windows\CurrentVersion\Run"
!define STARTUP_APPROVED_KEY "Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run"

Name "${APP_NAME} ${APP_VERSION}"
OutFile "${OUT_FILE}"
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\Programs\${APP_EN_NAME}"
InstallDirRegKey HKCU "${UNINST_REG_KEY}" "InstallLocation"
BrandingText "${APP_NAME} ${APP_VERSION}"

; Windows 可执行文件版本元数据
VIProductVersion "${APP_VERSION}.0"
VIAddVersionKey /LANG=2052 "ProductName" "${APP_NAME}"
VIAddVersionKey /LANG=2052 "FileDescription" "${APP_NAME}安装程序"
VIAddVersionKey /LANG=2052 "CompanyName" "${APP_PUBLISHER}"
VIAddVersionKey /LANG=2052 "LegalCopyright" "${APP_PUBLISHER}"
VIAddVersionKey /LANG=2052 "FileVersion" "${APP_VERSION}"
VIAddVersionKey /LANG=2052 "ProductVersion" "${APP_VERSION}"

; 现代安装界面外观
!define MUI_ABORTWARNING
!define MUI_ICON "..\assets\icon.ico"
!define MUI_UNICON "..\assets\icon.ico"
!define MUI_WELCOMEPAGE_TITLE "欢迎安装${APP_NAME} ${APP_VERSION}"
!define MUI_WELCOMEPAGE_TEXT "即将把${APP_NAME}安装到当前用户的系统应用目录，支持在开始菜单与系统应用列表中便捷管理。$\r$\n$\r$\n覆盖安装将自动保留已有的个人配置、API Key、常用词库与本地语音模型。"
!define MUI_FINISHPAGE_TITLE "${APP_NAME}安装完成"
!define MUI_FINISHPAGE_RUN "$INSTDIR\${APP_EXE}"
!define MUI_FINISHPAGE_RUN_TEXT "立即启动${APP_NAME}"
!define MUI_FINISHPAGE_LINK "访问项目主页"
!define MUI_FINISHPAGE_LINK_LOCATION "${APP_URL}"

; 安装页顺序（首次全新安装自动呈现默认听写引擎二选一页，覆盖升级自动跳过）
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_COMPONENTS
Page custom EngineChoicePageCreate EngineChoicePageLeave
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

; 卸载页顺序
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_UNPAGE_FINISH

!insertmacro MUI_LANGUAGE "SimpChinese"

Var EngineDialog
Var RadioGemini
Var RadioLocalQwen
Var SelectedSttEngine

Function EngineChoicePageCreate
  ; 覆盖升级（已存在用户配置）时自动跳过，避免干扰或改写现有设置
  IfFileExists "$LOCALAPPDATA\${APP_EN_NAME}\config.toml" 0 +2
    Abort

  !insertmacro MUI_HEADER_TEXT "选择默认语音听写引擎" "首次安装可直接选定默认听写方式，安装后随时可在流语“模型与词库”页切换"

  nsDialogs::Create 1018
  Pop $EngineDialog
  ${If} $EngineDialog == error
    Abort
  ${EndIf}

  ; 检测本机环境变量 GEMINI_API_KEY 与 GOOGLE_API_KEY（严格清理错误标志防污染后续 FileOpen，且绝不写入任何文件）
  ClearErrors
  ReadEnvStr $0 "GEMINI_API_KEY"
  ClearErrors
  ReadEnvStr $1 "GOOGLE_API_KEY"
  ClearErrors

  ${NSD_CreateLabel} 0 0 100% 16u "请选择首次启动时默认使用的语音听写引擎："
  Pop $2

  ${NSD_CreateFirstRadioButton} 8u 20u 94% 14u "Gemini 原生音频听写（推荐 · 支持情绪标签）"
  Pop $RadioGemini
  ${NSD_CreateLabel} 20u 35u 90% 22u "默认使用 gemini-3.5-flash-lite，约 1 秒一步出字，免下 838 MB 本地模型；留空自动读取 GEMINI_API_KEY 或 GOOGLE_API_KEY。"
  Pop $2

  ${NSD_CreateRadioButton} 8u 64u 94% 14u "本地离线千问模型（完全离线 · 不上传音频）"
  Pop $RadioLocalQwen
  ${NSD_CreateLabel} 20u 79u 90% 20u "采用本地千问 Qwen3-ASR 0.6B，断网可用，首次使用需下载约 838 MB 模型文件。"
  Pop $2

  ${If} $0 != ""
    ${NSD_CreateLabel} 8u 105u 94% 24u "环境检测：已检测到本机环境变量 GEMINI_API_KEY，选用 Gemini 后免填密钥即可直接使用（绝不保存明文）。"
    Pop $2
  ${ElseIf} $1 != ""
    ${NSD_CreateLabel} 8u 105u 94% 24u "环境检测：已检测到本机环境变量 GOOGLE_API_KEY，选用 Gemini 后免填密钥即可直接使用（绝不保存明文）。"
    Pop $2
  ${Else}
    ${NSD_CreateLabel} 8u 105u 94% 24u "环境检测：当前未检测到 GEMINI_API_KEY 或 GOOGLE_API_KEY；若选择 Gemini，启动后可在应用内填写密钥。"
    Pop $2
  ${EndIf}

  ; 保留返回上一步后的已选状态；首次进入时若已配置环境变量则默认勾选 Gemini，否则默认勾选本地千问
  ${If} $SelectedSttEngine == "gemini"
    ${NSD_Check} $RadioGemini
  ${ElseIf} $SelectedSttEngine == "local_qwen"
    ${NSD_Check} $RadioLocalQwen
  ${ElseIf} $0 != ""
  ${OrIf} $1 != ""
    ${NSD_Check} $RadioGemini
  ${Else}
    ${NSD_Check} $RadioLocalQwen
  ${EndIf}

  ; 立即清空临时寄存器，避免环境变量明文驻留全局状态
  StrCpy $0 ""
  StrCpy $1 ""

  nsDialogs::Show
FunctionEnd

Function EngineChoicePageLeave
  ${NSD_GetState} $RadioGemini $0
  ${If} $0 == ${BST_CHECKED}
    StrCpy $SelectedSttEngine "gemini"
  ${Else}
    StrCpy $SelectedSttEngine "local_qwen"
  ${EndIf}
FunctionEnd

; 静默结束正在运行的流语进程，避免覆盖升级或卸载时文件被占用
!macro StopRunningLiuyu
  nsExec::ExecToStack '"$SYSDIR\taskkill.exe" /F /IM "${APP_EXE}" /T'
  Pop $0
  Pop $1
  Sleep 400
!macroend

Section "${APP_NAME}主程序（必选）" SecCore
  SectionIn RO

  ; 覆盖安装前先平稳结束旧运行实例
  !insertmacro StopRunningLiuyu

  SetOutPath "$INSTDIR"
  File "..\target\release\${APP_EXE}"
  File "..\target\release\sherpa-onnx-c-api.dll"
  File "..\target\release\onnxruntime.dll"

  ; 写入标准卸载程序
  WriteUninstaller "$INSTDIR\uninstall.exe"

  ; 创建开始菜单快捷方式
  CreateDirectory "$SMPROGRAMS\${APP_NAME}"
  CreateShortCut "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk" "$INSTDIR\${APP_EXE}" "" "$INSTDIR\${APP_EXE}" 0
  CreateShortCut "$SMPROGRAMS\${APP_NAME}\卸载${APP_NAME}.lnk" "$INSTDIR\uninstall.exe" "" "$INSTDIR\uninstall.exe" 0

  ; 使用编译期 SectionGetSize 写入准确自有体积（单位 KB），避免递归扫描公共目录
  SectionGetSize ${SecCore} $0
  IntFmt $0 "0x%08X" $0
  WriteRegStr HKCU "${UNINST_REG_KEY}" "DisplayName" "${APP_NAME}"
  WriteRegStr HKCU "${UNINST_REG_KEY}" "DisplayVersion" "${APP_VERSION}"
  WriteRegStr HKCU "${UNINST_REG_KEY}" "Publisher" "${APP_PUBLISHER}"
  WriteRegStr HKCU "${UNINST_REG_KEY}" "URLInfoAbout" "${APP_URL}"
  WriteRegStr HKCU "${UNINST_REG_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST_REG_KEY}" "DisplayIcon" "$INSTDIR\${APP_EXE},0"
  WriteRegStr HKCU "${UNINST_REG_KEY}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr HKCU "${UNINST_REG_KEY}" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
  WriteRegDWORD HKCU "${UNINST_REG_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST_REG_KEY}" "NoRepair" 1
  WriteRegDWORD HKCU "${UNINST_REG_KEY}" "EstimatedSize" "$0"

  ; 若为全新首次安装且用户在向导中选定了默认听写引擎，写入一次性标记交由流语首次启动生成完整 config.toml
  ${IfNot} ${FileExists} "$LOCALAPPDATA\${APP_EN_NAME}\config.toml"
    ${If} $SelectedSttEngine != ""
      CreateDirectory "$LOCALAPPDATA\${APP_EN_NAME}"
      ClearErrors
      FileOpen $4 "$LOCALAPPDATA\${APP_EN_NAME}\install_engine.txt" w
      ${IfNot} ${Errors}
        FileWrite $4 "$SelectedSttEngine"
        FileClose $4
      ${EndIf}
    ${EndIf}
  ${EndIf}

  ; 若此前已开启开机自启，自动将自启路径无缝迁移至本次安装位置
  ClearErrors
  ReadRegStr $3 HKCU "${AUTOSTART_REG_KEY}" "${APP_EN_NAME}"
  ${IfNot} ${Errors}
    ${If} $3 != ""
      WriteRegStr HKCU "${AUTOSTART_REG_KEY}" "${APP_EN_NAME}" '"$INSTDIR\${APP_EXE}" --autostart'
    ${EndIf}
  ${EndIf}
SectionEnd

Section "创建桌面快捷方式" SecDesktop
  CreateShortCut "$DESKTOP\${APP_NAME}.lnk" "$INSTDIR\${APP_EXE}" "" "$INSTDIR\${APP_EXE}" 0
SectionEnd

Section /o "开机自动启动（静默驻留托盘）" SecAutostart
  WriteRegStr HKCU "${AUTOSTART_REG_KEY}" "${APP_EN_NAME}" '"$INSTDIR\${APP_EXE}" --autostart'
  DeleteRegValue HKCU "${STARTUP_APPROVED_KEY}" "${APP_EN_NAME}"
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${SecCore} "安装${APP_NAME}桌面程序、原生离线推理库、开始菜单入口与系统卸载支持。"
  !insertmacro MUI_DESCRIPTION_TEXT ${SecDesktop} "在当前用户桌面创建${APP_NAME}快捷方式。"
  !insertmacro MUI_DESCRIPTION_TEXT ${SecAutostart} "登录 Windows 后自动在系统托盘静默启动${APP_NAME}。"
!insertmacro MUI_FUNCTION_DESCRIPTION_END

Section "Uninstall"
  ; 卸载前先关闭运行中的流语实例，并切出安装目录以释放目录句柄，确保空目录能完整移除
  !insertmacro StopRunningLiuyu
  SetOutPath "$TEMP"

  ; 删除程序文件与卸载程序
  Delete "$INSTDIR\${APP_EXE}"
  Delete "$INSTDIR\sherpa-onnx-c-api.dll"
  Delete "$INSTDIR\onnxruntime.dll"
  Delete "$INSTDIR\uninstall.exe"
  RMDir "$INSTDIR"

  ; 删除开始菜单与桌面快捷方式（兼容旧版带空格名称与新版无空格名称）
  Delete "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk"
  Delete "$SMPROGRAMS\${APP_NAME}\卸载${APP_NAME}.lnk"
  Delete "$SMPROGRAMS\${APP_NAME}\卸载 ${APP_NAME}.lnk"
  RMDir "$SMPROGRAMS\${APP_NAME}"
  Delete "$DESKTOP\${APP_NAME}.lnk"

  ; 清理开机自启与已安装应用注册表项
  DeleteRegValue HKCU "${AUTOSTART_REG_KEY}" "${APP_EN_NAME}"
  DeleteRegValue HKCU "${STARTUP_APPROVED_KEY}" "${APP_EN_NAME}"
  DeleteRegKey HKCU "${UNINST_REG_KEY}"

  ; 仅在非静默卸载且数据目录存在时询问是否清理个人配置与本地语音模型（默认保留，显式跳转防穿透）
  IfSilent skip_data_prompt
  IfFileExists "$LOCALAPPDATA\${APP_EN_NAME}\*.*" 0 skip_data_prompt
    MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 "是否同时删除个人配置、常用词库与已下载的本地语音模型？$\r$\n$\r$\n目录位置：$LOCALAPPDATA\${APP_EN_NAME}$\r$\n（建议选择“否”保留模型与配置，便于日后重装免重复下载）" IDYES remove_user_data
    Goto skip_data_prompt
  remove_user_data:
    RMDir /r "$LOCALAPPDATA\${APP_EN_NAME}"
  skip_data_prompt:
SectionEnd
