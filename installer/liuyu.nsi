; 流语 Windows 原生安装向导脚本（NSIS 3.x Unicode + MUI2 + LZMA 固态压缩）
; 仅使用当前用户权限安装至 %LOCALAPPDATA%\Programs\Liuyu，支持无缝覆盖升级与数据保护。

Unicode True
ManifestDPIAware true
ManifestDPIAwareness PerMonitorV2
SetCompressor /SOLID lzma

!include "MUI2.nsh"
!include "LogicLib.nsh"

!ifndef APP_VERSION
  !define APP_VERSION "0.6.1"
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

; 安装页顺序
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

; 卸载页顺序
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_UNPAGE_FINISH

!insertmacro MUI_LANGUAGE "SimpChinese"

; 静默结束正在运行的流语进程，避免覆盖升级或卸载时文件被占用
!macro StopRunningLiuyu
  nsExec::ExecToStack /TIMEOUT=5000 '"$SYSDIR\taskkill.exe" /F /IM "${APP_EXE}" /T'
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

  ; 若此前已开启开机自启（含旧版注册表 Run 或既有计划任务），自动无缝迁移为免管理员极速登录计划任务并指向本次安装位置
  nsExec::ExecToStack /TIMEOUT=8000 '"$INSTDIR\${APP_EXE}" --migrate-autostart'
  Pop $0
  Pop $1
SectionEnd

Section "创建桌面快捷方式" SecDesktop
  CreateShortCut "$DESKTOP\${APP_NAME}.lnk" "$INSTDIR\${APP_EXE}" "" "$INSTDIR\${APP_EXE}" 0
SectionEnd

Section /o "开机自动启动（零主窗口静默驻留托盘）" SecAutostart
  nsExec::ExecToStack /TIMEOUT=8000 '"$INSTDIR\${APP_EXE}" --enable-autostart'
  Pop $0
  Pop $1
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${SecCore} "安装${APP_NAME}桌面程序、原生离线推理库、开始菜单入口与系统卸载支持。"
  !insertmacro MUI_DESCRIPTION_TEXT ${SecDesktop} "在当前用户桌面创建${APP_NAME}快捷方式。"
  !insertmacro MUI_DESCRIPTION_TEXT ${SecAutostart} "通过登录计划任务在登录 Windows 后与桌面同秒静默驻留托盘启动${APP_NAME}（无主窗口）。"
!insertmacro MUI_FUNCTION_DESCRIPTION_END

Section "Uninstall"
  ; 卸载前先关闭运行中的流语实例，清理计划任务与旧版自启项，再切出安装目录释放句柄
  !insertmacro StopRunningLiuyu
  ${If} ${FileExists} "$INSTDIR\${APP_EXE}"
    nsExec::ExecToStack /TIMEOUT=5000 '"$INSTDIR\${APP_EXE}" --disable-autostart'
    Pop $0
    Pop $1
  ${EndIf}
  nsExec::ExecToStack /TIMEOUT=5000 '"$SYSDIR\schtasks.exe" /Delete /TN "LiuyuAutostart" /F'
  Pop $0
  Pop $1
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
