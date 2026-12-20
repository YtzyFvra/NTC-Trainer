@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
set "SRC=%ROOT%src\main.cpp"
set "OUT=%ROOT%bin\ntc-trainer-preview-vk.exe"
set "INC=%ROOT%third_party\vulkan-headers\include"

rem Locate the MSVC x64 toolset without a machine-specific path.
rem Labels are used instead of parenthesized blocks because ProgramFiles(x86) contains parentheses.
if defined VCINSTALLDIR goto have_vc
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" goto have_vswhere
echo error: Visual Studio Installer vswhere.exe was not found. Open an x64 Native Tools prompt and rerun this script.
exit /b 1

:have_vswhere
set "VSROOT="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%i"
if defined VSROOT goto have_vsroot
echo error: a Visual Studio installation with the C++ toolset was not found.
exit /b 1

:have_vsroot
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1

:have_vc
if not exist "%ROOT%bin" mkdir "%ROOT%bin"
if not exist "%ROOT%build" mkdir "%ROOT%build"

rem Prefer an import library from the Vulkan SDK. Otherwise build one from the system vulkan-1.dll.
set "VKLIB="
if defined VULKAN_SDK if exist "%VULKAN_SDK%\Lib\vulkan-1.lib" set "VKLIB=%VULKAN_SDK%\Lib\vulkan-1.lib"
if defined VKLIB goto have_lib
if exist "%SystemRoot%\System32\vulkan-1.dll" goto make_lib
echo error: vulkan-1.dll was not found. Install a GPU driver that provides Vulkan, or set VULKAN_SDK.
exit /b 1

:make_lib
> "%ROOT%build\vulkan-1.def" echo LIBRARY vulkan-1.dll
>> "%ROOT%build\vulkan-1.def" echo EXPORTS
for /f "tokens=4" %%n in ('dumpbin /nologo /exports "%SystemRoot%\System32\vulkan-1.dll" ^| findstr /r /c:" vk[A-Za-z0-9]"') do >> "%ROOT%build\vulkan-1.def" echo %%n
lib /nologo /def:"%ROOT%build\vulkan-1.def" /machine:x64 /out:"%ROOT%build\vulkan-1.lib"
if errorlevel 1 exit /b 1
set "VKLIB=%ROOT%build\vulkan-1.lib"

:have_lib
cl /nologo /EHsc /O2 /std:c++17 /utf-8 /I"%INC%" /I"%ROOT%src" "%SRC%" /Fe"%OUT%" /Fo"%ROOT%build\main.obj" /link "%VKLIB%" user32.lib gdi32.lib /SUBSYSTEM:CONSOLE
exit /b %ERRORLEVEL%