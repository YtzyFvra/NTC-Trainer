@echo off
setlocal
call "X:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
set ROOT=%~dp0
set SRC=%ROOT%src\main.cpp
set OUT=%ROOT%bin\ntc-trainer-preview-vk.exe
set INC=%ROOT%third_party\vulkan-headers\include
set LIBPATH=X:\Python\VKLab\third_party\vulkan
if not exist "%ROOT%bin" mkdir "%ROOT%bin"
if not exist "%ROOT%build" mkdir "%ROOT%build"
cl /nologo /EHsc /O2 /std:c++17 /I"%INC%" /I"%ROOT%src" "%SRC%" /Fe"%OUT%" /Fo"%ROOT%build\main.obj" /link /LIBPATH:"%LIBPATH%" vulkan-1.lib user32.lib gdi32.lib /SUBSYSTEM:CONSOLE
exit /b %ERRORLEVEL%
