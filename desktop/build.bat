@echo off
REM One-click build for the Handheld Super-Resolution desktop app (Windows).
REM Requires: Visual Studio (C++), CMake, Git, and internet (for LibRaw).
REM Optional: LunarG Vulkan SDK for the --gpu / "Use GPU" option.
REM
REM Usage:  build.bat                 (CPU + Vulkan if SDK present)
REM         build.bat -DUSE_VULKAN=OFF (CPU only)
cd /d "%~dp0"
cmake -B build -DCMAKE_BUILD_TYPE=Release %*
if errorlevel 1 goto :err
cmake --build build --config Release
if errorlevel 1 goto :err
echo.
echo ============================================================
echo  Build OK.
echo    GUI : build\Release\handheld_sr_gui.exe   (double-click)
echo    CLI : build\Release\handheld_sr.exe
echo ============================================================
goto :eof
:err
echo.
echo Build failed. See messages above.
exit /b 1
