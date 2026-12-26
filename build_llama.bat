@echo off
rem Downloads and builds the llama.cpp version this project was tested with, plus the evaluator.
rem Needs: git, CMake, Visual Studio 2022 with C++ and the NVIDIA CUDA Toolkit.
cd /d "%~dp0"
if not exist llama.cpp git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout b3c478156041f545dc4f36a036e1a283ccac62b2 || exit /b 1
cmake -B build -DGGML_CUDA=ON -DLLAMA_CURL=OFF || exit /b 1
cmake --build build --config Release --target llama-quantize llama-imatrix llama || exit /b 1
cd ..
set VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -property installationPath`) do set VS=%%i
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
set L=llama.cpp
cl /nologo /O2 /openmp /std:c++17 /EHsc /utf-8 eval.cpp /I %L%\include /I %L%\ggml\include %L%\build\src\Release\llama.lib %L%\build\ggml\src\Release\ggml.lib %L%\build\ggml\src\Release\ggml-base.lib /Fe:%L%\build\bin\Release\eval.exe || exit /b 1
del eval.obj
