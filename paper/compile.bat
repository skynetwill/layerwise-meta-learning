@echo off
REM Compile LaTeX paper with format improvements
REM Please close any PDF viewers before running this script

echo Cleaning old files...
del /F main.aux main.out main.log 2>nul

echo Compiling LaTeX (first pass)...
pdflatex -interaction=nonstopmode main.tex

echo Running bibtex...
bibtex main

echo Compiling LaTeX (second pass)...
pdflatex -interaction=nonstopmode main.tex

echo Compiling LaTeX (third pass for references)...
pdflatex -interaction=nonstopmode main.tex

echo.
echo Compilation complete!
echo Output: main.pdf
echo.

pause
