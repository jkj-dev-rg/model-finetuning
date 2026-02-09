@echo off
REM Start SigLIP2 fine-tuning locally using:
REM   Data: C:\Users\jyoth\Downloads\colpali python\finetune-data-gen\15k-image-description
cd /d "%~dp0"
python run_local.py
pause
