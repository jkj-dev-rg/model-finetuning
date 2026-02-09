@echo off
REM Run SigLIP2 fine-tuning locally (Windows).
REM Default data: C:\Users\jyoth\Downloads\colpali python\finetune-data-gen\15k-image-description
REM   python run_local.py
REM Override: python run_local.py --data-dir path\to\data --output-dir path\to\output
REM Sample data: python run_local.py --create-sample-data --data-dir data

python run_local.py %*
