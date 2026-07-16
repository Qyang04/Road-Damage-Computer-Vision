pip install -r requirements-dev.txt 
cp .env.example .env
bash scripts/download_datasets.sh --full 4
bash scripts/check_code.sh       
bash scripts/run_baseline_eval.sh