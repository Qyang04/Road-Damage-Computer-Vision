# Dataset preparation — HPC or local

One-time environment setup:

```bash
pip install -r requirements-dev.txt
cp .env.example .env
# Now EDIT .env and paste your own Roboflow private API key:
#   https://app.roboflow.com -> Settings -> API Keys
# .env is gitignored — never commit or push your key.
```

Build the dataset (download -> merge/dedup -> 70/15/15 split -> status report):

```bash
bash scripts/download_datasets.sh --full
```

Do NOT pass a threshold number after `--full` — the default dedup threshold (5)
was validated by visually reviewing removed duplicate pairs; changing it produces
a different dataset than the canonical one used for training and reported results.

Verify and (optionally) record the traditional-CV baseline:

```bash
bash scripts/check_code.sh               # 68-test suite, needs no data/API key
python scripts/check_dataset_status.py   # re-run anytime, incl. mid-download
bash scripts/run_baseline_eval.sh        # baseline mAP -> outputs/reports/
```

Note: the canonical dataset for training and reported results is the copy on the
HPC (`data/splits/`). A rebuild elsewhere is equivalent in quality but not
byte-identical (dedup depends on file iteration order) — fine for development.
