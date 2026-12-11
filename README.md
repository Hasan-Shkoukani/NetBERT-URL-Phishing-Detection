# NetBERT-URL: phishing domain detection with DistilBERT and passive network metadata

Code and results for the paper *Automated Early-Stage Phishing Domain Detection via Fine-Tuned DistilBERT with Network Context Metadata* (Hasan Shukukani, Near East University).

NetBERT-URL fine-tunes DistilBERT on the domain string and fuses it with passive DNS/IP, RDAP/WHOIS and TLS features through an availability-aware gate with modality dropout, so it still produces a verdict when lookups fail.

## Repository layout
- `run_experiments.py`: full pipeline (download, feature extraction, time-ordered and registered-domain-disjoint split, all models, ablations, missing-signal test, live lookup timing, tables, figures).
- `scripts/analyze.py`, `scripts/tpr.py`: post-hoc analysis (ensembles, recall at 0.5 % FPR, McNemar tests). Run them inside the results directory that holds `features.pkl`, `runs/` and `preds/`.
- `results/`: the results reported in the paper (per-run metrics, saved test predictions, summary tables, figures, environment record).
- `requirements.txt`: Python dependencies.

## Data
Spotting the Hook corpus (Hranicky et al.), Zenodo record 10.5281/zenodo.12518089: 68,353 phishing domains (PhishTank, OpenPhish) and 432,572 benign domains (Cisco Umbrella), collected March to November 2023. The script downloads about 18 GB from Zenodo into `--data-dir` and samples benign domains to a 2:1 benign:phishing ratio (205,059 domains).

## Run
```bash
pip install -r requirements.txt
python run_experiments.py --out-dir netbert_results --data-dir data      # full run
python run_experiments.py --quick                                        # smoke test
```
Options: `--seeds`, `--abl-seeds`, `--epochs`, `--batch`, `--maxlen`, `--roberta`, `--no-live-io`, `--live-io-n`, `--keep-raw` (see `--help`). Finished runs are skipped when the script is started again, so an interrupted run can be resumed. A CUDA GPU is strongly recommended. The paper's run took about 4.5 h on a single Tesla T4 (5 seeds, 2 epochs, ablations on 3 seeds, no RoBERTa).

## Headline results (5 seeds, same 14,829-domain test split)
| Model | F1 (%) | FPR (%) |
|---|---|---|
| NetBERT-URL | 89.77 ± 1.08 | 0.42 ± 0.05 |
| DistilBERT, text only | 57.01 ± 0.59 | 0.45 ± 0.04 |
| Random Forest, lexical | 16.24 ± 0.37 | 0.60 ± 0.02 |
| XGBoost, network features only | 92.38 ± 0.11 | 0.76 ± 0.08 |

The network metadata accounts for the gain: XGBoost on the 43 network features alone matches NetBERT-URL at a fixed 0.5 % FPR (84.1 % vs 83.5 % recall). The 98.5 % F1 target of the project brief was not reached; see the paper for the full tables, ablations, latency breakdown and limitations. RoBERTa and the UNB ISCX dataset were not run.
