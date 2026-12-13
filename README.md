# NetBERT-URL: phishing domain detection with DistilBERT and passive network metadata

Code and results for the paper *Automated Early-Stage Phishing Domain Detection via Fine-Tuned DistilBERT with Network Context Metadata* (Hasan Shukukani, Near East University).

NetBERT-URL fine-tunes DistilBERT on the domain string and fuses it with passive DNS/IP, RDAP/WHOIS and TLS features through an availability-aware gate with modality dropout, so it still produces a verdict when lookups fail.

## Repository layout
- `run_experiments.py`: full pipeline (download, feature extraction, time-ordered and registered-domain-disjoint split, all models, ablations, missing-signal test, live lookup timing, tables, figures).
- `scripts/analyze.py`, `scripts/tpr.py`: post-hoc analysis (ensembles, recall at 0.5 % FPR, McNemar tests). Run them inside the results directory that holds `features.pkl`, `runs/` and `preds/`.
- `results/`: the results reported in the paper (per-run metrics, saved test predictions, summary tables, figures, environment record).
- `experiment1b/`: recall-oriented training recipes on the same split (Experiment 1b): `run_improve.py`, the Colab notebook and `features.zip` (the `features.pkl` built by `run_experiments.py`).
- `experiment2_phiusil/`: URL-only benchmark on PhiUSIIL (Experiment 2): `run_phiusil.py`, its `requirements.txt` and the Colab notebook.
- `results/exp1b/`, `results/exp2_phiusil/`: results of Experiments 1b and 2.
- `requirements.txt`: Python dependencies.

## Data
Spotting the Hook corpus (Hranicky et al.), Zenodo record 10.5281/zenodo.12518090: 68,353 phishing domains (PhishTank, OpenPhish) and 432,572 benign domains (Cisco Umbrella), collected March to November 2023. The script downloads about 18 GB from Zenodo into `--data-dir` and samples benign domains to a 2:1 benign:phishing ratio (205,059 domains).

## Run
```bash
pip install -r requirements.txt
python run_experiments.py --out-dir netbert_results --data-dir data      # full run
python run_experiments.py --quick                                        # smoke test
```
Options: `--seeds`, `--abl-seeds`, `--epochs`, `--batch`, `--maxlen`, `--roberta`, `--no-live-io`, `--live-io-n`, `--keep-raw` (see `--help`). Finished runs are skipped when the script is started again, so an interrupted run can be resumed. A CUDA GPU is strongly recommended. The paper's run took about 4.5 h on a single Tesla T4 (5 seeds, 2 epochs, ablations on 3 seeds, no RoBERTa).

## Experiments 1b and 2
**Experiment 1b** keeps the data, split, architecture and seeds of Experiment 1 and changes only the training recipe (focal loss, mean pooling, cosine schedule) plus a validation-weighted logit blend with XGBoost. Thresholds are chosen on the validation set at four operating points (FPR <= 0.5 %, 1 %, 2 %, max F1) and applied once to the test set.
```bash
cd experiment1b && unzip features.zip
python run_improve.py --features features.pkl --out-dir improve_results     # about 1.5 h on a T4
```
**Experiment 2** trains the URL branch alone on PhiUSIIL (UCI 967, CC BY 4.0; downloaded automatically) with a registered-domain-disjoint 70/15/15 split and 5 seeds.
```bash
cd experiment2_phiusil && pip install -r requirements.txt
python run_phiusil.py --out-dir phiusil_results
```
Colab notebooks for both are in the same folders (T4 GPU runtime).

## Headline results (5 seeds, same 14,829-domain test split)
| Model | F1 (%) | FPR (%) |
|---|---|---|
| NetBERT-URL | 89.77 ± 1.08 | 0.42 ± 0.05 |
| DistilBERT, text only | 57.01 ± 0.59 | 0.45 ± 0.04 |
| Random Forest, lexical | 16.24 ± 0.37 | 0.60 ± 0.02 |
| XGBoost, network features only | 92.38 ± 0.11 | 0.76 ± 0.08 |

The network metadata accounts for the gain: XGBoost on the 43 network features alone matches NetBERT-URL at a fixed 0.5 % FPR (84.1 % vs 83.5 % recall). The 98.5 % F1 target of the project brief was not reached; see the paper for the full tables, ablations, latency breakdown and limitations. RoBERTa and the UNB ISCX dataset were not run.

## Experiments 1b and 2: headline results (5 seeds)
| Experiment | Model | F1 (%) | FPR (%) |
|---|---|---|---|
| 1b, FPR <= 1 % budget | NetBERT-tuned + XGBoost | 94.77 ± 0.12 | 1.35 |
| 1b, FPR <= 0.5 % budget | NetBERT-tuned + XGBoost | 93.74 ± 0.35 | 0.67 |
| 1b, 0.35 % validation budget | NetBERT-mean + XGBoost | 92.87 ± 0.43 | 0.47 ± 0.05 |
| 2, PhiUSIIL (URL only) | DistilBERT | 99.72 ± 0.01 | 0.024 ± 0.007 |
| 2, PhiUSIIL (URL only) | Random Forest, char TF-IDF | 99.59 ± 0.01 | 0.080 ± 0.009 |
| 2, PhiUSIIL (URL only) | Random Forest, lexical | 99.48 ± 0.01 | 0.077 ± 0.018 |
