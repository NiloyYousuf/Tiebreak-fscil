# TieBreak: training-free pairwise tie-breaking for few-shot class-incremental learning

Code accompanying the article

> Md. Tanvir Hossain Saikat, Yousuf Ibne Kamal Niloy and Md. Hasanul Kabir. *TieBreak: training-free pairwise tie-breaking for few-shot class-incremental learning.* PLOS ONE.
>
> Department of Computer Science and Engineering, Islamic University of Technology, Gazipur, Bangladesh.

TieBreak is a training-free module that settles close calls between the true class and a similar rival class. It compares the two classes directly along text-derived directions (comparative and class-name descriptions) with Student-t predictive votes, and applies a bounded correction to the top-K shortlist of an existing classifier. K and the correction strength η are chosen on the base classes only. It is added to eight published classifiers on CIFAR-100, CUB-200 and miniImageNet, and also to one classifier with a trained backbone.

## Data and prompt banks

- Comparative-description banks (prompt banks) and compact result summaries: Zenodo, DOI `[https://doi.org/10.5281/zenodo.XXXXXXX]`.
- Benchmark images (CIFAR-100, CUB-200-2011, miniImageNet) are third-party datasets; obtain them from their original providers.

## Repository layout

| Path | Contents |
|---|---|
| `tiebreak/` | The final TieBreak method and the main experiment code. `core.py`, `final_tiebreak.py` (the final rule), `submitted_tiebreak.py` (public reference wrapper exposing only K and η), `compact_tiebreak.py`, `design_tiebreak.py` (component variants used in ablations), `multiscore_anchors.py` (the classifiers TieBreak is added to), `run_exact_*.py` (evaluation runs), `analyze_*.py` (analyses behind the tables), `test_*.py` (unit tests). See `tiebreak/NOTES.md`. |
| `earlier_primary_run/` | Code snapshot of the first five-shot campaign, kept for the record. It differs from `tiebreak/` in one respect: it weights each axis by a support-reliability factor, which the final method does not use. |
| `experiments/provider_transfer/` | Prompt-bank generation with the open-weight language models (`generate_bank.py`), encoding and audits of the banks, scorer runs, geometry probes, and the final-method refresh (`v6/`). |
| `experiments/shots_tipcache/` | Support-budget study (1, 3, 10, 15, 20 images per class). |
| `experiments/pair_usage/`, `experiments/pair_bank_forecast/` | Pair-usage measurement, sparse pair-correction prototype and the pair-bank forecasting study. |
| `experiments/calib_scorer/` | Training and feature export for the trained scorer (the Goswami et al. adapter) and its comparisons. |
| `paper_tools/` | Scripts that turn recorded result files into the manuscript's tables and figures (`derive_*.py`, `make_*.py`, `build_tables.py`). |

## Requirements

- Python 3.10 or newer, PyTorch (a CUDA GPU is recommended), NumPy.
- The BiMC code base and its cached CLIP ViT-B/16 features. Set `BIMC_ROOT` to its folder.
- For prompt-bank generation only: `vllm`/Hugging Face packages and the language-model weights listed in the article.

## Installation

```bash
git clone https://github.com/NiloyYousuf/Tiebreak-fscil.git
cd Tiebreak-fscil
pip install -r requirements.txt
```

The OpenAI CLIP package (`clip`) is also needed for the scripts that encode text or images.

## How to run

Run the commands below from the `tiebreak/` folder. Set the folder of the BiMC working tree once:

```bash
export BIMC_ROOT=/path/to/BiMC
cd Tiebreak-fscil/tiebreak
```

**1. Check the installation (unit tests).**

```bash
python -m unittest test_final_tiebreak.py test_derive_compact_exact.py test_variant_bridge.py test_multiscore_anchors.py -v
```

**2. Build the support sets.** This writes the 5-shot support maps (20 draws per dataset) that every method and every classifier shares.

```bash
python prepare_support_maps.py --shots 5 --seeds 1-20 --out-dir "$PWD/support_maps"
```

**3. Main experiment (Table 1 setting: 5 shots, 3 datasets, 6 classifiers, 20 draws).** One script does the whole pipeline: it chooses the shortlist size K and the strength η on the base classes only (`derive_multiscore_compact.py`), evaluates each classifier with and without TieBreak on the 20 draws (`run_exact_multiscore.py`), and summarises the results (`analyze_exact_multiscore.py`).

```bash
SUPPORT_DIR="$PWD/support_maps" bash run_primary.sh
```

Outputs go to `tiebreak_run/` (override with `TIEBREAK_RUN_ROOT`): `derived/` holds the chosen K and η, `results/` the per-draw accuracies, and `analysis/RESULTS.md` the summary tables.

**4. Run a single case by hand.** For one dataset and one classifier:

```bash
mkdir -p derived
python derive_multiscore_compact.py cifar100 bimc_ens --shots 5 --episodes 6 --variant repaired --out derived/cifar100_bimc_ens.json
python run_exact_multiscore.py cifar100 --anchors bimc_ens --seeds 1-20 --shots 5 --variant repaired \n    --operating-dir derived --support-map-dir support_maps --out result_cifar100.json
```

(`--operating-dir` is the folder holding the `<dataset>_<classifier>.json` files written by the derivation step.)

**5. Other studies.** Each study in the article has its own script or queue in `tiebreak/` and `experiments/`:

| Study | Where |
|---|---|
| Other classifiers and the trained scorer | `experiments/provider_transfer/`, `experiments/calib_scorer/` |
| Prompt banks from other language models | `experiments/provider_transfer/generate_bank.py`, then `encode_bank.py` and `audit_banks.py` |
| Support budgets (1, 3, 10, 15, 20 images per class) | `experiments/shots_tipcache/` |
| Pair usage, sparse correction, pair-bank forecast | `experiments/pair_usage/`, `experiments/pair_bank_forecast/` |
| Class orders, support corruption, operating sensitivity, runtime | `earlier_primary_run/run_*_queue.sh` (queues used for the campaigns; they call the analysis scripts in `tiebreak/`) |

Shell scripts read their folders from environment variables (`BIMC_ROOT`, `WORK_ROOT`, `TIEBREAK_PYTHON`, ...). Check the variables at the top of a script before running it. Entries written as `${...}` in the files are placeholders for your own paths.

**6. Tables and figures of the article.** `paper_tools/` turns recorded result files into the tables and figures. The compact summaries on Zenodo contain the numbers used in the article.

## License

MIT (see `LICENSE`). The prompt banks on Zenodo are released under CC BY 4.0.

## Citation

Please cite the article above. A `CITATION.cff` can be added after publication.
