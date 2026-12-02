# TieBreak: training-free pairwise tie-breaking for few-shot class-incremental learning

Code accompanying the article

> Saikat MTH, Niloy YIK, Kabir MH. *TieBreak: training-free pairwise tie-breaking for few-shot class-incremental learning.* PLOS ONE (under review).

TieBreak is a training-free module that settles close calls between the true class and a similar rival class. It compares the two classes directly along text-derived directions (comparative and class-name descriptions) with Student-t predictive votes, and applies a bounded correction to the top-K shortlist of an existing classifier. K and the correction strength η are chosen on the base classes only. It is added to eight published classifiers on CIFAR-100, CUB-200 and miniImageNet, and also to one classifier with a trained backbone.

## Data and prompt banks

- Comparative-description banks (prompt banks) and compact result summaries: Zenodo, DOI `[https://doi.org/10.5281/zenodo.XXXXXXX]`.
- Benchmark images (CIFAR-100, CUB-200-2011, miniImageNet) are third-party datasets; obtain them from their original providers.

## Repository layout

| Path | Contents |
|---|---|
| `tiebreak/` | The method and the main experiment code. `core.py`, `final_tiebreak.py` (the final rule), `submitted_tiebreak.py` (public reference wrapper exposing only K and η), `compact_tiebreak.py`, `design_tiebreak.py` (component variants used in ablations), `multiscore_anchors.py` (the classifiers TieBreak is added to), `run_exact_*.py` (evaluation runs), `analyze_*.py` (analyses behind the tables), `test_*.py` (unit tests). See `tiebreak/NOTES.md`. |
| `experiments/provider_transfer/` | Prompt-bank generation with the open-weight language models (`generate_bank.py`), encoding and audits of the banks, scorer runs, geometry probes, and the final-method refresh (`v6/`). |
| `experiments/shots_tipcache/` | Support-budget study (1, 3, 10, 15, 20 images per class). |
| `experiments/pair_usage/`, `experiments/pair_bank_forecast/` | Pair-usage measurement, sparse pair-correction prototype and the pair-bank forecasting study. |
| `experiments/calib_scorer/` | Training and feature export for the trained scorer (the Goswami et al. adapter) and its comparisons. |
| `paper_tools/` | Scripts that turn recorded result files into the manuscript's tables and figures (`derive_*.py`, `make_*.py`, `build_tables.py`). |

## Requirements

Python 3.10 or newer with PyTorch, NumPy and the standard library. CLIP backbones are loaded through the BiMC code base, and the generation scripts need the corresponding language-model packages. Exact versions used are recorded in the run provenance files that accompany the Zenodo deposit.

## Notes on running

- The experiments ran on several GPU workstations. Machine-specific locations were replaced by placeholders such as `${WORK_ROOT}`, `${BIMC_ROOT}`, `${CONDA_ENV}`, `${WORKER_HOST}` and `${HOME}`. Set them for your machine before running a script. The shell scripts that start remote queues are provided as a record of the procedure; adapt them to your hardware.
- `tiebreak/test_*.py` run on a CPU: `python -m unittest discover -s tiebreak -p "test_*.py"` (some tests need the recorded inputs and are skipped or fail without them).
- Some helper files are copied into more than one folder because each experiment was run from its own frozen snapshot of the code.
- The scripts in `paper_tools/` expect the result folders produced by the experiments; the compact summaries on Zenodo contain the numbers used in the article.

## License

MIT, see `LICENSE`. The prompt banks on Zenodo are released under CC BY 4.0.

## Citation

Please cite the article above. A `CITATION.cff` can be added after publication.
