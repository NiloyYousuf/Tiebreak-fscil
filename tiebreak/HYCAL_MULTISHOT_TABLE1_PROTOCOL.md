# HyCal multi-shot completion for VENUE Table 1

This queue fills the nine unfinished HyCal cells in primary Table 1: support
shots 1, 10, and 20 on CIFAR-100, CUB-200, and miniImageNet.  Every cell runs
HyCal and HyCal + TIEBREAK on 20 identical support seeds, frozen OpenAI CLIP
ViT-B/16 features, the canonical class order, and the same query rows.

The scorer is the frozen equation-level reconstruction used by the completed
five-shot HyCal campaign.  It retains the source-defined
`lambda=1e-4`, `gamma=1`, and `(alpha,beta)=(1,0)` at every support size.
With the declared right-sided `beta -> 0` limit, 10- and 20-shot classes have
unit Mahalanobis weight.  A one-shot novel class lies exactly at `alpha` and
therefore receives weight 0.5, giving the printed cosine/Mahalanobis mixture.
The already-declared higher-is-better convention
`1 - per-query minmax(positive Mahalanobis distance)` is consequential in the
one-shot reconstruction and is not selected from target performance.

For each dataset and support size, TIEBREAK's `(K, eta)` is independently selected
from six shot-matched, labeled-base pseudo-FSCIL episodes.  Target support,
queries, labels, and metrics cannot influence that selection.  All target
evaluations use verified support-index manifests reconstructed from the
released BiMC data manager before either arm is scored.

The queue is cell-restart-safe: completed derivations and 20-seed results are
validated and skipped, while an interrupted cell is recomputed.  The final
analysis recomputes paired means, 95% intervals, and win/tie/loss counts from
the stored seed rows and writes SHA-256 manifests for code, support maps,
derivations, results, and analysis.
