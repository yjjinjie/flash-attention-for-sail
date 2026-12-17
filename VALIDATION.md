# SM80 HD64 forward validation

Source: 8fb5ce5; upstream: 45dfd05. ZW810E, BF16 causal Q16/KV8/D64.

| Build register limit | Compile-time feature OFF | Compile-time feature ON |
|---|---|---|
| 192 | 12 targeted cases pass | 12 targeted cases pass |
| 256 (upstream default) | 12 targeted cases pass | 12 targeted cases pass |

Both enabled builds pass 12 full-random-gradient saved-tensor comparisons. Further 192-limit validation: 36 sparse-gradient FP32-reference cases, 36 dynamic Graph replays, 36 accumulated parameter updates, 15 scale fallback cases, and 8 existing official output/gradient cases. Memcheck and synccheck report zero errors for the tested B1/16K forward/backward smoke case.

At each limit the OFF/ON physical SM80 images have 45 common kernels with identical register/stack/static shared-memory resource records, plus one extra target kernel in ON. There are no SM89 kernels in these trimmed artifacts: no SM89 coverage is claimed.

The performance plot uses the 256-limit build, same-device runtime OFF/ON, five warmups and six alternating passes of ten samples. Effective attention FLOPs = 2 * B * Q_heads * D * S * (S + 1), counting causal QK and PV only; not whole-model throughput. Short shapes retain upstream dispatch. Raw medians and per-pass measurements are in default_sweep.log and performance.json. Run plot_results.py with matplotlib to regenerate the figure.

Full build-feature/Holmes matrices, full official and QSA suites, OpenOPForge, other hardware, and training convergence remain unverified. The earlier racecheck attempt timed out with no verdict. These results do not establish bitwise equivalence between FA2 and FA3 backward implementations.
