# Short-sequence regression investigation

Source change: test the supported shape before reading the runtime opt-in environment variable. Non-target sequences retain upstream dispatch and no longer perform the opt-in lookup. No attention arithmetic or backward implementation changes.

`bench_sweep_clean.py`: same device / same binary runtime OFF/ON, BF16 causal Q16/KV8 D64, strided inputs, pack_gqa=False, 30 warmups, 12 alternating passes of 30 device-event samples. Environment changes are outside the measured interval. Plot error bars are paired-pass minimum/maximum, not confidence intervals. `sweep.log` preserves the additional run using the earlier timing placement.

`bench.py`: independent OFF build, prior PR build, revised build; 2K B1/2/4, contiguous/strided, pack_gqa=False/default. Two process runs per build, seven passes per run; ordinary queued calls and Graph replay are separate metrics. Runtime OFF/ON outputs equal on all 12 configurations. Measurements do not establish a causal sub-percent speedup for the source change.

Additional revised-build validation: 36 target forward output/LSE checks bitwise against installed FA2; six deterministic full-dO gradient comparisons bitwise against unchanged FA3 backward using FA2 saved tensors; six nondeterministic gradient comparisons recorded, finite, without claiming bitwise equivalence. Resource audit: 45 shared kernels with identical resource records, one added target kernel; no SM89 coverage.

The original 2K 0.986x/0.996x observations are retained in the previous artifact revision. Repeated independent-build measurements do not reproduce a stable device-kernel regression. This does not guarantee zero latency variation, nor meet the requested 1.50x target.
