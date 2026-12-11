# Long run (Phase 6) — not run yet

This file is a placeholder. The ≥ 200k-step Childhood-mode life is run by the user on Google Colab. The report
is **generated from that life**, so nothing in it is written by hand before the numbers exist.

How to produce it (`notebooks/run_mind.ipynb`):

1. Sections 1–4: mount Drive and install. The settings use `CONFIG = "configs/infant_gpu.yaml"` and
   `TARGET_STEPS = 200000`. Start the life. It stops by itself at `TARGET_STEPS` (`run.stop_at_step`). If
   Colab disconnects, run cells 1, 2 and 4 again with `START_NEW = False`; the life resumes from Drive.
2. Section 7 waits and prints progress.
3. Section 8 runs every benchmark for the body plus the Phase 5 indicator benchmarks over `BENCH_SEEDS`.
   It writes `runs/<id>-bench.json` and the indicator checklist, and copies both to Drive.
4. Section 9 (optional, slow) trains each variant in `ABL_VARIANTS` for `ABL_STEPS` from a newborn brain and
   benchmarks it. Without `--variants`, `evals.ablate` runs every ablation for the body (28 for the infant).
5. Section 10 runs `python -m evals.long_run`. That rewrites this file and `docs/reports/long_run/curves.png`,
   copies them to Drive and offers a zip.

Without the notebook:

```bash
python -m brain.cli childhood --config configs/infant_gpu.yaml --set run.stop_at_step=200000
```

```bash
python -m evals.run --config configs/infant_gpu.yaml --run latest --seeds 0,1,2 --out runs/bench.json
```

```bash
python -m evals.ablate --config configs/infant_gpu.yaml --steps 20000 --prefix abl --variants full,no_meta,no_attention_schema,no_metacog
```

```bash
python -m evals.long_run --config configs/infant_gpu.yaml --run latest --bench runs/bench.json --ablations runs/abl-report.json
```

The generated assessment uses fixed rules (D-050). Add your own observations under *Notes from the run*. Do
not edit the numbers.
