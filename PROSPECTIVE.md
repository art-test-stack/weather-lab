# Saved late-2026 replay

The frozen [suite configuration](configs/hourly_post_benchmark_2026_v1.yaml) references the
[specification and input hashes](benchmarks/specs/hourly-post-benchmark-2026-v1.yaml).
The [matrix configuration](configs/hourly_matrix_post_benchmark_2026_v1.yaml) selects 39 exact saved
Benchmark configurations using their original run hashes and pins both parent-to-extension mappings.
The [original matrix recipe](configs/hourly_matrix_2026_bf16_v2.yaml) describes the model recipes.
The [experiment protocol](docs/experiment_protocol.md#late-2026-historical-replay) explains the
historical availability assumptions. Observations are from Météo-France. Named AROME runs are from
Météo-France via the [Open-Meteo Single Runs archive](https://open-meteo.com/en/docs/single-runs-api).
The observation and forecast delays are replay assumptions.

## Verify the saved comparison

Make the original `hourly-2026-v3` catalog and the pinned late source suite available in the checkout
or its configured local bucket mount. Keep the saved forecasts and all case data read-only. In a
scratch directory under `.tmp/codex/`, add a `runs` symlink to the saved late matrix's `runs`
directory. The comparator creates its own `comparisons` directory in that scratch location.

```bash
weather-lab --offline local-benchmark compare \
  --config configs/hourly_matrix_post_benchmark_2026_v1.yaml --out "$scratch"
```

Check the local source and catalog before running the command, and disable network access during
verification. The command scores existing predictions without loading model weights. Compare
`common_support.parquet` and `shared_arome_metrics.csv` with the
[original committed checksums](https://github.com/art-test-stack/weather-lab/blob/1a12c89ccb04420c038c11c25f511eafd15d9999/benchmarks/specs/hourly-2026-extended-view-v1.yaml#L5-L11).
Keep the original `provenance.json` with the scores. Re-scoring after a code move can change the
comparator hash in the new provenance.

The original execution used the source tree at
[`bbf053c`](https://github.com/art-test-stack/weather-lab/commit/bbf053ccd24897cae7d393d9fc2f45ea6186aa08).
It recorded mixed bf16 on MPS with eight cases per batch. Repeated t0-gamma MPS/bf16 calls can differ
slightly. Byte-for-byte score reproduction applies to the saved forecasts.
