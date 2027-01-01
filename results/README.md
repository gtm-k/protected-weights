# Results

This folder holds the numbers of the study in machine-readable form.

| File | Content |
|---|---|
| [aggregate.json](aggregate.json) | The final aggregate of both model sizes. The study's own code built it in one cloud job from the stored score outputs (`cloudrun/aggregate.py`). The cloud scores, package sizes and paired intervals in the paper and on the [results page](../report/index.html) come from this file. The results page also shows numbers from three other records: the cross-device comparison (published here as a CSV), the result of the amended cross-device rule, and the job ledger. The last two stay private. |
| [local-study-0.6b.csv](local-study-0.6b.csv) | The twelve versions of the first study on the laptop GPU (Table 4 of the paper). |
| [cross-device-0.6b.csv](cross-device-0.6b.csv) | The comparison of identical weights on two GPU models (Tables 8, 9 and 11 of the paper). |

## Reading aggregate.json

- `body.scales` has one entry for each model size, `qwen3-0.6b` and `qwen3-32b`. Each has `arms`: `original`, `magnitude`, `hqq4` and `hqq8`.
- For each arm: `ppl` and `ppl_ratio` (WikiText-2 perplexity and its ratio to Original), `correct_norm_count` and `arc_delta_count` (ARC-Easy items correct and the change from Original), `package_bytes` and `reduction_percent`, `bits_per_target_weight` and `package_bits_per_parameter`.
- `ppl_within`, `arc_within` and `reduction_within` say whether the arm met each limit. `classification` is WITHIN only when it met all three.
- `comparisons` holds the fixed-text intervals and the counts of items gained (`g`) and lost (`l`).
- `manifest_sha256`, `loaded_state_anchor` and `file_inventory` identify the package and the model state that was scored. A rerun can compare its own values with these. The 32B Original is the exception: it was scored from the pinned source files with no package, so its `manifest_sha256` is null and five inventory entries have no hash. Use its source pins and its `loaded_state_anchor`.
- `body.score` names the code archive, the container image and the dependency lock of the score jobs. `sha256` at the top level is the digest of `body`.
- `provenance` lists run identifiers of the author's private job storage. They identify the inputs of the aggregate. The per-token and per-item score files stay in that storage.

The limits are: perplexity ratio at most 1.05, ARC-Easy change at least -2 percentage points, and a package smaller than Original. Scores are the study's own under one pinned protocol, after each package was decoded to dense BF16 weights. They are not leaderboard results.

## Notes on the results page

The study's frozen code renders `report/index.html`. This release adds one block of notes at the top of that page, marked as added after rendering, and changes no other text. The notes say the same as the first three points below:

- **First-score rule.** The page says that the first completed score enters the aggregate. For the 32B Original this release departs from that rule. The Original was scored twice, on GPU drivers 580.178.04 and 620.73.04. The aggregate took only the second score, so that all four 32B arms share one driver. For that reason its `driver_drift` field is false and its driver list is empty. The two scores were compared outside the aggregate and were bit-identical (paper, Section 5.3), so no number changes.
- **The 21-item band.** The page says that changes below 21 items cannot be told from GPU numerics. Read this as a reporting convention. It comes from one comparison of two GPU setups at 0.6B, which also differed in driver, machine type and code archive. The study has no such comparison at 32B.
- **Near-ties.** Items whose normalized prediction changed between the two setups had smaller median margins than all items (see `cross-device-0.6b.csv`). The study set no cutoff that makes an item a near-tie.
- **Identifiers.** The page and the aggregate name job identifiers, job-spec names and a commit of the author's private storage. They identify inputs and are not reachable.

## Licence

The files in this folder are under [CC BY 4.0](../LICENSE-CC-BY-4.0).
