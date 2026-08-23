# Stage 4.1M Local-Cache Authorization Hotfix v1.0.1

- Parent commit: `d30e53f580e246cc5d845d2155b085c8cfef0518`
- Classification: `RUNTIME_DATA_ROUTING_ONLY`
- Scientific change: `false`
- Stage 4.1M scientific version: `1.0.0` (unchanged)
- Scientific configuration SHA-256: `b7b9b15c7830b070185b61584bc64b646a49a9e44dfe2b3930d6c1f63ca58b5b` (unchanged)

## Failure and correction

The inherited Stage 2.6M benchmark resolver opens all six predecessor partition index arrays, including Calibration Unknown. Stage 4.1M correctly forbids that partition, so local-cache preparation aborted before authorized staging.

Stage 4.1M now has its own resolver. It locates and opens only these exact frozen arrays:

- `train_known_indices.npy`
- `validation_known_indices.npy`
- `cross_day_validation_indices.npy`
- `cross_receiver_validation_indices.npy`
- `cross_day_receiver_validation_indices.npy`

It constructs benchmark metadata only for `train_known`, `p0`, `p1`, `p2`, and `p3`. It does not call the inherited broad `resolve_benchmark`, whitelist Calibration Unknown, suppress an abort, monkey-patch the guard, or change counter semantics.

The disposable local cache is reused only when its complete manifest and every shard/hash validate. A missing, incomplete, or invalid local cache is removed only from `/content/wisig_stage4_1m_local_v1_0_0` and rebuilt. Canonical Drive artifacts are never deletion targets.

The runtime Stage 00 manifest records the parent implementation, executable hash, hotfix classification, exact allowed set, and unchanged scientific configuration.
