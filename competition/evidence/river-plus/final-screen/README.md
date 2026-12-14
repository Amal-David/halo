# Last CPU screening round

After the official measurement we tried a fast path for ASCII words following a space, an earlier exact piece cache lookup with a shorter hash for medium-length pieces, and both together. Each experimental change was applied independently to the same measured implementation. The comparison ran 100,000 pinned documents in fresh processes with 16 CPUs in the Halo 1.3.1 image. Each trial calls dataset preparation and digests every file in the resulting train split. The raw records list treatment, elapsed seconds, peak RSS in KiB and SHA-256. These are development diagnostics, separate from the reference benchmark.

| Treatment | Median seconds | Paired wins over River Plus |
|---|---:|---:|
| River Plus | 0.7883 | — |
| ASCII scan | 0.8133 | 2/4 |
| Earlier lookup | 0.8056 | 2/4 |
| Both | 0.7798 | 2/4 |

All 16 outputs had identical digests. The combined variant reduced the median elapsed time by about 1.1%, below the predeclared 5% threshold. None met the three-pair win requirement. The submitted encoder remains the one measured by the official reference kit.
