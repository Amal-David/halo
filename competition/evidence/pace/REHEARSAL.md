# Fresh generation and scoring

The first study is the primary evaluation. We later regenerated every response with the same input token hashes, settings, public vLLM image and three sampling seeds. We preserved the original evaluation, including the failed oracle check. This repeat evaluates inference variation for a fixed training run.

| Checkpoint | Original | Fresh | Passes out of 4,365 | Tokens per solve | Generation seconds | Grading seconds |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 58.99% | 59.35% | 2767 | 535.3 | 468.8 | 136.4 |
| After Hours v2b | 67.28% | 67.09% | 3058 | 417.7 | 515.1 | 155.4 |
| Pace | 71.76% | 72.29% | 3223 | 352.6 | 589.5 | 170.1 |

Time in the manifest is the candidate's generation and grading runtime added together and rounded up to the next tenth of a minute. The measurements include model loading. They exclude provisioning, queueing, downloads outside the worker and the gap between stages. The two processes ran in separate Modal containers using the same image. The host Docker wrapper has been syntax checked but has not been run end to end on a Docker GPU host.

The network-disabled worker could not return a large result blob on its first execution. We compressed the transport payload and regraded the saved outputs with the same limits. We retained every completed verdict. The supplemental changed-rule suite was measured separately.
