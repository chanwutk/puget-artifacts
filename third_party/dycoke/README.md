# Figure 4 evaluator

This directory contains the shared `lmms_eval` runner and the four benchmark
tasks used for the Puget series in Figure 4. The source is the DyCoke fork
pinned by the original experiment at
`1a73777d794625baab4f03058287865dfccd4871`. See [LICENSE](LICENSE).

The task files retain the original prompts, splits, and scoring. The artifact
makes the local HLVid video directory configurable and fixes MVBench's default
cache path so it resolves under the home directory.
