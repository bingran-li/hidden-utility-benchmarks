# Release scope and provenance

**Audience: human collaborators.** This repository is a curated public reference snapshot, not a dump of private research history.

## Included

- Evaluator/protocol and independent replay verifier for Redoxmers v2.
- Non-LLM reference methods, synthetic examples and tests.
- The nine-output DOCKSTRING extension, evaluator-side preparation, durable episode runner and verifier.
- Known-attribute Pareto/HV landscape diagnostics.
- Derived aggregate/per-repetition metrics for240 Redoxmers main episodes,80 separate diagnostic episodes and160 DOCKSTRING episodes.
- English human task/result/setup documents and a separately labeled AI execution plan.

## Excluded

Chinese planning notes; private status/recovery logs; original conversation transcripts; old-v1 artifacts; LLM deployment/inference code; cloud/SSH transport/configuration; credentials; raw tables, molecular features, source-row score arrays, full action logs/checkpoints; downloaded papers and audio. No permissions to those resources transfer with this repository.

## Public-version changes

The evaluated scientific definitions and historical metric files are preserved. Code is reorganized into a portable source-root package, test fixtures use synthetic context instead of parent-directory research files, real molecular-representation integration assets are omitted, preparation uses a package-local evaluator specification, and source manifests refer to this export. Landscape cache inputs are hash-bound and unsupported shortlist sizes rejected. These portability/safety changes do not retroactively rerun or alter the reported experiments.

`SOURCE-MANIFEST.json` hashes the public Python/C++ source files; `RESULTS-MANIFEST.json` hashes the exported metric artifacts. Historical private-run manifest hashes inside derived result JSON identify the original frozen execution snapshot, **not** the public release. Different public/original source hashes are expected and are not silently substituted.

The original real-data action logs are not public; published verification describes the completed private-data audit. Readers can rerun synthetic tests and recompute statistical summaries from published repetition metrics. Full real-data reproduction requires separately obtained upstream data, permitted storage and new logs.

See `NOTICE.md` for dataset/paper attribution and code-licensing status.
