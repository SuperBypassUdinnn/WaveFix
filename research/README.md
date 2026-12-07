# Research Track — Model Research Workspace

This directory holds the WaveFix model research workspace (track C of the
hard-fork plan). It is a scratch space for evaluating open-source speech
enhancement and separation candidates against the bundled DeepFilterNet3
baseline. Nothing here is part of the shipping pipeline; it feeds the model
registry and bench harness once a candidate is vetted.

## Contents

- `LICENSES.md` — license ledger for bundled and candidate assets/models.
- `CANDIDATES.md` — candidate model ledger with status (done / to download / to acquire / stretch).
- `manifests/bundled.json` — bench fixture manifest for the bundled asset pair, consumed unchanged by `df.eval.fixtures.load_fixtures`. Entry paths are relative to this `manifests/` directory.
- `manifests/assets/` — staged copies of the bundled audio pair (created by the fixture test at runtime; skipped when the repo-root `assets/` is absent).

## Manifest format

`bundled.json` is a JSON array of `{"name", "noisy", "clean"}` entries. `noisy` and `clean` are resolved against the manifest's parent directory by `df.eval.fixtures.load_fixtures`, so this manifest works with the sub-project A loader unchanged.
