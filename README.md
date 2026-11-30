# provision-policy-eval-gate

A small, working evaluation gate for recorded policy episodes: it scores a
policy on success, horizon and safety violations, breaks the results down by
input modality, and gives a pass/fail gate verdict with reasons.

Built by Siva Dheeraj as a hands-on companion to his application to Provision
Labs (Research Engineer). Provision scales physical-AI data and runs evals on
the policies trained on that data; this tool is the eval-side instinct in
miniature: deterministic, replayable, and strict about what counts as a
violation.

## Run it

```bash
python policy_eval.py fixtures/episodes.json
```

Prints a markdown report and exits 0 when the gate passes, 1 when it fails.

## Tests

```bash
python test_policy_eval.py   # or: pytest
```

16 tests cover validation, metric math, per-modality grouping, gate
thresholds, determinism and file loading.

## Episode format

```json
{"episode_id": "ep-001", "modality": "rgb", "steps": 148, "success": true, "violations": []}
```

Episodes are plain JSON so logs from any stack can be scored without an
adapter. The 20 bundled episodes are invented demo data across rgb, depth,
proprio and language modalities.

## Notes

- No dependencies beyond the Python standard library.
- Deterministic: the same episodes always produce the same report, which is
  what makes an eval gate worth trusting.
