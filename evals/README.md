# Evaluation results (checked in CI)

`results/*.json` are written by the eval scripts after a complete run, together with a
fingerprint of the prompts and search code they measured. `python -m scripts.eval_gate`
(run in GitHub Actions) fails when:

- a prompt or the search code changed but the evaluation was not re-run (**stale**), or
- a score is below its floor in `thresholds.json` (**regression**).

Floors sit a little below the current scores to allow for small model variation.
To update after a change: re-run the eval script, check the numbers, commit `evals/results/`.
