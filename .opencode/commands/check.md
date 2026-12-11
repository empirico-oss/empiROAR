---
description: Run a configured repository check recipe (tests/typecheck/lint/build) and report its real exit status.
---

Check recipe to run (plus optional targets or filter): $ARGUMENTS

1. If the recipe name above is empty, ask the user which configured recipe to run — never guess a command, never invent a recipe name, and never run anything without one.
2. Parse the input: the first word is the recipe name; if the user named targets or a filter expression (for example `tests -k login` or `typecheck src/foo`), pass them as the `targets` array / `filter` string of the `check` tool. Pass the recipe name as `recipe`.
3. Call the `check` tool once. It runs the repository's own configured command and returns the actual child exit code (no `tail`/`head` pipeline masking), parsed test counts only where a verified parser supports them, and the absolute paths of the log files it wrote (the tool decides where; report the paths it returns).
4. Interpret the result honestly:
   - `passed` = the process exited 0 (with parsed test evidence when the recipe's parser provides it).
   - `failed` = the check ran and reported failure. An expected TDD RED is still `failed` — say that plainly, never rephrase it as success.
   - `no_tests` = supported evidence (e.g. pytest exit 5) that no tests were selected; this is not a failure by itself — tell the user why nothing ran (filter too narrow?).
   - `unknown` = no trustworthy verdict (timeout, cancellation, missing executable, invalid registry, unrecognized or contradictory output). Read the `error` field and log paths; report what happened rather than retrying silently. Do not re-run on timeout without the user's decision.
5. If the tool reports `configuration_missing`, `unknown_recipe` or `configuration_invalid`, tell the user the exact expected registry path and that nothing was created or modified automatically — configuring recipes is the repository owner's explicit choice (the format is shown by `workspace/check/samples/check-recipes.example.json` beside the tool's helper code).
6. Report the outcome with the exit code, counts when present, the first few failure entries with file/line, and the log paths. Read the full logs from those paths when diagnosing instead of asking for another run.
