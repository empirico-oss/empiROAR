# Projects, settings and product-gap reports

Moved out of the core skill: these verbs reach beyond launching sessions in your own project and ask the user to confirm or enable things. Load this when the work spans repositories, needs a product setting changed, or hits a gap in nodeterm itself.

## Opening in another project (`--project <id>`)

`open-terminal`, `open-claude` and `open-agent` accept `--project <id>`. It accepts exactly two things; any other id is refused: your OWN project id (identical to omitting the flag) or an id `open-project` returned to YOU in this session.

- Neither switches the user's view. Defaults inside the target are the TARGET project's (cwd, default account, permission mode).
- A session opened into a non-active project starts when the user next views that project (at once with `--run-now`, placed LAST on the line); do not poll for it. The reply says so.
- `--group`/`--after` cannot combine with `--project`. `--dry-run` cannot combine with it either.
- `run --node <id> --project <id>` starts a queued node in another project (your own, or an id `open-project` returned to you).

## `open-project`

`open-project --cwd </abs/path> [--name N] [--color C]` registers (or finds) the project for a local directory; the reply carries `{ projectId, name, cwd, created }`.

- Idempotent: the same cwd always returns the same project, never a duplicate. `--name`/`--color` apply only when the project is created (an existing project's name never changes; the reply gives its real name). A `--name` over 100 characters is cut when the project is created.
- Creating or adding asks the user to confirm (your first open of an already-registered project asks once too) and may be denied. A denial is FINAL; do not retry. The user may have turned the dialog off for agents in your project, in which case it just applies.
- Local only (refused from an SSH project). It never focuses the new project's tab; use the returned id with `--project`.
- On the Server Edition it is a restart-recovery operation only: pass `--cwd` for an exact local project already saved in that Server workspace. It never creates, adds, renames, recolors or focuses a project; register a missing project in the UI first.

## Multi-repository work (one project per repository)

When workstreams live in DIFFERENT repositories, give each its own project rather than piling every session onto your canvas: `open-project --cwd <repo>` (the user confirms once; idempotent thereafter), then `open-agent --agent claude --project <returned id> --prompt "<task>"`, one repository at a time. With a RETURNED id neither verb moves the user's view; a session opened into a non-active project starts when the user next views it, or at once with `--run-now`. There are no cross-project links: read a repository's results by opening a reader agent inside that project and linking within it.

## `settings`

- `settings [--project <id>]` lists the settings you may read and ask to change, with current values; `settings --get <key>` reads one. The whole allowlist: `agentMessaging` (project, true|false), `snapToGrid` (machine, true|false), `gridSize` (machine, 8-96), `defaultNodeWidth` (machine, 280-2400), `defaultNodeHeight` (machine, 160-1600). A project key reads as what is in effect RIGHT NOW (`agentMessaging` is on only once the user has confirmed it on this machine), not just what the project file says.
- `settings --set <key> --value <value> [--project <id>]` asks to change one. The user ALWAYS confirms, every time; no "don't ask again" covers this verb. `denied by user` is FINAL: do not ask again for the same change. A value already in effect answers "nothing changed" without a dialog. `--project` (your own project or an id `open-project` returned to you) applies only to a project key. A key off the list is refused by name, and some can never be changed from here: permission modes, accounts and credentials, node identity, browser control, telemetry, keybindings, confirm waivers. Those are the user's decisions, so ask the user instead of retrying. The Server Edition reads settings but refuses every `--set`. Use flags only; `settings get` / `settings set` are not a form.
- Turning on `agentMessaging` is how the user lets sessions `send` to each other. It is a user-owned switch, so ask for it when a workflow needs it rather than looking for a way around its absence.

## `report-issue`

`report-issue --kind <code> --title <one line> --body <text> [--dry-run]` opens a GitHub issue in THIS project's repository when NODETERM ITSELF could not do something. It is off by default: the user switches it on per project, and until then it is refused by name.

- FILE WHEN the thing you could not do is a gap in the product: a verb refused because this edition does not implement it, a capability that does not exist, a refusal whose reason is "nodeterm cannot do this", something the skill told you to do that has no way to be done.
- DO NOT FILE for your own mistakes (wrong flags, a bad id, a misread verb), a failing test, broken code in the repository you are working on, or anything the user asked for that you merely found hard.
- ONE ISSUE PER DISTINCT GAP. Do not check for duplicates first: repeats are recognised by `--kind` plus the title and folded into the existing issue. Keep `--kind` STABLE for the same gap (it is half the fingerprint): a code like `verb-unsupported` or `capability-missing`, never a sentence and never something that changes per run.
- Limits: 5 reports per nodeterm run and 20 per day, per project; past either you are refused by name and must tell the user instead.
- Everything sent is redacted (tokens, keys, home directories, ssh addresses, environment values) and shortened, but write it as if public: no credentials, customer names or private hostnames in `--body`. `--dry-run` returns the exact text that would be published. Every issue is labelled `agent-report` and says plainly that a machine filed it.
- Refusals are terminal unless they say otherwise: `report-disabled`, `report-no-repo` (this project has no GitHub repository; do NOT file it somewhere else), `report-scope-missing` (the token cannot write issues), `report-cap-run`, `report-cap-day`. The Server Edition refuses the verb.
- This is a nodeterm product report channel. It is not permission to open issues in the project's own tracker, which the project role contract governs separately.
