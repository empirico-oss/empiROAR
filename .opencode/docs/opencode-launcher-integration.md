# OpenCode launcher integration

This is the maintained launcher note for the effective project-local configuration. Read-only inspection of Nodeterm 0.5.1 app code and shim help on 2026-11-12 established the constraints below; that inspection was not an end-to-end runtime pilot. Source: external `/Applications/nodeterm.app/Contents/Resources/app.asar`; the binary and extracted source are not copied here. Recheck after application upgrades. Project configuration and instructions can load in a PR worktree before merge; merge delivers the files to `main`, not an activation switch for this checkout.

## Issue launch prompt

Bare `--issue`, `--issue --prompt`, board **Start with agent**, and board dispatch use `issueLaunchPrompt`, whose closing restriction forbids comments/PRs unless requested in that session. A standing owner grant does not erase that conflicting launch restriction. These launch modes are **not approved autonomous-owner recipes** until the external launcher is fixed and tested. No large authorization override paragraph is staged as a workaround.

The inspected integration route is `--issue` together with **`--prompt-file`**. Inspection of `launchPromptFor` shows that an explicit prompt file supplies the whole brief instead of the issue template, while `issueRefPre` still supplies the native issue binding. Do not combine `--prompt` and `--prompt-file`. The prompt-file path must be absolute, exist and contain no newline in its path. The project-local coordination skill contains the exact launch mechanics, request-ID/deduplication rules and a short role/issue/policy/workspace brief. It requires no handoff tool or schema. Actual generated prompt, binding and profile identity still need fresh-session verification.

This is implementation evidence, **not** an end-to-end launch test. Before relying on it in real work, dry-run and inspect the generated prompt, issue binding, actual profile and effective permissions before allowing a bounded task to proceed. Board Start/dispatch have no equivalent verified whole-brief route; fixing them is separate Nodeterm work, not part of this repository refactor.

## Actual OpenCode profile selection

Nodeterm's interactive OpenCode launch uses `opencode --prompt <text>`. The installed OpenCode CLI has no top-level `--agent`, and Nodeterm does not honor `--model` for OpenCode. A role name in a brief is **not** selection of the runtime agent or its permissions.

Select the intended named profile through a supported OpenCode mechanism and verify the session's actual agent before work starts. In particular, a `Role: code-review` brief in a `build` session does not make it read-only. If selection cannot be established, stop launch logistics and report it; do not rely on prose as a substitute. Independently selected `implementer` remains a supported project role; automatic profile selection by Nodeterm remains unverified. Requested model text is not evidence that a model was selected.

## App-owned global skill copies

Nodeterm regenerates `manage-nodeterm-canvas/SKILL.md` and `get-linked-context/SKILL.md` in both OpenCode and Claude global skill roots. Its receipt-tracked writer recreates missing owned files and retains locally changed files when they differ from its recorded receipt. **Hand deletion is not durable cleanup.**

After the published files are in use, the user chooses either:

- keep app-owned generated copies for other projects, and verify that this project's local skills shadow them by documented V2 precedence; or
- decline the corresponding integrations through Nodeterm's user-owned settings and verify the resulting discovery set.

Do not silently change those settings or edit external templates here. The generated copies remain consumers of Nodeterm integration mechanics, not the canonical authority contract for this repository. The project-local definitions deliberately remove the conflicting workflow rules. User-controlled messaging and other product dialogs remain real boundaries.

The shim path is not exported as a path variable or installed on PATH by the inspected integration. The project-local canvas skill documents the macOS default relative to `$HOME` and how to obtain the exact path from the generated copy. `NODETERM_CANVAS_CONTROL` is a grant flag, not a filesystem path. Do not invent a shim location from environment values.

## Other remaining global consumers

- **Do not remove `python-best-practices` during global cleanup.** The project-local `github-pr-review` skill tells reviewers to load it for Python changes, and it stays a **global** skill (`~/.claude/skills/python-best-practices/SKILL.md` and `reference.md`). It is deliberately not vendored into the project. Other unchanged domain skills remain where inventoried.
  - *Portable, offline:* final-layout verification checks that the effective PR-review skill names the dependency and that cleanup guidance preserves it. Neither the active role contract nor the skill requires a staging file to operate.
  - *Host-specific, optional:* file presence can be checked under the caller's own global skill root. Presence is **not** proof that the runtime registered the skill.
  - *Runtime check:* in a fresh session on a host that still has the global, confirm `python-best-practices` appears in the harness's effective skill listing or loads by name, and that a Python-change review actually loads it. If it is missing, the user restores the global before relying on PR review for Python. An effective-profile review lifecycle has not been certified by static publication checks.
- `implement-feature` and `implement-linear-issue` are dormant, user-invoked other-workflow skills, not evidence of activation in the audited session. Both reference the retiring handoff skill. Before global retirement, the user must reconcile those references or explicitly retire those workflows after confirming usage; do not invoke their unchanged recipes expecting a removed dependency to work. This rollout does not delete them or replace their workflow with a new framework.

## Publication runtime observations (OpenCode 2.2.7)

The effective project files loaded in a PR worktree before merge. In a fresh `explore` session, the actual agent was `explore` and the checkout location was verified through session metadata. The session also showed injection of global collaboration principles, root `AGENTS.md`, `.opencode/AGENTS.md` and `.opencode/docs/agent-roles.md`, and wrote its report through the intended file tool in approved external scratch. This covers discovery only, not independent code review or an implementation/review lifecycle.

The documented registry APIs use a deep-object query, `location[directory]=<checkout>`; without it the CLI's default location was the home directory, not this project. With the correct location, the agent registry exposed the local implementer/ProjectManager profiles in `all` mode, and the skill registry resolved the migrated skills to `.opencode/skills/` and `python-best-practices` to the current user's global skill root. Registry paths demonstrate discovery/precedence, not successful invocation.

The fresh `explore` session's two attempted skill loads were rejected with `Permission denied: skill`; no content was loaded and no alternate tool was used to obtain it. The visible effective profile includes an ordered wildcard `action: "*", resource: "*", effect: "deny"`, so checking only skill-specific rules does not establish the denial's origin outside the profile. Do not modify active configuration or saved approvals merely to escape that denial. Skill loading under the intended implementation/review profiles remains unverified.

`check` and `repo_state` were not advertised in that fresh profile's tool catalog. Their effective modules and local declared dependencies import successfully, but importability is not runtime registration or availability in another profile. No analysis recipe was launched and no unsupported tool-registry endpoint was invented. Actual custom-tool availability in the intended owner profile, Nodeterm primary-agent selection, parent/child permissions and the PM → owner → reviewer lifecycle remain unverified.

## Historical background (optional)

Capture inventories and publication audits are provenance and background only. They are not runtime configuration or required authority sources. Maintained implementation lives in `.opencode/`, root `AGENTS.md` and `agents/docs/`; frozen candidates are not competing current definitions.
