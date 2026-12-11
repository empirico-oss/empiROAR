# Canvas layout and organization verbs

Moved out of the core skill because arranging the canvas is not needed to launch or sequence sessions. Load this only when the user asks to group, tidy, resize, place, color or annotate nodes. Same CLI conventions as the core skill (`sh "<shim>" <verb> ...`, `--flag=value` form, unique `--request-id` on `group`).

## Grouping

- `group --nodes <id,id> [--label "Frontend Team"] [--color C]` wraps sibling nodes or sibling groups in a new labeled frame. Every id must share one container; an ancestor cannot be grouped with its descendant.
- `ungroup --group <id>` dissolves a frame and promotes its direct children into the frame's parent (nodes stay put; only the frame is removed).
- `move --nodes <id,id> [--group <id>]` reparents nodes or group subtrees INTO an existing group, keeping each where it sits on the canvas. Omit `--group` (or pass `top`/`none`) to pull them OUT to the top level. This is how a node moves between frames: `move --nodes n1,n2 --group g2`. Invalid cycles are rejected. `move` takes no `--x`/`--y`/`--width` and refuses them rather than silently pulling the node out of its frame.

## Arranging

- `arrange --nodes <id,id> [--layout grid|row|column] [--cols N] [--gap px]` tidies without overlap. It works on top-level nodes OR on the children of ONE frame; every id must share a container (not two frames, not framed plus loose). Nodes are placed in the order listed. When the ids are a frame's children, that frame and every frame around it re-fit to hug the layout.
- `arrange --group <frameId> [--layout grid|row|column|lineage] [--cols N] [--gap px]` organizes a frame by naming it: it lays out the frame's direct children (a nested frame moves as one unit), then resizes the frame and every frame around it to hold them. The frame's top-left stays. `lineage` stacks one row per level of who opened whom among those children; it is refused with the reason when no opened-by or `--after` connection joins two of them. Pass `--nodes` or `--group`, never both. This is the call to make after `group`, or after opening stations into a frame, because grouping preserves each node's scattered position and a fresh frame is usually the wrong size.
- `arrange --group top [--layout tidy|lineage] [--gap px]` tidies the WHOLE canvas exactly like the user's Tidy canvas command: every top-level node and frame (a frame moves as one unit) is packed without overlap, each orchestrator placed first at the top-left of what it opened, with its team packed to its right (opened-by only; an `--after` wait moves nothing). Nodes nobody opened are packed after the teams. `lineage` stacks one row per level of opened-by and `--after`. Call it once after spawning teams, not after every open.
- `--gap <px>` (every `arrange` form) is the space between two packed items: a whole number from 0 (touching) to 400; omitted, 40. Above 400 is refused, not clamped. It is applied exactly, grid snapping on or off, and is not a frame's inner padding (a frame still keeps a margin around what it holds).
- `align --nodes <id,id> --edge left|right|top|bottom|hcenter|vcenter` aligns edges or centers; same one-container rule as `arrange`.

## Size and position

- `list --geometry on|off`: the text form adds `@ x,y w×h` in canvas coordinates (whole px), `in <frameId>` for a framed node and `collapsed` for a header-only one. The JSON rows ALWAYS carry `x`, `y`, `width`, `height` and `parent` (frame id or null). `x`/`y` are the numbers `place` takes; `width`/`height` the ones `resize` takes.
- `resize --nodes <id,id> [--width <px>] [--height <px>]` sets the size of existing nodes (one axis or both; the other is kept). Each value is held between that node kind's minimum and 2400x1600, applied exactly (no grid snapping); the reply reports the size applied and says when it clamped. A terminal's rows and columns follow. A group frame is refused (a frame sizes itself to what it holds; resize or `arrange` its contents). A COLLAPSED node keeps its header-only look (width applies now, height when expanded). A MAXIMIZED node is restored first. A framed node's frames re-fit around it.
- `place --nodes <id> --x <n> --y <n>` puts a node's top-left at canvas coordinates (give one axis to move along it only). `place --nodes <id,id> --dx <n> --dy <n>` shifts by an offset instead; the two forms do not mix. With several ids and `--x`/`--y` the nodes move as ONE block keeping their relative places, the block's top-left landing on (x, y). Whole px, within +-100000. A framed node STAYS in its frame, which grows or shrinks to hold it (to take it out, `move` it first); a frame moves with everything in it. A MAXIMIZED node is restored first. Values are applied exactly, no grid snapping.

Worked example, two tight columns of four sessions on a 1080x1920 vertical screen (at 100% zoom a canvas px is a screen px):

```sh
resize --nodes a,b,c,d,e,f,g,h --width 540 --height 480
arrange --nodes a,e,b,f,c,g,d,h --layout grid --cols 2 --gap 0   # ids fill row by row: pair each row's left and right node
place --nodes a,b,c,d,e,f,g,h --x 0 --y 0                         # pin the block to the corner
list --geometry on                                                # check
```

Rerun the same calls after a session is replaced, with the new id in its slot.

## Names, colors, notes

- `rename --node <id> --title "New Name"` renames any node (terminals, groups, stickies); renaming to the current title is a no-op and types nothing into an agent session.
- `color --node <id,id> --color C` recolors nodes, frames or stickies; `group` takes the same `--color`. C is a palette name or its hex (case-insensitive): blue #0a84ff, green #32d74b, yellow #ffd60a, red #ff453a, purple #bf5af2, teal #6ac4dc, orange #ff9f0a, claude #d97757, codex #10a37f, antigravity #00a3a3, gemini #4285f4, opencode #a78bfa, grok #64748b, copilot #8957e5, cursor #d9468f, custom #888888. The agent names are that CLI's brand color.
- `sticky --node <id|title> (--text "markdown" | --append "markdown") [--create yes]` writes INTO a sticky note: `--text` replaces the body, `--append` adds below on its own line. The body renders as markdown on the canvas and on the kanban card. `--node` matches a node id or a note's header title (case-insensitive; ambiguous titles are refused, use the id). With no match, `--create yes` creates the note titled after `--node`. A body that STARTS with `--` must be written `--text=<body>`. No confirm dialog; the note shows which agent last wrote it and when. Use one titled note per external source you mirror onto the canvas and rewrite it each run.

## Typical requests

- Group nodes by subject: one `spawn-team` per subject, or `open-agent` per node, then `group --nodes ... --label`, then `arrange --group <new frame id>`.
- Tidy my terminals: `list`, `group`, then `arrange --group <frame id>`.
- Tidy the canvas: `arrange --group top`, once, after the team is open.
- Same layout every time: `list --geometry on`, then `resize` + `arrange --gap` + `place` as above.
- Move a node into a group: `move --nodes <id> --group <targetGroupId>` (not `group`, which only wraps loose nodes). Break up a group: `ungroup`.
