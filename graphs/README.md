# Graph files

A graph file describes the payload: nodes, masses, power, limits, surfaces and
conductors. One file is one configuration. The file name without `.json` must be
equal to `name`. `baseline.json` is the example.

## Rules for every input file

- JSON. Run `thermal.py fmt <file>` to write the canonical layout: one record per
  line. `fmt --check` only reports.
- The unit is in the key: `_m`, `_kg`, `_w`, `_w_per_k`, `_w_per_m_k`,
  `_j_per_kg_k`, `_j_per_k`, `_kg_per_m3`, `_deg`, `_c`, `_c_per_min`, `_h`, `_s`.
  Temperatures are deg C.
- Ids match `[a-z][a-z0-9_]*`. Node, surface, conductor and sky-region ids are
  unique across a graph and the environment it runs in. Reserved: `space`,
  `mount`, `mount_footprint` (only the id of the mount footprint) and the mode `off`.
- `tag` is one of GIVEN, DERIVED, VERIFIED, SNIPPET, ASSUMED, OPEN. `src` and
  `note` are optional text. A tag is required on every material, finish, mass item,
  conductor part, switch, surface, limit set, power row, control scheme and footprint.
- `src` that starts with `INPUTS` names sections of `INPUTS.md`, for example
  `"INPUTS 4, 8A.3"`. A section that does not exist is a warning.
- An unknown key or a key written twice in one object is an error.

## Top level

| Key | Content |
|---|---|
| `schema` | `"tcs-graph/1"` |
| `name`, `description`, `frame` | text, all three required; `frame` says what the body axes mean |
| `totals` | optional: `mass_kg`, `power_w` per mode, tag. Not model input; checked against the sums |
| `materials` | required. Map id -> `cp_j_per_kg_k` (required), `k_w_per_m_k` (for bars), `rho_kg_per_m3` (for `size_m`), tag |
| `finishes` | map id -> `absorptance`, `emittance` (infrared), optional `min_temp_c`, tag. `absorptance` is a number (no change with life) or `{"bol": x, "eol": y}`; both keys are required in the map (S5). Every surface names one with `finish` |
| `poses` | map id -> `{}` (as written), or one rotation (`group`, `axis`, `angle_deg`, optional `pivot_m`, default the origin), or `moves`: a list of such rotations |
| `power` | list of `{"node", "w": {mode: watts}, tag}`. A mode is any name in a `w` map; a node without that mode has 0 W in it. `off` is reserved: every node 0 W |
| `controls` | optional. Map id -> control scheme (see "Control schemes") |
| `mount` | optional: `{"node", "footprint": {"id": "mount_footprint", "x_m", "y_m", "z_m", tag}}`; `node` and `footprint` are optional. `node` and mount legs exclude each other (see "Mount legs") |
| `nodes` | required. List of nodes |
| `conductors` | list of conductors |
| `fasteners` | optional. Map id -> `{"material", "mass_kg", tag}` (see "Joints") |
| `joints` | optional. List of bolted joints (see "Joints") |

## Node

`{"id", "label", "group", "view_xy": [col, row], "at_m": [x, y, z], "mass": [...], "limits": {...}, "surfaces": [...]}`

- `id` is required; `label`, `group`, `view_xy`, `at_m`, `mass`, `limits` and `surfaces` are optional.
- `at_m` (optional): a point of the node in the body frame, 3 finite numbers (S2). A
  pose moves it with the node's `group`. The resolved file writes it in the site frame,
  and only on the nodes that have it.
- Mass item: `{"what", "material", "mass_kg"}` or `{"what", "material", "size_m": [a, b, c]}`
  (mass = density x volume). Write one of `mass_kg` and `size_m`. `what` is optional.
- `limits` (optional): any of `cold_survival_c`, `cold_operating_c`,
  `hot_operating_c`, `hot_survival_c`, `max_rate_c_per_min`, and a tag. Leave out a
  limit that does not exist. Order: cold survival <= cold operating < hot operating
  <= hot survival.
- `group` names a set of nodes that a pose turns.
- A node without surfaces is allowed.

## Surface

Every surface emits from the side its normal points to. Five forms:

| Form | Keys |
|---|---|
| Aligned rectangle | `"normal": "+y", "x_m": [lo, hi], "y_m": value, "z_m": [lo, hi]` (one number, two spans) |
| Tilted rectangle | `"shape": "rect", "corner_m", "edge_u_m", "edge_v_m"` (normal = u x v) |
| Triangle | `"shape": "tri", "corner_m", "edge_u_m", "edge_v_m"` (vertices corner, corner + u, corner + v; normal = u x v) |
| Disc | `"shape": "disc", "center_m", "normal", "radius_m"` |
| Cylinder | `"shape": "cylinder", "center_m", "axis", "radius_m", "length_m", "side": "out" or "in"` |

Also on every surface: `id`, optional `masked_by` (ids of coplanar surfaces that are
holes in this one), `finish` (required: a finish of `finishes`), and the tag. `normal`
and `axis` are required: an axis name (`"+x"` ... `"-z"`; `"x"` means `"+x"`) or a list
of 3 numbers.

In `baseline.json` the finish `silver_teflon_10mil` (Silver Teflon tape 10 mil:
absorptance 0.08 at `bol` and 0.10 at `eol`, emittance 0.81, `min_temp_c` -40) covers
54 of the 68 surfaces, the faces of the inner cavity included. The lens fronts, the
camera bodies, the three boards (Jetson carrier, EPS, stage controller), the copper end
fitting and the face of the stage rotor name finishes of their own.

A cylinder is the curved surface only. A barrel (`"side": "out"`) without end caps
shows its inside through the open ends, and the trace reports back hits (rule G5).
Close the ends with disc surfaces. Holes in a cylinder are not supported.

A triangle emits on one side, like a rectangle: order the edges so that u x v points
out of the body. The edges need not be perpendicular; its area is |u x v| / 2. Two
triangles that share an edge tile without a gap or an overlap, so a sloped or
stepped outline is a rectangle plus triangles. A triangle may have holes (rectangles or
discs inside it, in its plane). A triangle cannot be a hole (rule G2). Parallel or zero
edges and numbers that are not finite are rule G1.

## Conductor

`{"id", "a", "b", "parts": [...]}` or `{"id", "a", "b", "switch": {...}}`.

- Parts are in series. A part is `{"what", "g_w_per_k"}` or a bar
  `{"what", "material", "section_m": [w, t], "length_m"}` (k A / L). `count` puts
  identical parts in parallel. `what` and `count` are optional. Heat flow is positive
  from `a` to `b`.
- Switch: `g_on_w_per_k`, `g_off_w_per_k`, `on_above_c`, `off_below_c`,
  `sense` (`colder_end`, `a` or `b`), `q_max_w` (a number, `null` or left out for no
  limit), `starts_on` (`true` or `false`), tag. All other switch keys are required.
- `poses` (optional): a list of pose ids. The conductor then exists only in those
  poses, for a contact that a pose makes or breaks (in `baseline.json` the lens barrels
  rest in the launch lock only when stowed). Left out, the conductor exists in every
  pose. The resolved file of a pose and the solved network hold only the conductors of
  that pose. The topology rules (T1, T3, T4) and S7 count a conductor of any pose.

## Mount legs

A conductor whose `b` is `mount` is a mount leg: it carries heat from `a` to the
environment's `mount.to`, with its own parts or switch. `mount` as `a` is rule S4. A
graph has either `mount.node` (one lumped conductor `mount` of the environment's
`mount.g_w_per_k`) or legs, never both (S4 on `mount.node`). With legs the
environment's `mount.g_w_per_k` is not used, on every environment that has a mount
(transfer and worksite alike; rule T5 says so). On an environment without a mount the
legs are left out. `q_mount` is the sum of the legs at each time; its mean and max are
those of the sum. The resolved file writes a leg with `b` = `mount.to` and
`"mount": true`.

## Joints

A bolted joint is written once and expanded when the graph loads:

```json
"fasteners": {"m4": {"material": "ss304", "mass_kg": 0.002, "tag": "ASSUMED"}},
"joints": [
  {"id": "kp", "fastener": "m4", "tag": "ASSUMED",
   "head": [parts], "thread": [parts], "contact": [parts], "poses": ["p"],
   "bolts": [{"at_m": [x, y, z], "a": "plate", "b": "port"}]}
]
```

- `id`, `fastener`, `head`, `thread` and `bolts` are required; `contact` and `poses`
  are optional. `head`, `thread` and `contact` are lists of conductor parts (in series,
  as in a conductor).
- Bolt n (1-based) of joint `J` becomes node `J_n` (label "J bolt n", the `group` of
  `a`, `at_m` of the bolt, one mass item of the fastener's material and mass), conductor
  `J_n_head` from `a` to `J_n` (`head` parts) and `J_n_thread` from `J_n` to `b`
  (`thread` parts).
- With `contact`: one conductor `J_contact_k` per distinct (a, b) pair of the bolts,
  in order of first use, with every part `count` times the number of bolts of that pair
  (that many contacts in parallel).
- `poses` of the joint is copied to every conductor it makes.
- `b` of a bolt may be `mount`: the thread and the contact are then mount legs.
- Generated ids must not equal a written id (J3). Rules J1 and J2 check the joint as
  written; the bolt nodes have no surfaces, so T4 reports the joint once.
- The resolved file and the solve see the generated nodes and conductors; `fmt` and
  `diff` see the joint as written.

## Control schemes

A control scheme chooses the power mode of every time step from the node temperatures.
A case selects it with `"control": "<id>"` (`../cases/README.md`). Added 2026-12-02: the
duty cycle is a result of the run, not an input (INPUTS 13.7).

`{"default": {"sunlit": mode, "eclipse": mode}, "rules": [...], tag, src, note}`

- `default` (required): the mode when no rule commands, by the sunlit flag.
- `rules` (optional; left out, the scheme follows its defaults): an ordered list of
  `{"id", "mode", "sense": [nodes], "limit", "trip_offset_k", "reset_offset_k", "when"}`.
  `limit` is one of `cold_survival_c`, `cold_operating_c`, `hot_operating_c`,
  `hot_survival_c`. `when` is `always` (the default when left out), `sunlit` or
  `eclipse`.

How a rule acts:

- A rule is a latch. A `hot_*` rule latches when ANY sensed node is at or above its trip
  temperature, `limit + trip_offset_k`, and releases when EVERY sensed node is at or
  below its reset temperature, `limit + reset_offset_k`. A `cold_*` rule is the mirror
  (at or below the trip, at or above the reset). Each sensed node uses its own value of
  the limit.
- `when` only gates whether a latched rule commands. The latch itself is updated at
  every step, also while `when` does not match.
- Rules are in priority order. The first latched rule whose `when` matches gives the
  mode; with none, the default of the sunlit flag holds.
- There is no rate limit on switching. The gap between trip and reset is the measure
  against chatter.
- The latches start cleared at the start of every solve. The solver decides once per
  time step, from the temperatures at the start of the step and the sunlit flag at the
  middle of the step; the power of the mode holds over the whole step.

Validation: S2 for unknown or missing keys; S3 for the scheme and rule ids (rule ids
unique within a scheme); S4 for a mode that is in no power row and is not `off`, a sensed
node that does not exist, and a sensed node without the rule's limit; S5 for an empty
`sense`, a node named twice in it, and the offset order (hot limit: `reset_offset_k`
below `trip_offset_k`; cold limit: above). A scheme needs a `tag` (S6).

In `baseline.json` the scheme `latch` (ASSUMED, first trial thresholds) images when
sunlit and idles in eclipse. Rule `vis_hot` senses `vis_camera` on `hot_operating_c`
(45 C) with trip -2 K and reset -5 K (43 C and 40 C) and commands `idle`. Rule `cold`
senses the two visible lens nodes, the SWIR lens and both cameras on `cold_survival_c`
with trip +2 K and reset +5 K, commands `cameras_on` and acts in eclipse only.

To try another scheme, add an entry to `controls` (for example a hot rule that commands
`off`) and select it in a case with `control`. `margins.csv` pools every `orbit` case of
a case file, so compare two schemes with one case file per scheme. The achieved duty is
in `summary.csv` (`../README.md`, "Outputs"); `diff` reports, per case, a changed
`control` and a `duty` that moved by 0.01 or more.

## Rules for an agent that edits a graph

1. A design change is a new graph file. Copy the parent to `graphs/<new name>.json`,
   set `name`, change `description`, and edit the copy. Do not edit `study.json` or an
   environment file for a design change. A change of what is solved is a case file
   (`cases/README.md`).
2. Change records, not results. Use `size_m`, bar parts, `count` and `masked_by`, so
   the tool does the arithmetic.
3. Give every new or changed value a `tag`, and a `src` or a `note` that says why.
4. After every edit: run `fmt`, then `check`. Fix every ERROR. For every WARN, fix it
   or say in the hand-over why it stands.
5. `run` the graph with a case file and read `margins.csv` of the run folder.
6. Hand over: the text diff of the file, the output of `diff` against the parent (with
   the case file), and the path of `view.html`.

| Edit | Steps |
|---|---|
| Resize a plate | change its surfaces; change `size_m` of its mass item; change bar parts that run through it; add or remove a face of a neighbour that became exposed or covered |
| Move or resize a part set into a face | change that part's surface; the hole follows through `masked_by` |
| Add a node | add it with `mass`, its exposed `surfaces`, `view_xy` and optional `limits`; add a `power` row if it dissipates; add at least one conductor |
| Delete a node | remove the node, its `power` row, every conductor that names it, its surface ids from every `masked_by`, and the node from the `sense` of every control rule |
| Change a link | edit the part that changed, or add or remove a conductor |
| Try a control scheme | add an entry to `controls`; name only modes of the `power` rows or `off`, and sensed nodes that have the rule's limit; select it with `control` in a case file of its own |
| Change the finish of a surface | change its `"finish": "<id>"`; add the finish to `finishes` if it is new |
| Try a backup finish | add a second finish record; change the `finish` of the surfaces it covers |
| Turn the payload on the facility | edit `placement.rotate` in a copy of the environment file |
| Change what the station blocks | edit `sky` in the environment file; check `sees` and the `sky` block of the resolved graph |
| Add a nearby object | add surfaces to an environment node |
