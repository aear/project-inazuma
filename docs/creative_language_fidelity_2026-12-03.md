# Drawing, world geometry and conversational delivery — 2026-12-03

These are optional tools and rendering/delivery corrections, not evidence of a new learned preference, comprehension level or artistic ability. The supplied clarification and a literal gloss containing “gnu” do not establish a request, refusal, readiness for shutdown or endorsement. Sakura explicitly requested this development work.

## Drawing

`paint_fidelity.py` provides local antialiased stroke coverage, round caps/joins, source-over translucent pigment and proportional transparent erasing. The existing canvas, undo, saves and immutable creative version ledger remain in use. Cubic curves retain four editable controls in the existing mark record and published canvas state. The paint API advertises `curve` and an example; no subject, exercise, reward, publication or creative explanation is imposed.

The existing `paint_command_queue` accepts e.g.:

```json
{"action":"curve","control_points":[[0.1,0.5],[0.25,0.1],[0.75,0.9],[0.9,0.5]],"tolerance":0.5,"brush_size":5,"color":"#2368a0"}
```

Coordinates default to normalized 0..1; tolerance is in canvas pixels. Four controls are required. Flattening uses adaptive de Casteljau subdivision, tolerance 0.05..4 px and at most 257 points; reversing collinear and collapsed-chord curves retain their geometry. Ordinary strokes admit at most 4096 finite points. Raster work is limited to the existing 900×600 RGBA canvas, brush width 1..72, and a local coverage-mask budget. Default coverage uses 2× samples per axis. No new thread, background learner or timer was added.

A soft 25 ms queue budget yields **between complete commands** and preserves remaining commands in order, subject also to the existing maximum 12 commands/tick and 250 ms cadence. It cannot interrupt one expensive stroke. A maximum-path real Tk fixture measured about 65 ms command/queued-callback delay against about 34 ms for the pinned implementation; idle callback dispatch was about 0.05 ms. These are disposable canvas observations, not host input latency. This is an explicit quality/latency tradeoff.

Real Pillow pixels were compared with an independent distance-to-segment coverage reference. Mean alpha error over the fixed 128×96 fixture fell from 4.287 to 0.888 units (0..255 scale). A stronger 4× candidate achieved 0.786, but maximum-path raster median cost was about 98 ms versus 46 ms at 2×; 4× is not the default. Short 2× strokes and curves were about 0.29/0.44 ms in that raster-only fixture. Maximum observed process RSS for that fixture was about 51 MiB; it is not an allocation delta or Ina's runtime footprint.

## Virtual-world fidelity

`geometry_utils.py` corrects the cube's inward-facing bottom triangles. The original sphere winding was independently verified correct and is retained: an initially proposed sphere reversal failed the normal/topology comparison and was discarded before installation.

Sphere/cylinder caches now respect their detail parameters, with at most four cached variants per primitive and finite input bounds. Previously the first request won regardless of later detail requests. Normals, closed oriented edges, bounds and radius are checked independently of visual rendering. Default cube/sphere/cylinder triangle budgets remain 12/352/64.

`HouseViewer` offers `render_detail="legacy"` (default) or `"balanced"`; `INA_WORLD_DETAIL=balanced` is an explicit next-launch alternative for launchers that inherit the environment. Balanced uses sphere 32 segments ×24 rings (1472 faces) and cylinder 32 segments (128 faces), across furniture and avatars. It is not automatically enabled. Changing density does not alter physical dimensions, saved world plans or collision geometry.

Synthetic primitives were actually rendered and visually inspected using private Xvfb, Qt and software Mesa/llvmpipe, with one software-render worker. The cube repair was visible; balanced showed denser curved surfaces. Fixed-scene framebuffer medians were roughly 1–2 ms in the final run. These are neither production GPU FPS nor whole-world frame-latency measurements. The first fixture failed because separate unshared Qt contexts invalidated cached shader programs; shared-context rendering and orderly teardown passed. No production renderer workaround was added.

## Language and conversation

Own multilayer replies can lose newlines when admitted to the bounded conversation scene. The repair limiter now recognises selected English in either English-first or native-first transport, including flattened records. It counts a canonical/replayed Discord question by its stable backend identity, so replay copies do not spend extra repair opportunities. Existing participant boundaries and two-opportunity repair limit remain. This addresses one reproducible path behind repeated clarification; it does not establish the complete cause of Ina's live behaviour.

After English wording is selected, its optional symbolic rendering now requests explicit/contextual lexical links, preserves word occurrences and records their original token indices. It does not substitute embedding-neighbour words, update/save embeddings or seed self-questions for unmapped words in that selected wording. Ordinary inbound symbolic selection keeps its existing embedding fallback and learning routes.

A retained literal gloss is compared with the selected English as an ordered word sequence, preserving repetitions and distinguishing acronyms such as GNU from gnu. Divergence is visibly labelled `[retained mappings; differs from selected English]`; the stored mapping is not rewritten. Missing tokens cannot shift a pronoun onto a neighbouring word. Lexical correspondence is explicitly not semantic fidelity or preference/intent certification. Selected English survives incomplete mappings; native-only, clarification, abstention and silence protections remain.

This work improves delivery reliability and honesty. It does not supply answers about fun, invent experiences from server history, teach factual preferences, force replies, inspect thoughts or record creative rationale.

## Validation and versioned comparisons

Baseline: `8592c90ce5f46c1180975477250223af7eef2bc2`. New benchmark registry entries retain pinned V1 source and candidate V2:

| Profile | V1 | V2 | What is observed |
|---|---:|---:|---|
| `conversation_delivery_fidelity` | 5/17 | 17/17 | transport repair, replay identities, literal mismatch, occurrence alignment and protected choices |
| `drawing_fidelity` | 4/12 | 12/12 | actual pixels, independent coverage/curve geometry, eraser, work rejection and queue yielding |
| `world_geometry_fidelity` | 8/14 | 14/14 | winding, topology, dimensions, cache requests and bounded detail choice |

These are separate fixture profiles, not a global capability score. New affordances absent from V1 are reported as unavailable contracts in that comparison. The comparison modules require `INA_OFFLINE_CREATIVE_LANGUAGE_TESTS=1`; run only during verified shutdown in an isolated source copy. The registry supports its existing `benchmark_module(name)` interface.

Focused native-runner checks passed on core Python 3.15 (122 entries, including a wrapper executing the existing paint unittest suite) and bridge Python 3.14 (118 entries). Three old bridge assertions initially failed because they expected mismatched gloss lines without the new qualifier; their expectations were updated while the English/literal preservation checks remain. Real scene replay, actual symbol-decoder function execution, partial-word alignment, independent polynomial curve sampling, source-over blending, immutable creative versions and surrounding conversation/world tests pass. No tests were run against Ina's learned or private data.

All checks used tracked source copies, synthetic fixtures, a read-only dependency environment, private temporary state, and a disabled network. No Discord client connected, no messages were sent, and no model was booted. No live thoughts/journals, learned vocabulary, original artwork or saved world plans were opened or migrated. Source is left uncommitted and Ina remains stopped.

## Limits and rollback

Full live Discord behaviour, Ina's actual comprehension/artistic choices, production GPU/whole-world frame time, real audio xruns, host input round trips, desktop frame latency, writeback pressure and per-core saturation remain unverified. No background performance gain is claimed. Further improvements should use voluntary interaction and separately attributed observations, without interpreting private thoughts.

The workspace research folder retains the pinned source hashes, patch, individual results, synthetic images, resource observations, installation readback hashes and a guarded rollback script. Rollback checks installed hashes first and refuses to overwrite subsequent changes. Restarting Ina is left to Sakura.
