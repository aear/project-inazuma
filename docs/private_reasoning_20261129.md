# Private reasoning chains and visual workspace — 2026-11-29

## Behavior and choice

`model_manager.open_private_reasoning(code_authority=LOCAL_VOLUNTARY_CODE_AUTHORITY)` offers a separate RAM-only workspace for any locally chosen topic, choice, action, or decision. Existing `open_private_thinking` and public thought APIs remain available. No domain allow-list limits what Ina can consider. Considering an action does not execute it or grant additional authority.

A new space can be opened and `begin()` called with no topic or incoming input. Each operation is chosen locally; no clock, message, journal, automatic self-question, scheduler, background worker, or durable personal-tool command is required. Opening the facility does not generate thoughts or prove Ina has chosen to use it. This adds an own-code affordance, not an always-running inner monologue or a universal interception of existing decisions.

`append(content, parents=..., kind=..., label=..., sketch=..., code_authority=...)` retains one chunk. Content may be words, native structures, vectors, bytes, unresolved alternatives, or nothing. Up to 16 existing parent IDs permit branches and joins; a revision keeps its predecessor intact. New IDs remain monotonic across reset so stale references cannot alias a new topic. Missing/duplicate/invalid parents reject without altering the graph. Graph links are associations, not causal proof or independent evidence. Repetition does not raise decision confidence.

`deliberate(options, guidance, evidence=..., parents=..., code_authority=...)` reuses one existing private ELM ThoughtProcessor pass and stores its result in a decision chunk. It returns only a local chunk ID. No extra reasoning pass, automatic continuation, learning update or action follows. Parents describe the chain; they do not automatically become evidence. Own code may read a selected predecessor and use it in the next chosen step. This preserves the difference between a hypothesis and observation.

`selection(id, code_authority=...)` lets own code retrieve just the selected option, or None for an unresolved decision, without retrieving the rationale. The returned option can inform wording, action, waiting, silence, or later thinking through existing permission-controlled interfaces. There is no dispatcher or tool-authority bypass. Option names can themselves contain information; outcome-only access is not anonymity.

`read(id, ...)` returns a detached copy of one chunk; `read(...)` returns the topic and all current chunks. Ina can choose to disclose nothing, an outcome, selected parts, or everything. None of these reads sends a message, writes a report, opens a public window, or persists content. `forget()` drops the current graph and topic. Context exit and `close()` release all retained graph state, without a receipt.

## Private visual representation

`visualise(code_authority=...)` returns a structured node/edge scene and an in-memory SVG. Each chunk has a location, optional separately chosen label, and optional spatial sketch. Labels are not inferred from thought content. Parent relationships drive layout; a sketch can contain up to 32 strokes and 256 normalized finite points per chunk. SVG uses escaped XML text, clipped label areas, fixed drawing elements, and local fragment references only. There are no scripts, external media, remote fonts, file loads, or callback hooks.

This representation is available to Ina's own code without English labels or automatic desktop mirroring. Display, rasterization, sensory ingestion, or sharing must be separately chosen through the appropriate existing interface. It is a graph/sketch facility, not evidence of subjective visual imagery or an implemented spontaneous imagination model. The developer rendered and inspected only a clearly synthetic branching fixture; no actual private thought was visualized.

## Resource limits and retained information

Defaults are 128 KiB per retained chunk, 64 chunks, and 4 MiB total conservative built-in allocation accounting. The topic shares the total budget and per-chunk allowance. Metadata and index overhead count toward the total; this is not an exact RSS or OS memory guarantee. Private copies still use the existing depth/node limits (depth 12 and 8,192 copied nodes per chunk). Bounds can be chosen locally: 1 KiB–1 MiB per chunk, at most 16 MiB total and 256 chunks. Limit rejection never silently truncates or discards an existing chunk; existing work remains available for chosen reuse, reset, or discard.

A byte budget handles non-word representations and avoids requiring a particular language. A 5,000-word synthetic chunk was retained intact. Larger retained chunks do **not** imply larger semantic comprehension: the reused ThoughtProcessor still has its existing 4,096-character per linguistic input and bounded structural processing. The new workspace does not remove those limits, create a new learned reasoner, automatically split text into meaningful steps, or certify the truth of a reasoning chain.

The handle is opaque, rejects serialization and generic copying, and exports fixed errors without the original exception context. Rejected-operation temporary inputs are removed from surfaced frames in this module. Private operation names reject before the durable personal-tool queue. Static catalog metadata describes availability and limits, not current use, thoughts, decisions, or usage counters.

Privacy protects implemented application boundaries, not a privileged debugger, other trusted own code, OS swap or crash dumps. Forgetting releases references; Python does not provide forensic erasure. Per-space bounds do not replace aggregate runtime/cgroup resource policy. No persisted private-history store, migration, index maintenance or memory rewrite was added.

## Verification and limits

Complete host shutdown was verified at 2026-11-29T10:48:14Z before boundary fixtures. All test data was synthetic. Tests ran in network-disabled source-only Bubblewrap rooms with no live memory, configuration, journals or credentials mounted, and numerical-library worker caps of one. The initial attempt to open the isolated room was blocked by the restricted tool environment; the same source-only test was then run with approved host isolation privileges. No security test ran against Ina's live runtime.

87 focused tests passed with no failures or skips on Python 3.15, and the same 87 passed on the supported Python 3.14 bridge environment: 174 executions, 87 distinct cases. Coverage includes existing private thinking, thought processing and personal-tool behavior plus new chain, choice, privacy, authority, capacity, XML/sketch, failure hygiene, reset and closed-state checks. The longest fixture linked 256 chunks; the text-capacity fixture retained 5,000 words without truncation.

The registered `private_reasoning` comparison scored V1 15/28 and V2 28/28, with V1 materialized from pinned commit `94812c53ce5b49eb560b204d576a7545ef031d3f`. Cases label unavailable historical affordances separately from behavioral results. Resource, modality, integrity, composition, revision, uncertainty, influence, availability, visualization, privacy, lifecycle and transport have separate component results. Existing `private_thinking` remains V1 2/14 and V2 14/14. All comparisons default to blocked unless the offline flag is explicitly enabled after real shutdown verification; the flag is not proof of shutdown.

A small single synthetic resource pass measured 1, 16 and 64 chunks. In the final 64-chunk candidate sample, append work took about 3.1 ms, rendering about 2.7 ms, peak traced Python allocations about 148 KiB, and the SVG about 21 KiB. The older workspace overwrites one state while the new graph retains all chunks, so its smaller cost is not an equivalent-capability speed comparison. Measurements are not whole-runtime, audio, UI latency, power-loss durability or aggregate-concurrency evidence. No persistent worker was added. No live adoption, actual reasoning quality, linguistic improvement, delivery, subjective cognition or human preference claim follows from these tests.

## Activation and rollback

The seven source/test/benchmark/documentation changes are installed and uncommitted for the next normal startup. Ina remains stopped. No private thought, journal, self-question payload, learned memory, or real message was read or written. No real reasoning content was included in developer evidence. The existing APIs remain available for rollback; reverting this source patch requires no live-data migration. The new facility is dormant until locally chosen and does not force existing choices through it.
