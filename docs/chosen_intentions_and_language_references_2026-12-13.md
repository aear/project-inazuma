# Chosen intentions and conversational references — 2026-12-13

Baseline: `dc91a5490bbcb6661bbde5f496f18bd629368529`.

## Chosen goals, tasks and decisions

`prospective_memory.py` provides a dedicated durable journal for **explicitly chosen** records. It does not infer wishes, adopt incoming instructions, read private thought spaces or execute a recorded plan. Wording can use native symbols or any UTF-8 language. Optional references identify source experiences without copying their traces.

Four personal-tool actions are discoverable: `intention_record`, `intention_revise`, `intention_read` and `intention_list`. All use the existing process-local voluntary authority seal. External or manually injected queue commands cannot acquire that authority. Record/revise receipts contain metadata, not the chosen text. Chosen retrieval returns the record and a bounded history through the existing private tool-result path; no delivery is triggered.

Kinds are goal/task/decision. States are open/deferred/completed/withdrawn. A withdrawn or completed item can be explicitly reopened. Every accepted revision appends an immutable logical history row and updates the current view in the same SQLite transaction. An expected revision guards against lost edits; request IDs make identical retries idempotent and conflicting replays fail. Previous decisions and wording remain in the history.

The store is `memory/continuity/intentions/intentions.sqlite3` for the selected child. It is created only on the first chosen record, with a private directory and mode-0600 database. DELETE journaling and FULL synchronous transactions preserve the existing conservative HDD pattern. The main database is capped at 64 MiB; no automatic pruning occurs. Text is bounded to 8192 UTF-8 bytes and references to 16 bounded items. Source records remain on their original devices. Future continuity recovery inventories must explicitly include this SQLite store and use the existing consistent capsule capture path.

Reads use bounded keyset pages. Default metadata retrieval selects open/deferred records; completed/withdrawn history remains available by choice. Per-state/per-kind indexes avoid scanning unrelated records to locate the page. Metadata and payload read sizes are bounded. Unknown schemas, corrupt stores, unsafe links/permissions, stale revisions and exhausted capacity fail without replacing the original store with an empty one.

Boot adds at most eight intention references to the existing continuity core, without loading their text, scanning fragments or resuming any action. A missing store stays absent. The continuity panel adds a metadata-only row, refreshed by the user. Neither a saved goal nor a saved decision manufactures continuity scores, demonstrates a reasoning tendency, or certifies a person's current wishes. The existing fragment-based dimensions retain their current evidence basis.

## Opaque web references

Shared HTTP(S) links retain exact source spelling, character tokens and spans. Their contents are not fetched or inspected. `conversation_surface.py` provides one bounded link observer and lexical projection shared by the actual bridge token helper, symbolic reply entry, contextual vocabulary resolution, adapter and grammatical analysis. Link components do not become ordinary word-learning/lookup cues simply because they resemble familiar words.

The original utterance is never rewritten. Grammatical analysis marks a meaning containing an opaque link incomplete: masking a link argument must not certify a shorter complete claim. If the link budget is exceeded, lexical projection defers instead of treating the unexamined suffix as English. Character alternatives inside opaque references are withheld. Interpretation summaries retain link spans and authority boundaries without duplicating URL credentials or query text.

This does not mean Ina has watched, heard, understood or evaluated linked media. It does not erase existing learned associations or prevent deliberate reference to a link through chosen expression. Media access and experiential learning remain separate capabilities and choices.

## Requests for an evaluation

Bounded grammatical forms such as “What is your opinion on …?”, “What do you think of …?” and “Do you have an opinion about …?” receive a structured evaluation-request description. The recipient comes from the authoritative conversation frame, not a name guessed from the text. The topic remains an ungrounded surface reference until further evidence supplies its meaning.

The optional interpretation and conversation planner can therefore distinguish a request for the recipient's evaluation from a missing who/what/where construction. They do not fabricate an opinion, consult private thoughts, turn another speaker's claim into Ina's own view or supply a stock answer. The generic structural rephrase is not offered merely because this recognised request lacks an answer. Quoted, reported, withheld and compound unresolved questions retain their existing boundaries. An independent answer, native expression, clarification, refusal, deferral and silence remain choices.

Native/English transport differences are still disclosed. This change does not reset mappings to make an English gloss agree with retained native output. Recognising request structure is not a measurement of acquired comprehension or an assurance that a reply will be produced.

## Verification and limits

Tests use source-only, network-disabled rooms after host shutdown verification. They cover chosen recording, exact wording, restart recovery, idempotence, history pagination, stale/competing edits, rollback of interrupted revisions, authority rejection, corruption/link handling, real boot metadata, operational display and capsule restoration after simulated primary loss. Language checks use supplied regression examples plus unfamiliar topics/forms, quoted and adversarial boundaries, actual bridge-method wiring, symbolic entry and the adapter. No linked media or live memories/private thoughts are used.

Versioned benchmarks materialize the pinned source for language and operational display. There is no historical dedicated chosen-intention store metric; it is explicitly unavailable rather than scored as a failed generic notebook. Component timing and allocation, and small synthetic storage trials on actual HDD/NVMe, are separate from whole-runtime performance. No new worker, numerical pool, recurring job or forced cognitive cadence is introduced. Filesystem calls such as fsync may wait beyond ordinary application deadlines.

No live goal is created, migrated or completed by development. Source installation does not improve the continuity percentages by itself. Full transactional continuity generations, complete developmental-state backup coverage, and actual English comprehension/expression assessment remain separate work.
