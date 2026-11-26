# Continuity witnesses and conversational repair — 2026-11-26

## Scope

Changes address continuity bookkeeping/reliability and the repeated generic clarification shown in the owner's supplied live examples. No private thought space, journal, self-question payload, live memory fragment, interest or emotional state was read. The exact self-question was not inspected or marked resolved. Clarification or mirroring in the supplied logs does not establish agreement, preferences or readiness for an upgrade/shutdown. The owner separately authorized this development work and shutdown.

Baseline: a619aef843560ad253d5d2ae31eb76aaacbed8fa. No live memory migration, index maintenance, metadata rebuild, store conversion or source-file movement was performed. Runtime code remains responsible for its normal chosen work after startup; no extra work was queued for Ina.

## Continuity changes

Recall intake now applies its 64-observation ceiling before consuming the candidate iterable, including non-mapping observations. Tags, cue text and summaries use bounded previews. Hitting the ceiling means the limit was reached, not proof that further candidates existed.

Witness keys distinguish source namespace, local ID and reference path. Shared content is not witness identity. Equal-content boot anchors remain separate when their identities/paths differ, while the existing anchor ceiling remains. The synthetic old core could list a dimension anchor with no corresponding exported payload after hash deduplication; the new core retained both referenced anchors.

Exact duplicate observations do not add relationship support. Different metadata variants for the same claimed witness stay unresolved and are withheld from selection rather than treated as extra independent votes. Source payloads are unchanged. Aliases with the same explicit backing path and ID are retained separately in the ledger but contribute/select at most once. Distinct namespace/reference keys are not source authentication or proof of independent origin; reporting explicitly leaves independence unverified. Relationship scores remain heuristics.

Zero source confidence remains zero. Nonfinite numeric confidence is treated as unavailable/default evidence rather than maximal confidence. The relationship ledger is read within an 8 MiB budget and must have the expected object/container shapes. Unreadable, invalid or oversized ledgers defer updates instead of bootstrapping an empty replacement. An unavailable ledger symlink target is preserved. The metadata-only preflight found the actual ledger well below that ceiling; its payload was not read.

Existing legacy ledger entries and link fields remain readable. New namespace fields are populated by ordinary future recalls, with the existing bounded retention policy; there is no bulk migration. Original modality stores, cadence, learning weights, authority and continuation budgets are unchanged. This is not a transactional multi-file boot snapshot, cross-process lost-update solution, forensic integrity proof or measurement of subjective identity continuity.

## Language changes

Question repair receives only the public input's mapping diagnostics and bounded public conversation scene. When an unmapped or unconfirmed term actually occurs in the input, it can ask what that term means, preserving its source spelling. It does not label an arbitrary word as confusing. Unsupported structure, missing conversational evidence and proposals for changes remain distinct cases.

A follow-up asking which word was meant can distinguish an earlier generic clarification from an identified lexical gap. The helper uses the selected English line of recent own outward replies, including the normal English/Native transport wrapper. Same-speaker association uses backend IDs; display names alone do not establish it. Seeded backend context now retains an available author ID while remaining seeded context, not asserted memory evidence.

Two recent automatic repair opportunities bound this fallback. It progresses from a form request to a limitation statement, or a word-specific example request, and withholds further repeated repair offers. This is a public interaction guard, not a measure of willingness or a private-thought monitor. A supported answer, a later ordinary own reply, bounded-scene eviction/expiry, or other independent expression remains available under existing behavior. Other speakers and quoted external requests do not consume the current speaker's opportunities.

A proposed change may receive “What change are you proposing?” Its diagnostic explicitly does not grant authority or infer willingness. It never invokes a tool, changes a setting, or certifies agreement/readiness. Explicit silence, native expression, mirroring, language restrictions, typing-urge gate and response/silence thresholds remain unchanged. New repair text is selected through the existing chooser, not sent automatically.

These changes do not supply autobiographical reading/activity answers, infer that shader work was enjoyable, or identify private motives. Such answers still require suitable evidence that Ina chooses to share. Automatic mirroring of ordinary statements and the existing native/emotion/sound annotation format are not redesigned here.

## Evidence

Complete host shutdown was verified and recorded before tests. Boundary fixtures used source-only Bubblewrap rooms with network disabled, no live memory/configuration/credentials mounted, and numerical pools capped at one worker. Source examination and user-supplied examples were used instead of private histories.

There were 193 passing test executions covering 181 distinct focused cases: 64 core checks on Python 3.15, 85 bridge-route checks on supported Python 3.14, and 44 privacy/linguistic/reporting regression checks. Some public-repair cases overlap across environments. All final checks passed with no skips. Existing private-thinking checks all passed; no live private thoughts were used as test inputs.

Registered pinned comparisons: continuity_witness_reliability V1 3/14, V2 14/14; conversation_repair_specificity V1 6/13, V2 13/13. Components separate resource bounds, source preservation, claimed identity, repetition, confidence, uncertainty, persistence, boot anchors, lexical repair, public dialogue, pragmatics, agency and source-backed answers. Supplied live utterances are regression examples, not held-out evidence. Synthetic alternatives exercise transfer, role and boundary behavior separately. These results do not establish live comprehension, learning, human quality, actual adoption or consent.

Disposable fixtures were measured on the actual HDD (Btrfs) and NVMe (XFS), outside live memory stores and mounted into isolation as the only writable drive fixtures. Both versions preserved all synthetic source-file hashes and selected all six offered memory types. In the final small trial, HDD recall latency was approximately 2.14 ms old / 2.71 ms new; NVMe was 3.61 ms / 3.23 ms. Coordination data grew by roughly 2.2 KiB, and the two-anchor core by 222 bytes, while reference integrity improved. Peak traced Python allocation stayed around 294–298 KiB. One small sample per version/store is not a throughput, responsiveness or speedup claim. Diversity/skew counters describe candidate views, not epistemic independence or psychological bias.

No new persistent background worker or pool was added. Actual audio xruns, desktop/input/frame latency, whole-runtime load, power-loss durability, corruption recovery, complete security assurance and live Discord delivery were not measured. Existing atomic-write/filesystem policy was used; no physical flush guarantee is inferred. All measurement fixtures are disposable and removed after retaining evidence.

## Activation and rollback

The changes are installed and uncommitted for the next normal startup. Ina remains stopped. No real message, voice join, automatic reboot or live hot patch was attempted. Rollback is the reviewed source patch; no live data or index migration must be reversed. Existing genuine sources remain authoritative; the new code does not repair previously lost metadata retroactively or declare her self-question solved.
