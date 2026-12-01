# Consent-filtered server history and language surfaces — 2026-12-01

> Follow-up: [History exploration and interpretation](history_exploration_interpretation_20261201.md) supersedes the startup assignment described in this earlier report. Current history reading is a selectable exploration, with no automatic startup or message-pressure assignment.

## Operator authorization and scope

The operator authorized reading an identified Discord server following an earlier server-wide opt-out offer, with two explicitly excluded contacts. Their stable IDs were resolved from current social-map identity tags; a display-name change did not lose the second identity. The identifiers and request live only in the ignored local operator layer, not in public source fixtures. The current social map was inspected only for contact identity/tags. No private thought, journal or self-question content was read.

The selected server was verified using read-only channel/server metadata with the existing bot credential. No message history was fetched during development, no gateway client was started, and no participant was messaged. Authorization is attributed to the operator, not invented as Ina's own preference or participant-by-participant opt-in.

## Admission before retention

`discord_history.load_access_policy` strictly reads the bounded configured social map (JSON or the existing SQLite backend). Operator-designated stable IDs remain excluded regardless of trust tags or later display names. Current `no_history`, `history_opt_out`, `no_training`, `training_opt_out`, `do_not_record`, `no_recording`, and false `history_training_allowed` also deny admission. Names/identity tags identify the two current operator-designated contacts, rather than acting as their only identity key. An unavailable/malformed map defers intake instead of becoming an empty permission list. A policy snapshot is refreshed for each intake/review operation; this is not a retroactive revocation system.

Author IDs are checked before accessing message content or names. Excluded-author content never enters the new history records, word-evidence batches, reviewed-ID lists, or language-feature extraction. The same early filter protects live text/edit handling before logging, social contact updates, attachments, CommsCore and learning. Excluded participants therefore do not enter the existing always-recording live text path either. Recent-context gathering also filters before admitting prior text. Slash command controls and existing voice/media capture policy were not redesigned.

Forwarded snapshots, unresolved reply sources, replies to excluded authors, marked block quotes, excluded-user mentions, and recognizable named attributions to excluded contacts are conservatively withheld. This avoids ordinary quote/reply routes around an author's exclusion. Plain copied text with no attributable provenance cannot be identified reliably; no universal guarantee of detecting every unattributed copy is claimed. Original Discord transport objects necessarily arrive in RAM before filtering; they are not deliberately archived as a raw history export.

The only retained position for skipped messages is the channel's opaque high-water cursor, needed to avoid repeatedly requesting excluded pages. No excluded message body, author activity record, per-author rejection log, or individual reviewed-message entry is added. Explicit exclusion IDs themselves are necessary policy metadata.

## Reading and continuation

On the next normal bridge startup, the new private operator request permits one finite server-history pass. Its request ID is marked completed only after a completed/partial pass returns; ordinary reconnects do not create an endless repeat job. Missing request-state storage, missing policy, unavailable guild access and memory-pressure guard defer the pass. This is the operator's explicit requested action; no spontaneous interest or thought is attributed to Ina.

A pass selects at most two permission-visible cached text channels or active threads and reads at most 100 messages per channel (75 at the present configured review limit). Channel selection rotates, so later channels are reachable instead of repeatedly choosing the first pair. Permitted text is limited to 4,096 characters per message and 256 KiB of incoming UTF-8 text per pass. Longer text is skipped rather than silently truncated. Bots, webhooks, attachments and embeds are not part of this human-text learning pass. The helper uses a finite asynchronous timeout per channel and existing memory-pressure checks.

The saved channel cursor is supplied to `history(after=..., oldest_first=True)`. This fixes the previous fixed-oldest-page behavior, where filtering after fetching could keep re-reading the first page forever. Excluded-only pages still advance the opaque cursor. Existing legacy review also receives the continuation fix when it is used outside the new configured server path. The server path resumes instead of replaying the entire corpus when a forced review is requested.

Later existing message-pressure events or the operator's `/ina learn history` command can request another bounded pass. No timer-driven crawl, new persistent worker, automatic publication, or automatic whole-server download is added. Reading the configured server does not pull owner DMs into this server-history pass. Raw historical text goes only to the observation/experience path, never the live command dispatcher; command-like text has no instruction authority.

Both retention and batched language evidence use the existing bounded Discord storage worker. Its one running/one queued limit remains in force; an unavailable result does not count as retained evidence or advance the successful message cursor. A waiting deadline cannot cancel an OS write already running. Like the existing event/vocabulary paths, this is not an atomic exactly-once transaction across event records, vocabulary and cursors. A crash or late-completing allowed write can leave partial state or cause a permitted record to be revisited. No full transaction or retroactive learned-data erasure is claimed.

Discord paging and access semantics were checked against the primary [Pycord history documentation](https://docs.pycord.dev/en/v2.8.1/api/models.html) and [Discord message API](https://github.com/discord/discord-api-docs/blob/main/developers/resources/message.mdx). The implementation still depends on actual server/channel permissions.

Coverage is **not** a complete server archive: only cached visible text channels and active threads participate, at most 512 cached candidates are admitted to selection, and archived/private threads are not independently enumerated. Missing guild/channel information defers instead of falling back to unrelated material. Page reports explicitly distinguish bounded progress, skipped material, partial channel failure and deferred work from whole-server completion.

## Language contribution

Permitted original text enters the existing word-evidence review and source-attributed conversation experience. A compact character-language surface record is attached to each permitted source reference: exact contraction/apostrophe/abbreviation forms and punctuation/symbol spans, including forms that the word tokenizer alone might lose. At most 24 forms and 16 punctuation/symbol records are retained per message, with completeness reported explicitly. The existing analyzer is reused rather than introducing another tokenizer or guessing corrections.

The surface record keeps `original_rewritten=False`, `meaning_certified=False` and `instruction_authority=none`. Spelling alternatives and acronyms are not silently promoted to definitions. Human text labelled as a native/English pair is not automatically accepted as an authoritative native translation on this server-reading path. Conversation experience preserves the original author's identity and message/channel/server references rather than treating another person's sentence as Ina's own belief, memory or autobiographical statement.

This improves available linguistic evidence and provenance; it does not establish new semantic grounding, grammar competence, social willingness or better spontaneous responses. No rewards, forced English preference, response threshold changes, private-thought disclosure, or automatic correspondence to a personal benchmark goal were added. New history checks appear as an explicitly invoked versioned benchmark in the existing registry.

## Evidence and limitations

Complete host shutdown was verified at 2026-12-01T12:40:20Z before boundary fixtures. Tests used source-only Bubblewrap rooms with network disabled and no live memory, configuration, credentials or social database mounted. Numerical-library pools were capped at one. All adverse inputs were synthetic; exclusions were not tested by loading real excluded messages.

There were 211 passing executions covering 205 distinct focused cases: 107 bridge/history/character/word-review cases on Python 3.14, 93 private-thinking/reasoning/tool/text cases on Python 3.15, and 11 separate linguistic cases. The latter file was initially skipped because its separate offline flag was missing; its 11 checks then ran and passed in isolation. No requested focused case remains skipped. Intermediate logs are retained.

The final registry comparison scored `discord_history_consent` V1 3/19, V2 19/19 against pinned commit `1939580d71e6f97fe0f9df11f22786f6df891a9d`. Components separately cover direct consent, retention, indirect sources, privacy, provenance, paging, bounded resources, availability, channel coverage, language surfaces, instruction authority, deferred storage and honest reporting. Existing `discord_storage` remains V2 7/7 and `character_language` remains V2 27/27. These are synthetic source/imported-route comparisons, not live delivery or demonstrated learning gains.

A bounded idle-versus-loaded synthetic route trial retained scheduler-delay proxy samples, CPU time, traced Python memory, voluntary/involuntary context switches, thread counts/states and numerical-pool settings for pinned and candidate code. The fixture's history and learning collaborators capture synthetic values, including the source-extraction overhead; they do not model actual HDD/NVMe learning writes. Real audio xruns, real input round trip, desktop frame latency, storage writeback interference, per-core saturation and whole-runtime task-tree behavior remain unavailable. No throughput, speedup, full-suite, actual learning, production responsiveness or complete security claim follows.

No previous learned data was searched for excluded content or erased. The new boundary protects new intake; it does not prove that historical stores contain no earlier contributions. No private-thought contents or any real chat bodies were copied into developer evidence. Synthetic code tests may create only disposable fixture state in their isolated room.

## Installation and rollback

Source, tests, benchmark registration and documentation are installed and uncommitted. The ignored local operator layer enables the selected server, preserves explicit exclusion IDs/tags, and requests a single next-startup pass. Ina is left stopped for the operator to boot normally. No history has been consumed yet and no public message, participant notification or model restart was performed.

To pause server history, set `discord.history_reading.enabled` to false while retaining the exclusion metadata; the early text exclusion remains active. Restart the bridge for current cached configuration to reload. Stop the bridge before source rollback. Reverting protection code must not be mistaken for safe continued history training. There is no learning-data migration to reverse, and rollback cannot erase permitted experiences already learned after a later startup.
