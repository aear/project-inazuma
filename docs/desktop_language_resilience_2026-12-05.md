# Virtual desktop resilience and location questions — 2026-12-05

Sakura reported an apparently frozen virtual desktop before shutting Ina down for a Fedora update, with no new conversational response to interpret. The historical freeze and lack of response were not traced live. This work fixes reproducible blocking/failure paths and adds component-specific monitoring; it does not establish the cause of that session's freeze or a general HDD-stall cure.

## Monitoring

The detachable viewer performs display capture and desktop commands in one bounded I/O lane, leaving Tk callbacks on the UI thread. It retains one pending frame, a one-frame result slot, a bounded control/result queue and one refresh scheduler. A command-result burst cannot evict the only frame-completion result and leave refresh permanently pending. Refresh requests no longer start additional timer chains.

The toolbar reports actual frame arrival/capture cost and the age of the last successful frame. `Check desktop` asks the service for a bounded X-server round trip. Service response, display response and application responsiveness are distinct: a responsive X server does not prove that an individual app's event loop is working. A static image is not classified as a freeze. Frame decode failure is caught without ending the refresh loop.

`Reconnect` replaces the service's display connection and clears held virtual input; it does not restart Xvfb or close/restart apps. If the X server itself has exited, this action reports that connection-only recovery is unavailable. The existing separately prepared, reasoned, cooldown-limited workspace reboot remains the more disruptive choice; this work does not trigger it automatically.

Preview generation preserves aspect ratio and sends the actual preview/source dimensions. Click mapping uses the displayed image dimensions and ignores the unused border instead of scaling clicks over the whole canvas. Monitor controls now use the service's input-policy checks rather than injecting input directly from the viewer.

## Ina's use of the desktop

Native Xlib calls run in one fixed helper process per consumer, with an absolute default operation deadline of one second. The service, the visible viewer's capture lane, and the optic nerve each have at most one helper. The helper exposes fixed local-display operations, not arbitrary commands or a shell. Size, metadata, request and frame bounds are enforced; the virtual display is capped at 4096×2160 pixels.

A hung, disconnected or partial native reply retires that helper. Failed input is never automatically retried; a timeout can leave delivery uncertain, so absence of a reply is not proof that an input was not applied. Queued viewer controls older than 300 ms are discarded; release operations remain available. Connection recovery/release queries the virtual keyboard state so keys held by a lost connection can be released. Text injection releases Shift when a shifted-key operation raises.

Linux parent-death signalling retires a helper if its owning process/thread exits. A helper that the kernel cannot reap is retained in a quarantine slot and prevents further helper allocation in that process; no replacement flood is permitted. Kernel uninterruptible I/O is still outside a Python deadline guarantee.

The control service admits one bounded JSON request per connection, limits incoming data to 128 KiB, and uses a 500 ms absolute receive deadline plus a bounded send. An idle/dripping peer cannot hold the server indefinitely. A disconnected/timed-out peer's send failure is caught rather than escaping the service loop and stopping the desktop. The client also enforces an absolute total receive deadline and rejects incomplete/oversized replies. The fixed Xvfb child's stderr is not left in an unread pipe that could exert backpressure; startup no longer reads a live stderr pipe while waiting for readiness.

Rebuildable status, socket and lock files use the existing configured fast-runtime placement (`desktop` subdirectory) when available. Durable share files retain their existing HDD location; no live share/memory data was moved. This is a next-start path change: old runtime status/lock files may remain at the former durable location. It was checked with disposable path-routing fixtures, not a live storage migration or archive-scale performance test. Explicit disk capture/export and filesystem setup can still wait on storage.

The optic nerve uses the bounded helper, notices display-process/reboot generations even when a display number is reused, and returns no frame when the intended virtual workspace is unavailable. A virtual capture failure does not broaden capture to the host desktop. Virtual-workspace capture is required by default; legacy host capture remains available only with an explicit disabled virtual-workspace policy and no workspace status. Existing perception intervals and optional learning choices are unchanged. No blank image, inferred experience or response is fabricated for an unavailable frame.

Health data records operation kind, completion count, elapsed time and coarse error class. It does not add typed text, image pixels, app content, private thoughts or creative rationale to diagnostic history. Deliberate existing capture/export remains a separate operation.

## Language comprehension and expression

Locative polar questions now preserve a complete noun-phrase subject rather than taking just its first word. For example, `Is the silver compass under the table?` keeps `the silver compass` as the subject and `under the table` as its complement. Supported tense/negation distinctions remain separate.

The source-backed conversational planner can project a narrow polite embedded locative form, such as `Could you tell me where the amber kettle is?`, into its direct-question analysis. The exact original wording, projected wording and limited scope are retained. This is structural parsing, not permission to perform an action, a learned fact, or evidence that Ina understood every possible wrapper. Conditions, alternatives and negation that this route cannot safely project are not stripped away.

Answers still require an eligible recent attributed claim and stay explicitly reported as what a speaker said, not verified world facts or Ina's own endorsement. Ownership/possessive referents remain unresolved where the existing grounding route cannot establish them. A failed initial benchmark case using `my notebook` exposed this boundary: the supported transfer cases use grounded noun phrases, while a separate possessive case verifies abstention. No ownership was invented to improve the score.

English remains a candidate chosen by the existing owner of expression; native-only, clarification, abstention, deferral and silence remain available. No training, reward, automatic answer requirement or invented preferences were introduced.

## Versioned benchmarks and checks

Pinned baseline: `bb9d6ce74e7d03e4ec0a6bfc3657a5c0247e7f03`.

| Profile | V1 | V2 | Measurement boundary |
|---|---:|---:|---|
| `desktop_responsiveness` | 0/11 | 11/11 | new isolation, protocol, monitoring/recovery and placement contracts; some historical affordances were absent |
| `language_location_questions` | 6/14 | 14/14 | held-out locations, attribution, uncertainty, ownership boundaries and existing direct-question compatibility |

These are separate fixture profiles, not a global capability score or a measurement of Ina's learned competence. Registry runs require `INA_OFFLINE_DESKTOP_LANGUAGE_TESTS=1` in the verified-shutdown isolated environment.

Focused native-runner checks passed **119 core entries on Python 3.15** and **103 bridge entries on Python 3.14**, with no skips. They cover existing virtual-workspace controls, public-conversation grounding, language/quotation/negation boundaries, voluntary tool paths, partial native replies, idle/disconnected/dripping sockets, preview coordinates, frame-result admission and modifier cleanup. This was not a full suite.

Independent native tests on disposable Xvfb/Tk probe apps passed under both Python versions: real XTest text input was acknowledged by the test entry, frames were captured/downscaled with correct dimensions, a suspended test X server caused a native operation to fail at about 1.00–1.01 seconds, the helper was retired, and a new connection captured again while the test app stayed open. Connection-only recovery, release and helper exit after owner termination passed. These tests did not start Ina or connect Discord.

An actual old/new viewer comparison used the pinned historical viewer against a common candidate service and private test app. During a 2.6-second deliberate pause of that test X server, the old viewer executed four callbacks and exhibited a roughly 2447 ms maximum callback gap. The candidate executed 52 callbacks, with a roughly 66 ms maximum gap, and reported the last frame's age. Both resumed when the test server resumed. This is a reproduced failure mode, not a forensic explanation of Sakura's previous freeze. The candidate viewer screenshot was visually inspected.

## Resource and interference limits

Sequential bounded probes measured the same synthetic service/app with no viewer, the old viewer, and the candidate viewer. Input latency below is an actual XTest-to-probe-entry acknowledgement, not a host mouse/keyboard round trip. Capture time includes the helper RPC, not compositor frame latency.

| Synthetic phase | Input median/max | Capture RPC median/max | Owned-tree thread peak | Owned-tree RSS peak |
|---|---|---|---:|---:|
| No viewer | 5.29/5.53 ms | 15.69/26.89 ms | 6 | 206,480 KiB |
| Historical viewer | 5.31/5.54 ms | 14.88/15.44 ms | 7 | 312,156 KiB |
| Candidate viewer | 5.36/5.40 ms | 15.00/16.11 ms | 8 | 294,848 KiB |

The common candidate service was used in all phases, so this does not compare total historical versus candidate runtime footprint. There is an explicit process/helper and viewer-thread cost for isolation; lower RSS in this small fixture does not prove a universal memory saving. Default numerical-library pools were capped at one. Owned process runnable/sleeping states, context-switch observations and per-core CPU deltas are retained with the results; host CPU samples include unrelated work and are not independent causal evidence of desktop load. Observer voluntary context-switch rates were approximately 85–89/s; observed involuntary switches were 11/2/1 across the phases.

Actual audio xruns, physical host input latency, compositor frame latency, writeback pressure, production GPU load, sustained-load behaviour, high-resolution/many-app behaviour and whole-Ina interference remain unverified. Early resource-harness attempts failed because the probe's Tk key bindings differed from an assumed select-all shortcut and its receipt writes could be read partially; the measurement harness was corrected, and failed logs retained. No production keyboard behaviour was inferred from those harness errors.

No new autonomous cognition loop, background learner or hardware-sized thread pool was added. The visible monitor retains its bounded preview cadence; the optic nerve retains its existing perception cadence. No raw-memory traversal, consolidation/migration, private-thought inspection, model boot or message sending was performed. The earlier HDD fixture cleanup problem was not used as proof of this desktop freeze's cause, and this task did not retry that deletion or change filesystem settings.

## Review and rollback

Changes are left uncommitted and Ina remains stopped for Sakura to restart. The workspace research folder retains before/installed hashes, source backups, review patch, separate focused/native/UI/resource/registry results and a guarded rollback script. Source installation verifies that reviewed originals have not changed and reads back installed bytes. Rollback refuses to overwrite subsequent edits. Live operation on Ina's next boot remains to be observed; passing isolated checks is not a claim that every freeze or comprehension limitation is resolved.
