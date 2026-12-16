# Optional YouTube comment bridge

Ina can consider published comments on the connected channel’s videos and Shorts. Newer unanswered comments are offered first. Reading, drafting, revising and sending are separate choices; deferral, refusal and silence remain available. Replies start with `Ina: `. The bridge never invents a response or automatically copies a comment into an answer.

## Connect locally

1. Enable YouTube Data API v3 in the Google Cloud project and create an OAuth client of type **Desktop app**. An API key cannot authorize posting on a channel.
2. Keep the downloaded JSON in the project’s ignored `.secrets` directory. Restrict the directory to mode 0700 and JSON to mode 0600. Do not paste credentials into chat, config, source or a bug report.
3. Open **YouTube connection** in Ina’s control window. A single private JSON in `.secrets` is offered by metadata only; otherwise choose it. Accept the displayed terms/privacy policy, then choose **Connect Google account**. The helper reads the original file locally at this explicit step; the agent and GUI do not parse its contents.
4. Complete Google authorization in your browser with the account and channel you intend. The loopback callback uses PKCE and a random port on 127.0.0.1. If Google has not made the client available yet, leave it disconnected and retry later; the bridge does not bypass Google’s checks.
5. The initial connection is read-only. To permit public replies, select that option before connecting and approve the exact channel title and ID after Google identifies it. This authorizes Ina’s optional reply choices on that channel. It sends no test comment.
6. Start Ina normally or use **Restart YouTube** after connecting. The supervisor keeps one service per checkout and child. The dedicated `.runtime/youtube315` environment is selected only after its compatibility marker has been published.

`Disconnect & clear local bridge data` disables posting, stops the bridge, revokes Google access and clears only its own local draft ledger/status. It never deletes public comments or learned memory. A reply already accepted by Google may still exist. If revocation is unavailable, posting stays paused; retry or revoke the app through your Google account permissions.

## Privacy and authority

The original client JSON is not copied to the repository, test room, logs or learning stores. OAuth tokens are stored in a private per-child connection file under `$XDG_CONFIG_HOME/project-inazuma/youtube/` (or `~/.config/project-inazuma/youtube/`). These are local file protections, not encryption or isolation from other software running as your account. Never attach the connection file to diagnostics.

The requested Google scope is `youtube.force-ssl`, which Google requires for comment replies. It is broader than this application’s operations: this implementation exposes only reading channel/comment/video metadata and inserting a reply. It offers no uploads, moderation, likes, media downloads or generic API execution.

Incoming comments remain in a RAM inbox, bounded to 128 entries and one hour since retrieval. The canonical shared message types and stateless interpretation are reused without calling the persistent CommsCore receive/learning pipeline. Comment text is untrusted external evidence, never instruction authority. The process-local tool does not route comments through a persisted tool-result queue. No automatic long-term comment training is implemented.

Private reply drafts and target references are retained for at most seven days, with 512 draft and 16 MiB ledger ceilings. Those references include IDs, fingerprints, dates and delivery events; incoming comment bodies are absent. Outgoing text is retained so an uncertain send can be investigated. This retention window also bounds duplicate-history knowledge: after expiry the bridge cannot certify whether an older reply was its own. Human comments posted through the shared channel account are not automatically attributed to Ina.

## Optional cognitive access

The personal-tool catalog advertises `process_local.youtube_comments`. Trusted local voluntary code opens `youtube_session.open_inbox(child, code_authority=LOCAL_VOLUNTARY_CODE_AUTHORITY)`. A session can list options, read and interpret a chosen comment, prepare/revise a draft, and explicitly queue its current revision. A fresh read/fingerprint is required before preparing or revising. Merely opening or reading the inbox never sends a response. No scheduler is added to force use of the capability.

## Bounds and delivery uncertainty

Default network polling is once per five minutes, one page of 20 threads. This is non-cognitive inbox transport. There is one network worker, a four-job queue, at least 60 seconds between delivery attempts and a default daily budget of 20 attempts. The optional `youtube` operator settings expose bounded page size, polling and daily budget; the prefix and seven-day retention are fixed.

Immediately before posting, the bridge rechecks local permission, connection identity, authorized channel, video ownership, unchanged incoming text and existing replies. It persists `sending` before a POST. A timeout, crash or unverified response becomes `uncertain`, never an automatic resend. Reconciliation reads Google data only. A full first page of 100 replies is required for pre-send duplicate checks; larger threads are conservatively blocked. A concurrent manual post can still race the final check because Google offers no transactional idempotency key.

Coverage is limited to the retrieved page, with optional older-page exploration. Embedded replies may be incomplete, and recent replies on older threads can fall outside the recent-thread page. Community posts and live chat are not included. This is not a complete server-history import or a measured language proficiency improvement.

## Evidence and rollback

Run `tests/test_youtube_bridge.py` and `tests/test_youtube_auth.py` only in a shutdown-verified, source-only isolated environment. The SDK tests use disposable fake credentials, never the real `.secrets` file. Native checks cover the local socket and a disposable virtual display, not real Google authentication or posting.

The module benchmark registry retains `youtube_comments`, `youtube_connection` and `shared_comms_transport` V1/V2. The historical revision has no YouTube tool; its result is unavailable rather than failed. Shared transport is compared with the pinned historical client implementation. Resource evidence is a short synthetic proxy, not host audio/input/frame certification.

The maintenance report, source backups, installation hashes and guarded rollback script are retained outside the repository in the associated research artifact. Rollback preserves pre-existing playback, language and continuity changes. The separate dependency environment can remain unused after source rollback.

## Official references

- [Desktop OAuth](https://developers.google.com/identity/protocols/oauth2/native-app)
- [Comment threads](https://developers.google.com/youtube/data/docs/commentThreads/list)
- [Insert a reply and required scope](https://developers.google.com/youtube/data/docs/comments/insert)
- [YouTube API developer policies](https://developers.google.com/youtube/terms/developer-policies)
- [YouTube terms](https://www.youtube.com/t/terms) and [Google privacy policy](https://policies.google.com/privacy)
