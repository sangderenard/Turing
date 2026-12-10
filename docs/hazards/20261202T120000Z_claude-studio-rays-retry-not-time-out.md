2026-12-02 STUDIO RAYS: NO GIVING UP ON TIMEOUTS, RETRY WHEN THEY HAPPEN (MEASURED IN NODE, Windows, branch claude/studio-projection-in-rays)

Owner direction (2026-12-02): "on rays, we need to make the studio not time out
rays and if they do time out retry".

Which timeout the owner met is not known: the service's access log is encrypted
and the service keeps no failed live jobs to read. These are every place in the
page where a ray session gave up on time:

Live rays (web/marble_live.js)
- request() had a ten-minute patience; after it the pump threw and the view
  stopped. Patience is now unbounded while the view is on: a connection that
  fails, a request that hangs (each attempt is still aborted after five minutes
  and tried again) and a busy or restarting server (408, 429, 502, 503, 504)
  are retried with backoff up to 8 s. The status line says which, and the
  attempt number. Turning the view off or a newer scene still ends it at once.
- A session the server ended by time is started again from the same scene:
  liveSessionTimedOut() is true for a lapsed client lease ("live client lease
  expired", the worker's own 15-minute lease, which lapses when this page could
  not reach the server) and for any end whose reason says it timed out. The
  same scene names the same job, so the repeated upload rejoins it and the
  server restarts its worker. Backoff 1 s doubling to 30 s; the count resets
  once rays are live again. Any other worker error is a real fault and still
  stops the view with its message.
- The image download already retried on its own timeout; it now treats the
  same transient statuses as retryable.

Still photographs (web/marble_photo.js)
- The upload had no retry: a dropped connection or a busy or restarting server
  failed the exposure. It is now retried (same transient statuses, network
  failure, or a ten-minute hung attempt) with backoff to 30 s until accepted.
  The repeated upload is the same job (content digest). Cancel ends the retries.
- A status read had no time limit, so a hung read stopped polling for good. It
  is aborted after 60 s and the next tick asks again; the exposure continues
  on the server meanwhile.

Unchanged: the server's 15-minute live lease (it frees the GPU from a page that
is gone); the hidden-tab stop of live rays (a deliberate stop, not a timeout).

Measured (node only):
- tests/meowdoku_marble_live_check.mjs passes, with new cases: forty minutes of
  failed status reads keep the view on and it recovers; a lapsed lease restarts
  the session by posting the same scene and returns to live; a real worker
  fault ("Shader link failed") still stops it; the classifier's cases.
- tests/meowdoku_marble_photo_retouch_check.mjs passes (59 cases), with new
  cases: 503, a dropped connection and 503 again are retried to acceptance with
  the cancel button live; cancel during retries ends the upload.
- The full meowdoku_*check.mjs set fails the same 53 files as main.

Not verified: no run against the live service.
