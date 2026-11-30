# Account-authored pages

The old root game selector is retained as `play.html` for existing links. The
exported root `index.html` is an author feed. `web_export.py` also emits one
`play-<game>.html` entry for each existing game and a `games.html` directory.
Those games are site products and never appear in the author feed by default.

`authored_pages` v1 lives in the **shared Accounts database**, the same account
authority used by stable and development. Each page has an account owner and
one of two explicit stages:

| Stage | Development server | Stable server |
|---|---|---|
| `dev` | Creator can preview the executable. The post audience can read development metadata. | Creator and chosen audience can read post metadata. Raw draft assets remain private to the development host. |
| `release` | Visible to readers. | Visible in the public feed, author listing, and direct page URL. |

Returning a page to `dev` immediately removes stable reads, including its
direct URL. The stable service does not rely on the development content root:
small uploaded HTML/text copies live in the shared Accounts database, and a
registered compiler bundle stays in the shared external account workspace
already measured by `workspace_accounting`. Public page responses use CSP
sandboxing, which gives their scripts an opaque origin.

`GET /api/pages[?author=<username>|?mine=1]` lists pages; `GET /p/<id>/` and
`GET /p/<id>/<artifact-path>` read them. An authenticated same-origin POST to
`/api/pages` creates a dev page from an explicitly confirmed UTF-8 HTML/text
copy (512 KiB per page, 4 MiB and 32 pages per author). The existing encrypted
private-file store is not decrypted by the server. Its owner can download and
decrypt a file in their browser, then choose the readable file for an explicit
public copy. `POST /api/pages/<id>/stage` accepts only `dev` or `release` and
rechecks the account owner. Published pages are not editable in place; a new
publication has a new id.

## Compiled site bundle handoff

The supported compiled page is the existing immutable
`turing-program-bundle-v1` from `src.compiler.site_bundle`, with an artifact
inventory. The Nodus `SiteCompiler` currently emits **row-tool products**, not
these page bundles. The trusted builder can build a Turing site bundle beneath
`<external-workspace-root>/<workspace_id>/`, have the existing workspace ledger
measure those bytes, then run:

```text
python examples/meowdoku/register_site_bundle.py --accounts-db <accounts.db> \
  --workspace-id <workspace_id> --bundle-dir <workspace>/site/programs/<slug>/versions/<version>
```

The command derives the owner from `workspace_leases`, measures the workspace
through `workspace_accounting`, verifies the completed bundle and its inventory,
and registers it as a dev page. The author then previews and marks it release
from the feed. HTTP clients cannot submit a filesystem path or claim a bundle
owner. Workspace release refuses while any page references its bundle. The
external workspace must be readable by both managed web service accounts.

This handoff requires a completed bundle already in an account workspace. The
site has no self-service compiler-to-page job yet. It must be added through the
existing source divider, Turing site-bundle builder, and workspace ledger, with
the same owner and retention checks; a row-tool result is not a page bundle.
The existing bundle shell's absolute `/site/programs/<slug>/versions/<version>/`
asset URLs resolve through the same stage and owner gate. The trusted builder
must choose a unique account-specific slug; registration refuses route collisions.

## Development-post audiences

The creator's post starts personal. The post audience and the default for new
posts can each be set to personal, mutual friends, the ranked developer group,
or one of the creator's existing account groups. Each choice uses the
revision-checked account content policy. Changing a default affects future
posts. Sharing a post allows signed-in readers to see its title, description,
declared page contract and comments. Only the creator can change its sharing
or open the existing development-server executable preview. Baking a public
release still creates a distinct publication.

The signed-in feed lists received posts under In development. A post opens
at `/p/<id>/?view=development`. The authorized metadata route and comments
recheck current membership, including mutual contact status. The opt-in feed
query is `/api/pages?shared=1`. Owners read and write the post audience at
`/api/pages/<id>/access`, and their default at `/api/pages/access-default`.
The POST body uses the account content fields `visibility`, `group_id`,
`expected_revision` and `sign_off`. Sharing a development post always uses
`sign_off: false`. The publication currently has no owner-confirmed link to
an opened project's identity. The development view displays the published
page ABI when present; a project workspace or project.yaml stays outside it.

Account content schema 2 extends the existing visibility constraint. The
first upgraded service preserves existing policies and their sign-off history
in one transaction. Previous code refuses a newer schema. Both managed
instances and any sibling writer of account content must use schema 2 before
the owner enables the upgraded account database.

## Public product view

The public view at `/p/<release-id>/?view=product` shows a released page in an
isolated frame. Its HTML contains the escaped title and canonical product URL.
The creator's draft ID, content, project files and account controls stay out of
the response. The stable service checks release status on every request.
The feed offers this URL when its instance has a configured product origin.
The URL opens directly for guests, including guests who cannot list the feed.

Each site's operator selects a distinct HTTPS product hostname served by that
site's own stable backend. The owner provisions DNS and certificates before
activation. In a separate TLS VirtualHost for that hostname, use the ordinary
certificate directives, define `SPEAKTOME_PRODUCT_UPSTREAM` as the local
stable backend URL, and include `deploy/apache/product-origin.inc`. For
Oracle the upstream is `http://127.0.0.1:8766`. For the Windows TLS
backend use `https://127.0.0.1:8766` and the backend TLS trust directives
from `deploy/apache/meowdoku-proxy.conf`. Put the product vhost after the
existing default vhost. Then set the matching instance's `env` entry
`SPEAKTOME_PRODUCT_ORIGIN` to the public HTTPS origin. The optional
configuration uses each host's own instance registry and normal owner-operated
activation. Without it the existing publication links continue to work.

The vhost accepts product asset reads under `/p/` and `/site/programs/`.
It strips account credentials and cookies and limits scripts, network requests,
and assets to the product delivery policy. Site API calls for interactive
tools need a separately authorized interface. To verify delivery, open the
release URL anonymously on each site, follow the frame URL, compare the
served product bytes with the sealed inventory, and confirm the same draft
ID has no public response. For bundles, the recorded workspace files and
their digests must also be present and readable by the local stable service.

## Deployment

`web_export.py` must publish the new static files to each instance's web root.
The backend must then be restarted through the managed lifecycle so both
instances use the same Accounts database and page route code. Source edits
alone do not change the running site. Do not restart an active instance without
the existing operator coordination and session-preserving procedure.

## Published versions across regions

Both hosts can bake in Accounts while disconnected. A published version keeps its
`/p/<release-id>/` URL. The feed also links to `/p/<release-id>/?view=current`.
For a local bake, this resolves the creator's default for its source. A remote
anchor follows a local default only when the creator has explicitly bound the
authenticated writer's copy of the same original source. Otherwise that anchor
continues to open its own immutable release.

The default uses the writer's original bake time (`authored_pages.created_at`).
Equal times sort by descending release ID. The creator can instead select one
eligible version in **Default release** on their development card. An API client
can set `strategy` to `newest` or `selected` at
`POST /api/pages/<owned-source-id>/default`. A selection also names `release_id`.
Supply a stable `request_id` to retry an action. A retry with a different choice
is refused. Selection events from the authenticated, bound source writers
converge by descending source change timestamp, event ID, then selected ID.
A selected version stays unavailable until its complete release arrives.

`GET /api/pages/<owned-source-id>/releases` returns the eligible versions and
the source's opaque `source_ref`. To attest the corresponding source on a peer,
the creator submits its native writer lineage, its `peer_source_ref` and an
`allow` boolean to `POST /api/pages/<owned-source-id>/writer`. This binding
admits the peer source's public releases and creator selections into this source's
view. Bind the corresponding source on each writer before working independently.
Removal takes effect when computing the view. Receiver-local account IDs and
usernames grant no cross-region ownership.

The service interpreter runs the following application endpoints for an
operator-configured mesh. The command arguments name local directories on the
respective writer or reader.

1. `publication_records.py export --accounts-db DB --source-folder RECORDS`
   reads committed immutable bakes and emits their public asset records.
2. `publication_reconciliation.py queue --records RECORDS --accounts-db DB --source-folder SOURCE --reader READER_LINEAGE`
   queues the releases and local creator choices for the writer table's
   `nodus.file.read → nodus.mesh.seal → nodus.mesh.sign` path. Repeat after
   disconnection to re-offer the complete public state.
3. Route the original signed envelopes to the receiving writer-specific
   `nodus.file.write` destination. Set `NODUS_MESH_KEYS` for the receiving
   service account. Run
   `publication_reconciliation.py ingest --headless-lib LIB --state-dir STATE --arrivals ARRIVALS --writer WRITER_LINEAGE`.
   The native library checks the signatures with its keyring, confirms the
   pinned lineage and opens the envelope for this reader. Key-management
   records and unsigned input are refused at the application boundary.

Chunks stay in `STATE/products/public-page-mesh/<writer>/`. SQLite indexes a
release only after all its bytes match the manifest. Reordering, replay and
missing chunks can be retried. A received release with no attested source
binding remains independently readable by its immutable ID. Two different
digests at the same historical versioned asset URL produce a conflict response.
The page-ID-scoped paths keep both versions accessible.

The integration tests cross two isolated Accounts databases with the retained
Nodus crypto ABI and temporary node keys. Configuring the two installed mesh
tables, their listeners, scheduled reconciliation and public fronts is a separate
owner activation.

### Continuous delivery of immutable releases

A configured `page-projection` instance runs under the existing Apache supervisor. Each side needs its own source folder feeding `nodus.file.read → mesh.seal → mesh.sign → link`, and a distinct destination where the opposite link's original signed envelopes reach `nodus.file.write`. The worker authenticates and opens them through the native mesh image. Use the public-page stream's dedicated directories. A general state-backup queue can carry other data and is a different stream.

The instance takes the normal site `state_dir`, `accounts_db` and optional service `python`. Give it `--headless-lib`, `--source-folder`, `--arrivals`, `--peer` (the verified peer lineage), `--nodus-instance` (the supervised canvas) and `--link` (its registered native link ID) in its `args`. Its process environment needs the same locally authorized `NODUS_MESH_KEYS` directory as its mesh. Both sites require compatible released source, the native crypto image, admitted peer read keys, and the signed file-row canvas in both directions. The checked-in installed-instance definitions do not enable this service.

The worker discovers new immutable local bakes and creator choices after their transactions commit. While disconnected it records their content-addressed data and pending delivery in the site's products directory. It polls the Nodus read-only console META and queues pending items on link-up. A receiving worker acknowledges a digest on the same native signed/sealed return path only after accepting the complete record into local storage. A recorded chunk may still be waiting for the rest of its release before the public URL is ready. Missing acknowledgments prompt replay after five minutes of linked time measured against the prior attempt, or immediately when the worker observes a reconnect or starts linked. Lost replies and duplicate records are safe. A console outage leaves the local site writable. The native file reader's `sent/` directory records custody at that row, while the projection's per-peer `delivery.db` records the peer's signed receipts. Preserve both sites' state when restarting.

The regression launches a supervisor-managed worker in an isolated site against a loopback console protocol fixture. It observes commits made after launch, holds them while disconnected, and exports both previous and later commits after link-up. A distinct two-region regression uses the native crypto library and controlled file-row deliveries, losing payloads and replies. It checks eventual receipt, exact bytes on both regions, and silence once acknowledged. Installed front traffic and a deployment-specific cross-machine canvas require their own activation receipt.
