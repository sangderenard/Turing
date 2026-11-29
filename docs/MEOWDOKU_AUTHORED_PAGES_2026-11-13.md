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
