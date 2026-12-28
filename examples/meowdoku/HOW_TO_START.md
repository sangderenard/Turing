# How to start Meowdoku on Windows

The public MCP deployment declares `SPEAKTOME_PUBLIC_ORIGIN=https://home.speaktome.dev` (primary) and
`SPEAKTOME_PUBLIC_ORIGIN_ALIASES=https://stichka.duckdns.org:8766` for the stable instance in `deploy/instances.json`.
The Oracle front (`deploy/apache/oracle-front.conf`) relays `home.speaktome.dev` to this machine's port 8766 and sets
`X-Speaktome-Front-Host`, so OAuth clients never need the home address. Each OAuth client sees metadata for the origin it
used (`X-Speaktome-Front-Host`, else `Host`, else the primary), a `resource` must equal `<configured origin>/mcp` exactly,
and a code is redeemed only for the resource it was authorized for. Nothing outside the configured list is accepted.
Apache routes `/mcp`, `/mcp/guest`,
`/oauth/*`, and the OAuth discovery documents to that same instance so a
development-route browser cookie cannot split an authorization flow. After
this configuration lands, use the job-aware full stack restart procedure;
an instance-only restart retains the supervisor's old environment. Verify
the public HTTPS discovery document and MCP initialize before telling a
client to connect. The public hostname's certificate must validate with the
client's normal trust store.

The authenticated MCP URL for OAuth clients is `https://home.speaktome.dev/mcp` (or the duckdns URL, still accepted); the external guest MCP URL is
`https://stichka.duckdns.org:8766/mcp/guest`.

An isolated Nodus graph can register under an existing signed-in Meowdoku account
through `POST /api/nodus/own-graph/register`. The publisher creates a new instance
ID, authenticates with the existing session over HTTPS, and sends its local graph
to that ID's feed. The shared page at `/marble-studio/graph` shows all public registrations
beside its native peers. Start the publisher with `--shared` to make that request.
Private registrations appear only to their owners on the same graph. The publication connection
represents the HTTPS feed. It carries graph readings and has no native FIFO or
sample access. The isolated Go To launcher requires registration before it starts
the graph and waits for the first accepted reading before it submits the order.
The router forwards external 8766 to Apache on this machine's port 443;
Apache forwards to the stable TLS listener on local port 8766. Retained
Apache access records and the server log ring are
encrypted with `StatePaths.records_key`; keep that key with the state backup.
`/api/account/admin/records` and `/api/log` require an admin account and HTTPS.

Before the coordinated restart, provision the records key as the operator in
`C:/dev/Powershell/turing` and grant the Apache service account read access:

```powershell
& C:/dev/Powershell/srv/python/python.exe -c "import sys; sys.path.insert(0, 'examples'); from meowdoku.secure_records import RecordCipher; RecordCipher('C:/dev/Powershell/srv/state/secrets/records.key')"
icacls C:/dev/Powershell/srv/state/secrets/records.key /grant 'svc-meowdoku:(R)'
```

Keep that key with every state backup. The first startup converts the existing
plain `log_ring.jsonl` and `apache-access.log` to authenticated ciphertext.
The old supervisor must have exited before conversion; it still writes plain
access lines. Historical backups and other diagnostic logs require a separate
retention review because this migration does not rewrite them.

Run from `C:\dev\Powershell\turing`. These are the verified deployment settings
as of 2026-11-10. Before a later restart, inspect `build/meowdoku/launch.json`
for the current executable, argv, cwd, and environment. Preserve that record's
settings rather than replacing newer ones with this dated example.

## 1. Required inbound TCP rule

**The Windows inbound TCP 8766 allow rule must be in place for public access.**
If it is missing, an authorized operator must run this in **PowerShell as
Administrator**:

```powershell
New-NetFirewallRule -DisplayName "Web Server 8766" -Direction Inbound -Protocol TCP -LocalPort 8766 -Action Allow -Profile Any
```

This changes the firewall. Do not run it on every restart to create duplicate
rules. Check the existing rule when permitted; an access-denied check does not
prove the rule is absent. A normal non-admin shell can receive Access denied.
Do not disable the firewall or evade a denied operation. The verified rule is
port-based, not a `-Program` rule. No additional executable-specific command
has been established by the restart evidence.

The router forwarding must also reach this machine's current LAN address on
TCP 8766. The recorded installation uses two routers; both forwarding hops
must be correct. A local firewall rule does not configure either router.

## 2. Do not launch over an existing listener

```powershell
Get-NetTCPConnection -LocalPort 8766 -State Listen | Select-Object LocalAddress, LocalPort, OwningProcess
```

If the server is already running, use the restart procedure below instead.
Historical launch scripts also used `System.Net.Sockets.TcpClient.Connect`
to check whether localhost:8766 was occupied. That is a diagnostic probe, not
an enabling or port-forwarding command. Neither check requires a firewall edit.

## 3. Start with the recorded settings

After confirming no existing listener, this is the verified foreground launch:

```powershell
Set-Location -LiteralPath 'C:\dev\Powershell\turing'
$env:PYTHONUTF8='1'
& 'C:\Users\alber\AppData\Local\Programs\Python\Python311\python.exe' examples\meowdoku\server.py --port 8766 --bind 0.0.0.0 --tls-cert build\meowdoku\tls\cert.pem --tls-key build\meowdoku\tls\key.pem --retain-fountain-products C:\dev\Powershell\turing\build\dot-retained-fountain-20261109\fountain-receipt.json
```

Keep that terminal or managed execution session alive. Do not terminate it when
an unrelated task finishes. A short-lived tool's child process may not survive
its host. Historical hidden launches used `Start-Process -WindowStyle Hidden`
with stdout/stderr logs, but a returned PID alone does not prove survival.
Verify the listener and HTTPS after the launching call completes.

The retain receipt preserves 74 existing fountain products. Do not omit it or
rebuild those products as a side effect of a server restart. Do not print or
share TLS private keys or admin tokens.

## 4. Session-preserving restart

1. Coordinate with other workers. Check current still exposures and live jobs;
   avoid interrupting an active exposure. Confirm what backend edits will load.
2. Save a copy of the current `build/meowdoku/launch.json` for the relaunch.
3. Use the existing authenticated lifecycle endpoint. It announces the countdown,
   saves sessions, and exits with code 75. Do not use forced termination.
4. Wait for the old listener to close. Relaunch the same argv/cwd/env only after
   shutdown is confirmed. Keep `build/meowdoku/sessions` and browser cookies.
5. Verify the new boot and returning clients. Sessions restore lazily when the
   matching cookie reconnects, so zero restored sessions immediately after boot
   does not mean the saved sessions were lost.

For this HTTPS deployment, run this Python snippet from the repository root
using the same Python executable. It requests a 10-second controlled restart;
it does not itself relaunch the server:

```python
from pathlib import Path
import json
import ssl
import urllib.request

state = Path('build/meowdoku')
context = ssl.create_default_context(cafile=str(state / 'tls/ca.crt'))
request = urllib.request.Request(
    'https://127.0.0.1:8766/api/admin/lifecycle',
    data=json.dumps({'op': 'restart', 'in': 10}).encode(),
    headers={
        'Content-Type': 'application/json',
        'X-Meowdoku-Admin': (state / 'admin_token.txt').read_text().strip(),
    },
)
with urllib.request.urlopen(request, context=context, timeout=15) as response:
    print(response.read().decode())
```

The lifecycle module's current CLI posts to HTTP localhost; do not assume that
CLI handles this TLS deployment. The HTTPS request above uses the same existing
lifecycle API and validates against the deployment CA.

## 5. Verify local and public access separately

- Listener: `0.0.0.0:8766`, owned by the expected Python process.
- Local HTTPS: `https://127.0.0.1:8766/api/lifecycle` must return 200 with the
  deployment CA trusted. Compare the boot ID before and after a restart.
- Public route: test the actual public hostname or IP on 8766, preferably also
  from outside the LAN. Self-LAN success does not prove external ingress, and
  a public-IP test from inside the LAN depends on router NAT loopback support.
- TLS: use a certificate valid for the hostname/IP and a trusted issuer. A TCP
  connection followed by a certificate mismatch is not an HTTP success. Do not
  disable certificate verification to present it as healthy.
- Sessions and assets: verify reconnect restoration and retained artifact hashes.

On 2026-11-10, after the operator reported installing the rule and requested a
restart, the public IP 173.195.26.104 changed from a timeout to a TLS response.
The probe then reported an IP-name certificate mismatch; local HTTPS returned
200, an existing session restored, and all 74 retained fountain hashes matched.
This records the observed sequence, not proof of a particular firewall mechanism
or an unidentified extra TCP command. Public IPs, leases, certificates, and route
configuration can change; recheck current values instead of assuming this IP.
