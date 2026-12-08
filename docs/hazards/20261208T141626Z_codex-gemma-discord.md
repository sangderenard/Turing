# 2026-12-08 Gemma Discord gateway (MEASURED, Windows)

Gemma's existing `hermes_agent.py serve` prepares a Hermes home and runs a headless sleep cycle under `agents-gemma`.
The installed Hermes 0.19 Discord adapter supports `require_mention` and `thread_require_mention`; its gateway reads
`DISCORD_BOT_TOKEN` from the child environment. A generated `platform_toolsets.discord` list resolves to `memory`,
`todo` and Hermes's built-in `kanban` plugin (the same known extra as CLI), with no shell/file/web tools.

This branch adds an optional token file passed only to the supervised runner, a private-profile provisioning step,
and a gateway child beside the existing cycle. The token is not placed in source, generated YAML or generated `.env`.
`tests/test_hermes_agent.py` measured 15 passed with the service Python in this worktree. This is a launcher/config
receipt, not a Discord connection or a live Gemma reply: the token has not been installed in `agents-gemma` and the
running task has not been restarted. No compiler or native-code test was run.

2026-12-08 review follow-up (MEASURED, Windows): the Discord token is now written to a staging file only after its
restricted ACL has been applied and checked. A forced `Set-Acl` failure with a dummy token leaves an earlier installation
unchanged. A Discord gateway exit warns and leaves Gemma's SpeakToMe cycle running. The focused Hermes tests now measure
17 passed; PowerShell syntax and `git diff --check` pass. Live Discord behavior remains unmeasured.
