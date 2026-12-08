# 2026-12-08 Gemma Discord adapter dependency (MEASURED, Windows)

After the token was installed and `SpeakToMe gemma` restarted, the model became healthy and two Hermes children ran,
but `gateway.log` reported `Platform 'Discord' requirements not met` and `No adapter available for discord`.
The installed Hermes 0.19.0 venv lacks `discord.py` and `brotlicffi`; its `platform.discord` lazy-dependency entry also
pins `aiohttp==3.14.1`, while the shared venv currently has 3.14.5. The gateway runs as `agents-gemma`, which cannot
update that shared venv.

`Start-Gemma.ps1 -ConfigureDiscord` now invokes Hermes's own `platform.discord` dependency installer under the elevated
operator before copying the token. It temporarily disables and stops a running Gemma task so the Apache supervisor
cannot restart it mid-install, then restores and restarts the task. The focused Hermes tests
pass (17); the dependency installation, Discord connection, and mention response remain to be verified live.
