# Staged Nodus builds (2026-12-04)

The stack loads Nodus binaries straight out of two build trees (`instances.json`):

| Tree | Live folder | Loaded by | Targets staged |
|---|---|---|---|
| `service` | `nodus/build-service/Release` | nodus-messenger (`nodus_headless.dll`, PATH), nodus-ui-mirror (`canvas_tables.dll`), plugin rows built at run time (link `nodus_headless.lib`) | `nodus_headless`, `canvas_tables` and what they depend on |
| `router` | `nodus/build-router/Release` | udp-router, udp-router-radio (`udp_router.exe`) | `udp_router` |

Building in either folder while the stack runs collides with the files its processes hold. The linker cannot replace a
loaded DLL, and renaming one aside (the `*.before-20261113.dll` files) gives new processes new code and old ones old code.
A build is therefore staged while the stack runs and goes in place while the stack is down.

## The protocol

1. **Stage** (`stm stage`, or `Stage-NodusBuild.ps1 [-Tree service|router]`; safe while live).
   - The same sources are built in a sibling tree, `<live tree>-stage`, configured once from the live tree's own
     `CMakeCache.txt`. The carried options are declared in the script, and vcpkg is the live tree's dependency folder,
     read only.
   - The outputs (`.dll`, `.exe`, `.lib`) whose sha256 differs from the live file are frozen into a record:
     `<state>/products/nodus-staged/<tree>/<commit8>-<time>/files/`. Its `stage.json` names the source folder, the
     commit (and whether the tree had uncommitted changes), the live folder, and each file's sha256, size and whether it
     is new.
   - `<tree>/next.json` names the record. Staging again replaces `next.json`; the older record stays on disk.
2. **Install** (`Install-StagedNodus.ps1`; only while the stack is down). `Apache-Service.ps1 -Restart` is a stop, the
   install, a start; `-Start` installs first. `stm restart`, `stm start` and `stm full` go through it.
   - A tree is installed whole or not at all. Every staged file must still have its recorded sha256, and no process may
     hold a live file it replaces.
   - The replaced files are copied to `<record>/replaced/`, then the staged files are copied in. `installed.json` records
     what was replaced and what was added. `next.json` becomes `current.json`, and the one before becomes `previous.json`.
   - A refusal (a held file, a changed record) or a failed copy, receipt write, or pointer move restores the live
     files and pointer bytes, keeps the original replacement backups, and leaves `next.json` retryable. The stack then
     starts on the binaries it had, and the restart prints why. If restoration itself fails, the service start stops
     for operator repair instead of starting on an unverified mixed tree.
3. **Check and roll back.**
   - `Install-StagedNodus.ps1 -Check` says what would go in and whether anything holds it; it changes nothing.
     While the stack runs, it is expected to report the held files.
   - `Stage-NodusBuild.ps1 -Status` (also in `stm status`) lists next, current and previous per tree.
   - `Install-StagedNodus.ps1 -Rollback`, with the stack down, puts back what the current install replaced. That record
     becomes `next.json` again; stage anew, or remove `next.json`, before the following restart.

## Order on a restart day

Reviews land, then:

1. `stm merge`: the live trees move to what landed.
2. `stm stage`: build the landed Nodus beside the live trees.
3. `stm restart`: the stack stops, the staged builds go in, the stack starts.

Staging can run at any time before the restart. Only the restart puts it in place.

## Limits

- **Held files refuse the install.** It runs right after the Apache service reports stopped. A process of the stack that
  outlives that holds its files, the install is refused, and the stack starts on the old binaries. The next restart
  installs it.
- **New vcpkg packages.** A Nodus change that adds a package fails the stage configure, because the stage tree never
  changes the live tree's dependencies. That change needs the live tree reconfigured, with the stack down.
- **Products pinned by version are not staged.** The native host (`products/nodus-native/<commit>`) and
  `products/nodus-training-runtime` are folders named in `instances.json`. They change by a reviewed `instances.json`
  edit, not by this.
