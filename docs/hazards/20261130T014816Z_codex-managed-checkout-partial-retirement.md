# 2026-11-30 — Central checkout retirement after a partial Git removal

Measured on `codex/managed-checkout-partial-retirement` from `a1e4a9da`, issue `aa7eb93a459c4bc89005ff34981c1a39`, development case `60674193d32148bfb054ae066a0e0879`.

On November 29 the service recorded four failed closes. Each reported permission denied on `.pytest_cache/` and a nonempty working folder. Git had deregistered the worktrees. Their SQL rows remained. All four branch tips landed on main. GitHub ruleset 23677375 kept all four upstream branches.

The checkout and cleaner now check directory access before Git removal, report incomplete retirement, and retain the SQL record while unregistered contents remain. The caller can retry close after its generated cache is removed. For an already unregistered folder, an operator first verifies its remaining files, process use and retirement authority. Only after the folder has gone can close release the row and loan. A local reviewer running pytest under a different Windows account can select an external cache with `-o cache_dir=<absolute directory>` or disable it with `-p no:cacheprovider`.

Five focused retirement tests passed in 80.24 seconds on E. Nine central checkout and merge tests passed in 130.33 seconds. The existing NTFS junction test passed in 4.37 seconds. These tests used the service Python with pytest's repository-wide tensor initialization disabled (`--noconftest`). No compiler build or service activation was run.
