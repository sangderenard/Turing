# 2026-11-30 — Nested append-to-reserve descriptor spans

The actual encoder at 999422db reached the reserve helper after clearing the append heap-owner refusal. In lz_full.20261129T204545.failed.log.xz, the entry and grow calls pass the append helper's four descriptor members to reserve. The length and heap-owner registrations in both helpers point directly to the same glyph function's exact physical cell and the same mutation control. The data and capacity also carry direct frame-binding revisions.

On e68c77d4, the three focused span-reader test files passed all 15 tests in 2.24 s. The nested regression includes both callsites and damage to the actual, control, physical source, helper kind, or ultimate layout proof. The native peer owns the reduced helper and full encoder validation.
