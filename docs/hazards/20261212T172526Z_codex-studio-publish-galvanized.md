2026-12-12 STUDIO MATERIAL CATALOGUE EXPORT (MEASURED, Windows, base 7b70107d)

Both Windows web folders served the same 108 named rows and private coating
slots 32-34. Commit 162606a30 inserted hot-dip galvanized steel before
calibration_gray20, which shifted that row from 31 to 32. The deployment
Python reproduced the saved Studio catalogue boundary error in
web_export.py --skip-boards.

Galvanized steel now registers at 111, after the last served row. The
material ID test pins the complete served order from both assets.json files
plus the new row. The prior expectation described the older 73-row export,
before the rack LEDs and engine_toy cable, display and print finishes.
The existing boundary guard and the authored steel parameters are retained.

tests/test_meowdoku_material_ids.py: 1 passed, 1 skipped. The checkout did
not have a local 32-name saved object fixture.
