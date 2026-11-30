# 2026-11-30 — Divergent return copying a linked header frame

The two-return encode fixture calls the real octet header at sites 18 and 14.
At native call placement, site 18 changed only the data actual in the return
copy. Its source length, capacity and owner still described the pre-link
arena. Heap projection refused the mismatched owner. The generated return
copy now identifies its authored source and the placement writer carries the
used members through the exact header descriptor and frame actuals.

The same fixture exposed fill-only reverse tensor metadata transport copying
reference storage into an empty occurrence cache even though its target row
already recorded span. Fill-only storage and rank now read the incumbent row.

Fresh repository SSA passed final concordance. After reload, both header
occurrences had separate frames, the early return copy used the first header's
data, length, capacity and owner, and injected owner and formal-list damage
each caused heap projection to refuse. Checkpoint SHA-256 was
193f7d1bc308f2ba12961e32d5be91b5ea596fb958d6ae3b708840db7691442d.
The encode child has a public owned result. Its C emission still stops on an
unknown Load result in the nonempty arm's generated append-slice helper.
The root wrapper has no public owned result. Neither arm has a native
execution receipt for this fixture.
