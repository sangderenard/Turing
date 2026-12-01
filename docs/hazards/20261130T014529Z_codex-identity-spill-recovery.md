2026-11-30 IDENTITY TILE SPILL RECOVERY (base a1e4a9da, case e801240b)

On Windows a killed DiskTileStore left its tiles after the next allocation on
the base implementation. With lifetime leases the hard-kill, shared-reader,
failed-write, replacement and sweep tests passed (6 passed, 1 fork-only skip).
On Linux ARM64, hard termination, inheritance across fork, and preflight of
unknown files all passed (3 passed). The Linux fixture used a private tmpfs
tree and the installed Python. The sweep test forbids enumeration of the shared
temp root across repeated allocations. Both platforms retained the complete
directory when it contained unexpected files.

The existing strong relocation test expects lzma where the implementation
returns lz-huffman. It fails at the same assertion on the candidate and on
the original store and test (blobs 700fe7a0 and 8a82ccbf).

Only newly marked stores in the private compiler namespace are candidates.
An interrupted initialization before publication can leave an empty directory
or an incomplete marker. No tile writes can occur before publication.
