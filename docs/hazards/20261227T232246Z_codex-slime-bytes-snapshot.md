# Borrowed bytes in an authored tuple return

Baseline 14c1bf4d0 refused the unchanged nodus.studio.slime.stage in
_immutable_bytes_result_source. The first rejected slot was index 1 of
the rk_stage == 4 return, bytes(rk_x). Its RETURN_SITE_SLOT cited the
exact constructor. The enclosing tuple and the constructor had different
ingestion identities, so the checker asked for a mutable-storage
last-write proof. The operand was an input without a local write span.

The incoming row port declares builtins.bytes as a rank-one span. The
called stage formal acquired an extra AbstractTensor alternative from the
numeric carrier. The final ABI pass now follows its booked argument edges
to declared bytes inputs. Every incoming argument must prove that exact
immutable class before the existing ABI settlement drops the carrier
alternative. The VALUE_TYPE_ABI fact cites the argument edges. Sequence
alias settlement then reads the completed fact and reuses that input
storage for the exact return slot. The last-write check continues to
govern snapshots of mutable operands.

    python -B -m pytest -q -p no:cacheprovider --tb=short "tests/test_forwarded_local_bytes.py::test_direct_bytes_forwarding_uses_its_live_frame[snapshot]" "tests/test_forwarded_local_bytes.py::test_direct_bytes_forwarding_uses_its_live_frame[mutate]"

Both checks passed in 60.08 s. The first retains the pre-existing local
owner path. The second still refuses to share an arena after mutation.

    python -B -u tools/python_rows/row_order.py F:/nogodsnomasters/nodus/module_library/source/tools/_nodus_slime_stage.pyabi F:/scratch/compiler-row-gaps-slime-snapshot-final --try=native --limit=110

The unchanged row passed the snapshot check and refused in 63.6 s in
hierarchical_plan.py:value:935. Region 8's max has result 37, capture 35,
and no settled dtype record. There was no native library for a Python
comparison. This run used the native try only and wrote to scratch.

    python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_forwarded_local_bytes.py::test_exact_bytes_in_two_return_slots_reuse_their_own_inputs

The saved bytes_of_bytes_two_results case keeps separate borrowed inputs
and reports zero concordance findings. Native C matched Python on three
pairs, covering empty payloads, distinct lengths, and all 256 octets.
The diagnostic LLVM emission for this small case stopped on the unrelated
constant scalar output (output %t2 cannot render as i64).

The native C regression passed in 40.87 s. The three focused tests had
zero failures. The shared compile slot is free.
