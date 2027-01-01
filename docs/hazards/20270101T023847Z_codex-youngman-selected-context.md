2027-01-01 Watched receiver alternatives in generator contexts (Windows Python 3.11.7)

In eval-fc63cc23 the parent for no_grad was linked at source line 164,
yet with backward_context at 165 had no source_resource_conversion.
The authored owner class and its watched instance are both valid
source identities. Their merged lookup can establish one callable.
Testing the descriptor on the alternatives container loses that proof.
Check every receiver type against the same held method. If one is
absent or disagrees, keep the unresolved scope.

The direct imported-instance test does not exercise this path. Use
tests/test_selected_context_ingestion.py with the real Autograd.grad
source and the differing descriptor cases.

The watched public entry failed at fc63cc235 in 15.34 s, with zero
conversions despite the held generator. The same case and the differing
and missing descriptor exclusions passed in 8.90 s with this change.
The observation ends after pursuit, before exception and ABI planning.
