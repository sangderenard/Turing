# Bootstrap reducer walks a selected arm once

November 29, 2026. Windows, base 28b6fa9526ced5398353315d5cd7c08f62bba817. Case 2a46fd54fe02411db4aa2f2d23ee2857.

A sample of the running bsr1129c bootstrap found CorrelationTable._operator_safety_findings in control_arm_class_refinement.walk. The explicit If descent and the generic block loop revisited the same list when the branch yielded no class proof. The reducer now skips the block it already searched. It still visits a second arm containing a shared target.

A Python call profiler counted the real refinement closure with a ProcessGraph and empty receiver attributes on the clean base and changed checkout. A 12-level nested If without a proof took 8,191 walk calls on the base and 13 on the branch. A shared target with a class guard in the other arm returned Foo on both (4 and 3 calls). One hundred load targets in build_compiled_regions returned the same results (281 and 247 calls). Twelve load targets in the original AST for CorrelationTable._operator_safety_findings returned the same results (172 and 82 calls). Measure the whole bootstrap rate separately.

Of two existing reducer tests, test_isinstance_true_arm_owns_record_repr_refinement passed on both revisions. test_borrowed_page_latest_is_record_after_exact_none_arm_refinement failed on both with MissingResourceControlTopology for missing entry, exit and cleanup edges. These checks cover the reducer. Native artifact verification is pending.
