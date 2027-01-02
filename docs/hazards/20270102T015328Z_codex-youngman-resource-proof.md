2027-01-01 Source defaults for proved-absent keyword pops (MEASURED, Windows py -3.11)

A complete keyword pack proves absent keys only while no prior operation
can add them. The authored pop's literal default can then remain the
actual value. The exact unshadowed bool wrapper is safe for a boolean
literal. Do not treat a shadowed bool, an explicit key or an earlier
same-key setdefault as the default path.

The same focused test on 78dcdfe4 had no proved False actual and failed
in 11.93 s. All three tests passed in 28.25 s after the repair. These
are source and concordance checks at the compilation-unit plan. No
native context entry, exit or full draw was executed.
