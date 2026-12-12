#!/bin/bash
# Serial regression over the dt parametric repros.  Run from anywhere; each
# repro lowers against TURING_ROOT (default: this checkout).  Each line is
# "<form> :: LOWERED|FAILED ...".  Known baseline failures at the time of the
# 2026-12-12 handoff: dyn:fcmp, dyn:vcmp ("storage types are immutable"),
# shadow (final concordance), and every call:* form stopping at
# "advance_pieces value 50: missing_unique_span_abi" -- the harness's direct
# call into the generated step, which also fails on main.  A call:* form that
# reaches that stop has finished SSA lowering.
D="$(cd "$(dirname "$0")" && pwd)"
export TURING_ROOT="${TURING_ROOT:-$(cd "$D/../.." && pwd)}"
run() { # label cmd...
  local label=$1; shift
  local line=$( "$@" 2>&1 | grep -E "^(LOWERED|FAILED)" | head -1 | sed 's/2305843010213/~/g' | cut -c1-220 )
  echo "$label :: ${line:-NO RESULT}"
}
for f in dyn:plain dyn:sum dyn:min dyn:max dyn:any dyn:masked dyn:field dyn:fieldsum dyn:maskedsum \
         dyn:prodmin dyn:prodsum dyn:prodany dyn:fscale dyn:fprod dyn:fcmp dyn:fmaskmin dyn:vcmp dyn:vmask \
         dyn:wheremin dyn:onesmin dyn:onesxmin dyn:where2 dyn:absmin dyn:fieldmask dyn:fwheremin \
         dyn:cmpany dyn:vcmpany dyn:cmpall \
         dyn:energy dyn:elim1 dyn:elimit dyn:real condstore call:publish call:bound \
         call:anyone call:prodany call:softany call:judgedany call:energy call:sum \
         shadow pi_update guarded_rebind boundary_loop_dt; do
  case $f in
    dyn:*) run "$f" env FORM=${f#dyn:} python -u "$D/repro_dyn_reduce.py";;
    call:*) run "$f" env READ=${f#call:} LOOP=0 python -u "$D/repro_shape_call.py";;
    *) run "$f" python -u "$D/repro_$f.py";;
  esac
done
