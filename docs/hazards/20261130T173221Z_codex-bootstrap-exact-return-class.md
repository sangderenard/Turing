# 2026-11-30 — DIRECT CALL RESULTS KEEP THE EXACT RETURN DECLARATION

Windows service Python 3.11.18, candidate base 4b074a59. The integrated
one-worker bootstrap at fc2a639b finished 940/940 lexical graphs, then
failed in release planning after 7.625 s. IdentityBook.spill_pages value 3
held SpillResult/1 and proposed src.compiler.identity_spill.SpillResult/1
at the same address 499. Receipt E:/SpeakToMe/temp/bsr1130c/product/compartment.json,
stream line 283213, process exit 1.

A bounded projected SpillResult and direct forwarder reproduced the same
class disagreement. A temporary book trace recorded the first bare result
in propagate_returned_receiver_types with only the call and address as
causes. Lexical expression reduction repeated the bare fact. The source
function already had its exact return annotation and class declaration.

A resolved direct Name call with a cached class now reads the existing
declared-return resolver. When its exact class declaration is current
and represented in Map IR, the result uses the identity of that map
entry and cites the annotation and declaration. The constructor result
therefore agrees with the annotation and the call address stays exact.
Local classes retain the identity already in Map IR.

The projected, source-local, and distinct-return refusal controls passed
3/3 in 4.70 s. All 12 class-record tests passed. Two prior returned-receiver
and lexical method-binding controls passed in 1.47 s. Three adjacent
topk checks failed when they tried to write through packed CellsView.
All three exceptions reproduced on clean candidate base 4b074a59
(21.61 s), and independently on fc2a639b (15.69 s). Whole bootstrap after
this change and native installation remain unverified.
