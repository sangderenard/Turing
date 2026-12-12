def root(x: float) -> float:
    reasons = []
    if x > 1.0:
        reasons.append(1)
    if x > 3.0:
        reasons.append(2)
    floor_reasons = ()
    if x > 2.0:
        floor_reasons = tuple(reasons)
    return 1.0 + float(len(floor_reasons))
# INPUTS [{'x':0.5},{'x':1.5},{'x':2.5},{'x':3.5}]
