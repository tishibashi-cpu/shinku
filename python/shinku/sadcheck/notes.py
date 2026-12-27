"""Usage notes for SAD that are not bugs but often cause wrong comparisons."""

USAGE_NOTES = [
    ("RADCOD",
     "RADCOD is off by default, so Emittance[] uses the closed orbit at delta = 0 "
     "and ignores the sawtooth orbit. Add 'RADCOD;' (and 'EMITDIVB=100;' so that "
     "the excitation in a bend is not lumped at its exit) when comparing with "
     "codes that use the radiating closed orbit."),
    ("OFFSET markers",
     "A marker with OFFSET carries radiation: tracking element by element "
     "(TrackParticles[{i,b},i+1]) or putting a Region boundary on such a marker "
     "gives wrong per-element values. Track over whole sections instead."),
    ("EX vs PEX",
     "Twiss EX is the normal-mode dispersion; compare PEX with the dispersion of "
     "other codes when there is coupling."),
    ("Element names",
     "Change element parameters with Element[key, name] using the names from "
     "Element[\"NAME\",\"*\"]; names with a '.1' suffix from LINE[\"NAME\"] have "
     "no effect."),
]
