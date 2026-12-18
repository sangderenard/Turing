# The house's code, taken off the shell (2026-12-18)

These files were the game shell's house: the map machine that assembled the house's racks, boards, cables and
clocks on Nodus, the scene, the view and its frame loop, the Blueprint machine, the view rack, house power, the route
trace and the window's exposure shader. The shell (machine_shell.cpp) is a system proxy and builds none of it.

They are kept here, out of the shell's build, while each system moves into Nodus: the rows in ../machines/ restore
their configuration from their saved state and load as Nodus plugins, the export writes the house as a Nodus bench,
and Nodus builds it. Nothing here is compiled now.
