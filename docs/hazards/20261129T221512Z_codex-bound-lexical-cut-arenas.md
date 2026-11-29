# Lexical function cuts allocate their own physical graph storage

At base dae29281, each lexical function extraction allocated the full parent BitTensor arena before graph normalization. Eight 8-node/6-edge bodies and a 2-node/1-edge root cut from a 107-node source graph each allocated 82,048 bytes. The parent held 81,920 bytes. After normalization the same function graphs already had small canonical arenas.

The lexical extractor now asks the existing integer allocator to grow each intermediate cut from its normal initial size. The eight bodies used 8,192 bytes each and the root used 4,096. The nine intermediate capacities totaled 69,632 bytes, down from 738,432. The source regression checks node membership and edge attributes during extraction. Ordinary full copies still request parent capacity. The live whole-program bootstrap was pinned to 4fa081d3 when these measurements were made.

Sixteen focused graph and allocator tests passed. On both the clean baseline implementation and the change, the two test_process_subgraph_keeps_its_own_memory_graph parameterizations raised the same missing ingestion identity for input x before their memory assertions. They remain open. The log aggregator currently rejects the pre-existing name 20261109T_material-library-paused-checkpoint.md, so the newest entries were read directly.
