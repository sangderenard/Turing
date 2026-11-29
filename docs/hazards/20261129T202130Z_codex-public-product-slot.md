2026-11-29 PUBLIC PRODUCT SHELL (MEASURED, Windows, base 28b6fa95)

Case 9c7a0a0e, ticket d1f04b8a. The existing authored-page release gate supplies the public product. The feed directs readers to a script-free HTML shell after the instance's separate product origin is configured. Project data is not an input to the shell.

In the central checkout, the guest product HTTP test and authored-pages tests passed (17 passed, 1 deselected). The deselected test exports game pages and the owner holds page builds. JavaScript syntax and Apache Lounge 2.4.58 configuration checks passed. A temporary loopback Apache loaded product-origin.inc against a real test Meowdoku backend. GET returned the baked release's exact bytes (200), the private draft returned 404, the API returned 403, and a product POST returned 403. The response carried the product CSP and no Set-Cookie. The test's temporary SQLite handle delayed directory cleanup until the process exited. The directory was then removed.

Live certificates, cross-host release replication, product-specific browser behavior and a real home/Oracle digest comparison remain to be measured. DNS, running sites and managed services were unchanged.
