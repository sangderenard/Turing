# PCRE2 10.50

Source [upstream release](https://github.com/PCRE2Project/pcre2/releases/tag/pcre2-10.50).
The SHA-256 of `pcre2-10.50.tar.gz` is
`6b82c13aec938cc8187e31d067277160ebd2262524c3ecd2dbf392511d623e4d`.
The release archive was checked against the publisher's digest.

The `pcre2` directory contains the unmodified `src`, `cmake` and `deps`
trees, upstream CMake project, pkg-config and pcre2-config templates,
authors, licence, README, release notes, changelog, security policy,
support lifecycle and build notes. The upstream documentation and test
corpus are omitted. Build only the library with CMake, outside the tree.
Both Turing and Nodus use the 8-bit static library with Unicode support.
No system PCRE2 installation or Python library is required.

Retain [the upstream notices](pcre2/LICENCE.md) with redistributed
artifacts. See also [the CMake script notices](pcre2/cmake/COPYING-CMAKE-SCRIPTS).
