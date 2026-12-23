# Security policy

## Reporting a vulnerability

Please do not report a security problem in a public issue. Report it privately through GitHub's
private vulnerability reporting instead: on the repository's
[Security tab](https://github.com/jankoettgen/lime_apt/security), choose **Report a vulnerability**,
or go directly to <https://github.com/jankoettgen/lime_apt/security/advisories/new>. Only the
maintainers see the report, and we answer there.

Please describe what is affected (version from Help → About LIME, the file or input involved) and
how to reproduce it. Do not attach measured data; a small made-up file that shows the problem is
enough.

## Supported versions

Only the latest release is supported: security fixes go into the next version, not into older ones.

## Scope

LIME is a desktop program that reads files you open (`.epos`, `.rrng`, `.limecompare` sessions)
and stores its settings and logs locally. It has no network service. Relevant are, for example,
files crafted so that opening them runs code or writes outside the folder chosen.
