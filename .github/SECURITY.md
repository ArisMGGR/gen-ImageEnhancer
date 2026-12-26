# Security Policy

## Reporting a vulnerability

Please **do not** open a public issue for a security problem.

Report it through GitHub's private vulnerability reporting: go to the
[Security tab](https://github.com/ArisMGGR/gen-ImageEnhancer/security/advisories/new)
and open a draft advisory. That keeps the report private until a fix is out.

This is a hobby project maintained by one person; expect a reply within a week.

A useful report says what an attacker can do, not just what looks wrong: the
affected version or commit, the steps to reproduce, and the impact you think it
has. Proof-of-concept code is welcome.

## Supported versions

Only the latest commit on `main` is supported.

## Out of scope

- Model files you add to `models/` yourself. Only the models listed in
  `core/models.py` are downloaded by the installer, and each is checked against
  a pinned SHA-256 hash; files you add by hand are your own responsibility.
- Images crafted to crash the image decoders (Pillow, Qt). Report those to the
  upstream project; the app only opens images you choose yourself.
- Findings that require an attacker to already have write access to the project
  folder or to your Windows user account.
- See the Limitations section of the [README](../README.md).
