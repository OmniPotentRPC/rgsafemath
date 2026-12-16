# Security Policy

rgsafemath takes security vulnerabilities in the numerical library and its language bindings seriously.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Report vulnerabilities privately:

- **Primary:** [GitHub Security Advisories](https://github.com/OmniPotentRPC/rgsafemath/security/advisories/new)
- **Fallback:** `rgoswami@ieee.org`

Include as much of the following as you can:

- Affected repository version or tag (`vX.Y.Z` or commit SHA)
- Clear reproduction steps or a minimal proof of concept
- Observed impact and any suggested mitigation

## Response Targets

- **Acknowledgment:** within **2 business days**
- **Initial triage and severity assessment:** within **5 business days**
- **Critical / High vulnerabilities:** patched, tagged (`security(...)`), and released as a top priority
- **Medium / Low vulnerabilities:** scheduled into the next maintenance release and documented in `CHANGELOG.md`

## Supported Versions

Security fixes are released on the latest `vX.Y.Z` tag on `main`. Please upgrade to the latest release before reporting issues already addressed in `CHANGELOG.md`.

## Safe Harbor

Good-faith security research that avoids degrading service availability, exfiltrating other users' data, or violating privacy will not face legal action from the maintainers.
