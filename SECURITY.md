# Security

Please report vulnerabilities privately through **Security → Report a vulnerability** on the GitHub
repository, not in a public issue.

The dashboard has no authentication. It listens on this computer only and rejects requests from other websites.
Any program running under your account can still use it.

`build-gguf` downloads a pinned llama.cpp release and checks its SHA-256. The converter's Python packages are
version-constrained by llama.cpp but not hash-locked.
