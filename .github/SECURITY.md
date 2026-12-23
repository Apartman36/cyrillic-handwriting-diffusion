# Security Policy

## Supported Versions

Only the latest release on `main` receives security fixes and updates:

| Version | Supported |
| ------- | --------- |
| `0.1.x` (`main`) | Yes |

## Security Model & Protections

- **Safe checkpoint deserialization:** All PyTorch checkpoints are loaded with `torch.load(..., map_location="cpu", weights_only=True)` and validated structurally before state loading.
- **Verified upstream weights:** `scripts/download_base_weights.py` fetches the pretrained base weights exclusively over HTTPS from a commit-pinned upstream URL, enforces a bounded download size, and verifies the SHA-256 digest before atomically moving the file into place.
- **Path containment:** Manifests, OCR caches, dataset JSON splits, and rendered word-mask indexes (`index.json`) are resolved strictly inside their configured base directories, rejecting absolute paths and `..` traversal sequences.
- **Endpoint validation:** `chw-transcribe` accepts only `http://` and `https://` endpoints with explicit network hosts, disables implicit system proxy interception for local VLM servers, and reads credentials from environment variables (`LM_API_TOKEN` / `OPENAI_API_KEY`) rather than committing them to disk.

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately via GitHub Private Vulnerability Reporting rather than opening a public issue:

- **Private Advisory Form:** https://github.com/Apartman36/cyrillic-handwriting-diffusion/security/advisories/new
- **Published Advisories:** https://github.com/Apartman36/cyrillic-handwriting-diffusion/security/advisories

When reporting, please include:

- Step-by-step reproduction details or proof of concept
- Affected module or CLI command (`chw-slice-lines`, `chw-transcribe`, `chw-prepare`, `chw-personalize`, `chw-generate`, `chw-render`, `chw-compare`, or `scripts/download_base_weights.py`)
- Python, PyTorch, and OS versions, plus relevant CLI flags

## Response Timeline & Coordinated Disclosure Policy

- **Initial acknowledgement:** within **48 hours** of receipt
- **Triage & severity assessment:** within **5 business days**
- **Coordinated disclosure window:** **90 days** from the initial report, or earlier by mutual agreement once a fix is published
- **Remediation:** Confirmed vulnerabilities are patched privately via GitHub Security Advisories, merged into `main`, and credited to the reporter upon request
