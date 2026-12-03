# instance-change: failed

- **Outcome:** failed, exit code 7, state `completed`
- **Run:** `20261108T020000Z-a1b2c3d4`, started 2026-11-08T02:00:00Z, took 95.3 s
- **Assertions:** 1 passed, 1 failed, 1 blocked of 3
- **Evidence:** 2 files listed in `report.json`, 1 sensitive; 1 sensitive file removed at the end

## Failed assertions

| Boot | Assertion | Status | Expected | Observed | Reason |
| --- | --- | --- | --- | --- | --- |
| `changed-instance` | `marker` (file) | failed | `{"exists": true}` | `{"content": "a\|b"}` | content differs |
| `changed-instance` | `pkg` (package-installed) | blocked (optional) | `{"installed": true}` | `null` | transport lost |

## Boots

| # | Boot | Instance ID | cloud-init | Assertions | QEMU stop |
| --- | --- | --- | --- | --- | --- |
| 1 | `first-boot` | `i-1` | done | 1/1 passed | exited |
| 2 | `changed-instance` | `i-2` | degraded, 1 error: cloud-init finished with errors | 0/2 passed | exited |

- `changed-instance` booted with fault `malformed-cloud-config` on `user-data`

## Diagnostics

- `first-boot`: 1 of 2 collected
  - `journal` unavailable: journalctl is not installed
- `changed-instance`: none collected

## cloud-init timings

The total, every stage, and the 5 slowest modules of each boot; `report.json` has every metric.

| Boot | Step | Kind | Seconds | Result |
| --- | --- | --- | ---: | --- |
| `first-boot` | `total` | total | 3.000 |  |
| `first-boot` | `init-local` | stage | 0.500 | SUCCESS |
| `first-boot` | `modules-final/config-scripts-user` | module | 0.200 | SUCCESS |

## Warnings

- could not remove transient/: busy

## Reproduce

- **Scenario:** `instance-change` from `/work/instance-change.yaml`, SHA-256 `aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa`
- **Image:** SHA-256 `bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb`, 123 bytes, from `https://cloud-images.ubuntu.com/noble/current/noble.img`; checksum verified, signature authenticated by `ABCD1234`
- **Network mode:** `restricted`
- **Producer:** cloud-boot 0.1.0
- **Host:** Linux 6.8.0-49-generic (x86_64), Ubuntu 24.04.1 LTS, Python 3.12.3
- **Configuration:** built-in defaults, except
  - `cpus` = `4` from project
  - `image_base_url` = `"https://mirror.example/"` from cli
