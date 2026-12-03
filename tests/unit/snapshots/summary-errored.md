# basic-boot: error (failed)

- **Outcome:** error, exit code 4, state `failed`
- **Run:** `20261108T020000Z-a1b2c3d4`, started 2026-11-08T02:00:00Z, took 2.0 s
- **Assertions:** 1 blocked of 1
- **Evidence:** 1 file listed in `report.json`, 0 sensitive

## Failure

`seed-build-failed` during preparation, exit code 4: cannot build the seed

**Next step:** check the scenario's payload files

- `path`: `"/work/user-data"`

## Failed assertions

| Boot | Assertion | Status | Expected | Observed | Reason |
| --- | --- | --- | --- | --- | --- |
| `boot` | `marker` (file) | blocked | `{"exists": true}` | `null` | not run: cannot build the seed |

## Boots

| # | Boot | Instance ID | cloud-init | Assertions | QEMU stop |
| --- | --- | --- | --- | --- | --- |
| 1 | `boot` | `i-1` | not observed | 0/1 passed | not recorded |

## Diagnostics

- `boot`: none collected

## cloud-init timings

No timings were recorded.

## Reproduce

- **Scenario:** `basic-boot` from `/s.yaml`, SHA-256 `0000000000000000000000000000000000000000000000000000000000000000`
- **Image:** not resolved
- **Network mode:** `nat`
- **Producer:** cloud-boot 0.1.0
- **Host:** Linux 6.8.0 (x86_64), distribution unknown, Python 3.12.3
- **Configuration:** not recorded
