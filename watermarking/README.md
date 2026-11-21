# watermarking

Invisible image watermarks, built step by step for a three-part blog series.

| Part | What | Code |
|---|---|---|
| 1. Hide | LSB and DCT from scratch; `invisible-watermark` and Adobe TrustMark from packages | `part1_classic/` |
| 2. Learn to hide | our own encoder / noise layer / decoder (planned) | `part2_learned/` |
| 3. Seek | spotting a watermark without the key (planned) | `part3_steganalysis/` |

Every method hides the same 32-bit message (`CAFE`) in the same photo (`skimage.data.coffee()`,
CC0), goes through the same everyday edits (`common/attacks.py`), and is scored on how many bits
come back (`common/scorecard.py`).

```bash
uv sync
uv run pytest                               # round-trip tests
uv run python -m part1_classic.run_part1    # every Part 1 figure + figures/p1_scorecard.csv
```

TrustMark downloads its model (a few hundred MB) on first use.

Only our own watermarks and open-source ones applied by us are tested here. Nothing in this
repo tries to detect or remove any company's watermark on their images.
