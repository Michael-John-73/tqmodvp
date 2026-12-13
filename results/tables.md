# Manuscript tables

We generate these tables from the final aggregate records.

## Table 1. Independent schema-checked rotation test

| Condition | Natural FA | Generated FA | Other FA | WM | ER | Base ER | Base decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Unaltered | 10 | 7 | 4 | 0 | 2997 | 2997 | Pass |
| JPEG quality 85 | 5 | 4 | 8 | 0 | 2991 | 2991 | Pass |
| Resize 75% | 3 | 5 | 7 | 0 | 2998 | 2998 | Pass |
| Rotate 90° | 9 | 7 | 4 | 6 | 2812 | 0 | Fail |
| Crop 90% | 5 | 6 | 6 | 0 | 2997 | 2997 | Pass |
| Gaussian noise | 4 | 7 | 4 | 0 | 2997 | 2997 | Pass |

## Table 2. Receiver-component outcomes

| Population and event | Inputs | Distance | +Logits | Combined | Added | Removed |
| --- | --- | --- | --- | --- | --- | --- |
| Natural negatives, FA | 48000 | 0 | 0 | 2 | 2 | 0 |
| Generated negatives, FA | 48000 | 0 | 0 | 7 | 7 | 0 |
| Other watermark, FA | 31344 | 0 | 0 | 1 | 1 | 0 |
| Marked natural, WM | 48000 | 0 | 0 | 0 | 0 | 0 |
| Marked natural, ER | 48000 | 42353 | 42353 | 42357 | 9 | 5 |

## Table 3. Original-level errors and paired reductions

| Population and event | Originals | Continued | Combined | Distance | Reduction (pp) [simultaneous 95% CI] |
| --- | --- | --- | --- | --- | --- |
| Natural negatives, FA | 3000 | 71 | 2 | 0 | 2.30 [1.23, 3.36] |
| Generated negatives, FA | 3000 | 61 | 4 | 0 | 1.90 [0.91, 2.88] |
| Other watermark, FA | 1959 | 55 | 1 | 0 | 2.76 [1.29, 4.22] |
| Marked natural, WM | 3000 | 26 | 0 | 0 | 0.87 [0.15, 1.59] |

## Table 4. Independent generated-image transfer

| Condition | Public first | Continued | Distance/combined | Decision | ER 95% CI (%) |
| --- | --- | --- | --- | --- | --- |
| Unaltered | 110/0/1,022 | 1/0/1,022 | 0/0/1,022 | Pass | 98.787–99.997 |
| Rotate 90° | 110/84/938 | 1/0/1,022 | 0/0/1,022 | Pass | 98.787–99.997 |
| JPEG quality 60 | 135/2/1,005 | 4/0/1,005 | 0/0/999 | Pass | 95.47–98.88 |
| Crop 90% | 90/0/1,024 | 3/0/1,024 | 0/0/1,024 | Pass | 99.23–100.00 |
| Crop 82.5% | 101/4/978 | 2/0/978 | 0/0/978 | Pass | 92.89–97.40 |
| Crop 75% | 112/49/389 | 3/1/389 | 0/0/281 | Fail | 22.85–32.38 |

## Table 5. Registered paired exact recovery

| Cap | Fixed ER | Scheduled ER | Gains | Losses | Holm p |
| --- | --- | --- | --- | --- | --- |
| 1 | 1921 | 1874 | 0 | 47 | 1.71e-13 |
| 2 | 1976 | 1964 | 0 | 12 | 0.00488 |
| 3–6 (each) | 1999 | 1999 | 0 | 0 | 1 |
