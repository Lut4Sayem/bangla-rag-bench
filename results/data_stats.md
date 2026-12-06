# Data stats

HF train rows dropped for sharing a chunk with test_gold: **191**

## Questions by language

| language | test_gold | dev | train |
| --- | --- | --- | --- |
| bn | 93 | 478 | 5247 |
| en | 107 | 524 | 5763 |

## Questions by subject

| subject | test_gold | dev | train |
| --- | --- | --- | --- |
| ICT | 65 | 330 | 3732 |
| Science | 135 | 672 | 7278 |

## Questions by class_num

| class_num | test_gold | dev | train |
| --- | --- | --- | --- |
| 6 | 45 | 202 | 2169 |
| 7 | 42 | 240 | 2403 |
| 8 | 45 | 205 | 2458 |
| 9 | 68 | 355 | 3980 |

## Length (mean / median / p95)

| split | text | chars | whitespace tokens |
| --- | --- | --- | --- |
| test_gold | question | 48 / 45 / 90 | 8 / 8 / 15 |
| test_gold | chunk | 672 / 776 / 1000 | 112 / 130 / 171 |
| dev | question | 50 / 48 / 85 | 8 / 8 / 15 |
| dev | chunk | 656 / 741 / 1000 | 111 / 123 / 175 |
| train | question | 50 / 48 / 85 | 8 / 8 / 15 |
| train | chunk | 643 / 730 / 1000 | 108 / 121 / 173 |
| corpus | chunk | 645 / 732 / 1000 | 108 / 121 / 173 |

## Corpus size

| language | chunks |
| --- | --- |
| bn | 3222 |
| en | 3494 |
| total | 6716 |

## Answer found in its source chunk

Normalized = Unicode NFC, case-folded, whitespace collapsed.

| split | language | verbatim | normalized |
| --- | --- | --- | --- |
| dev | bn | 39.7% | 43.5% |
| dev | en | 24.4% | 47.3% |
| test_gold | bn | 41.9% | 45.2% |
| test_gold | en | 27.1% | 54.2% |
| train | bn | 39.6% | 44.1% |
| train | en | 27.3% | 47.2% |
| all | bn | 39.7% | 44.1% |
| all | en | 27.1% | 47.4% |

## Duplicate question texts (normalized)

Per split: rows repeating an earlier question in that split.

| scope | count |
| --- | --- |
| test_gold | 0 |
| dev | 0 |
| train | 0 |
| question texts in more than one split | 0 |
