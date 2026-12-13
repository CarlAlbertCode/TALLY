## Transition structure and fresh sequence errors

| checkpoint | arm | rule | K | structure recovered | L2048 errors | L131072 errors (tail) | agree teacher @2048 | tokens | extraction s | storage bytes | inference s / 131k seq |
| --- | --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| A7 s12301 | teacher | -- | -- | -- | 3,310 | 1,912,096 (1021) | 1.0000 | -- | -- | -- | -- |
| A7 s12301 | internal | relative | 2520 | yes | 36 | 677 (0) | 0.9749 | 0.27M | 119 | 1,603,973 | 0.13 |
| A7 s12301 | internal | k1b | 2520 | yes | 36 | 677 (0) | 0.9749 | 0.27M | 119 | 1,603,973 | 0.13 |
| A7 s12301 | robust | relative | -- | **no** (no table selected) | -- | -- | -- | 44.17M | 167 | -- | -- |
| A7 s12301 | robust | k1b | -- | **no** (no table selected) | -- | -- | -- | 44.17M | 167 | -- | -- |
| A7 s12301 | faithful | relative | -- | **no** (no table selected) | -- | -- | -- | 61.47M | 55 | -- | -- |
| A7 s12301 | faithful | k1b | -- | **no** (no table selected) | -- | -- | -- | 61.47M | 55 | -- | -- |
| A7 s12302 | teacher | -- | -- | -- | 17,886 | 2,023,892 (1024) | 1.0000 | -- | -- | -- | -- |
| A7 s12302 | internal | relative | 2520 | yes | 109 | 1,649 (0) | 0.8639 | 0.23M | 122 | 1,603,973 | 0.13 |
| A7 s12302 | internal | k1b | 2520 | yes | 109 | 1,649 (0) | 0.8639 | 0.23M | 122 | 1,603,973 | 0.13 |
| A7 s12302 | robust | relative | -- | **no** (no table selected) | -- | -- | -- | 44.17M | 19 | -- | -- |
| A7 s12302 | robust | k1b | -- | **no** (no table selected) | -- | -- | -- | 44.17M | 19 | -- | -- |
| A7 s12302 | faithful | relative | -- | **no** (no table selected) | -- | -- | -- | 44.17M | 21 | -- | -- |
| A7 s12302 | faithful | k1b | -- | **no** (no table selected) | -- | -- | -- | 44.17M | 21 | -- | -- |
| A7 s12303 | teacher | -- | -- | -- | 26,499 | 2,011,563 (1024) | 1.0000 | -- | -- | -- | -- |
| A7 s12303 | internal | relative | 2520 | yes | 265 | 6,630 (5) | 0.7982 | 0.23M | 88 | 1,603,973 | 0.13 |
| A7 s12303 | internal | k1b | -- | **no** (no table selected) | -- | -- | -- | 0.23M | 17 | -- | -- |
| A7 s12303 | robust | relative | -- | **no** (no table selected) | -- | -- | -- | 44.17M | 19 | -- | -- |
| A7 s12303 | robust | k1b | -- | **no** (no table selected) | -- | -- | -- | 44.17M | 19 | -- | -- |
| A7 s12303 | faithful | relative | -- | **no** (no table selected) | -- | -- | -- | 44.17M | 19 | -- | -- |
| A7 s12303 | faithful | k1b | -- | **no** (no table selected) | -- | -- | -- | 44.17M | 19 | -- | -- |
| A5 s12301 | teacher | -- | -- | -- | 0 | 1,528,864 (953) | 1.0000 | -- | -- | -- | -- |
| A5 s12301 | internal | relative | 60 | yes | 0 | 0 (0) | 1.0000 | 0.30M | 13 | 571,269 | 0.11 |
| A5 s12301 | internal | k1b | 60 | yes | 0 | 0 (0) | 1.0000 | 0.30M | 13 | 571,269 | 0.11 |
| A5 s12301 | robust | relative | 60 | yes | 0 | 0 (0) | 1.0000 | 20.74M | 18 | 960 | 0.01 |
| A5 s12301 | robust | k1b | 60 | yes | 0 | 0 (0) | 1.0000 | 20.74M | 18 | 960 | 0.01 |
| A5 s12301 | faithful | relative | 60 | yes | 0 | 0 (0) | 1.0000 | 20.74M | 7 | 960 | 0.01 |
| A5 s12301 | faithful | k1b | 60 | yes | 0 | 0 (0) | 1.0000 | 20.74M | 7 | 960 | 0.01 |
| A5 s12302 | teacher | -- | -- | -- | 1,627 | 1,867,578 (1024) | 1.0000 | -- | -- | -- | -- |
| A5 s12302 | internal | relative | 60 | yes | 0 | 0 (0) | 0.9876 | 0.27M | 12 | 571,269 | 0.11 |
| A5 s12302 | internal | k1b | 60 | yes | 0 | 0 (0) | 0.9876 | 0.27M | 12 | 571,269 | 0.11 |
| A5 s12302 | robust | relative | 60 | yes | 0 | 0 (0) | 0.9876 | 20.74M | 8 | 960 | 0.01 |
| A5 s12302 | robust | k1b | 60 | yes | 0 | 0 (0) | 0.9876 | 20.74M | 8 | 960 | 0.01 |
| A5 s12302 | faithful | relative | 60 | yes | 0 | 0 (0) | 0.9876 | 20.74M | 7 | 960 | 0.01 |
| A5 s12302 | faithful | k1b | 60 | yes | 0 | 0 (0) | 0.9876 | 20.74M | 7 | 960 | 0.01 |
| A5 s12303 | teacher | -- | -- | -- | 117 | 1,707,888 (978) | 1.0000 | -- | -- | -- | -- |
| A5 s12303 | internal | relative | 60 | yes | 0 | 6 (0) | 0.9991 | 0.27M | 13 | 571,269 | 0.11 |
| A5 s12303 | internal | k1b | 60 | yes | 0 | 6 (0) | 0.9991 | 0.27M | 13 | 571,269 | 0.11 |
| A5 s12303 | robust | relative | 60 | yes | 0 | 0 (0) | 0.9991 | 20.74M | 9 | 960 | 0.01 |
| A5 s12303 | robust | k1b | 60 | yes | 0 | 0 (0) | 0.9991 | 20.74M | 9 | 960 | 0.01 |
| A5 s12303 | faithful | relative | 60 | yes | 0 | 0 (0) | 0.9991 | 20.74M | 8 | 960 | 0.01 |
| A5 s12303 | faithful | k1b | 60 | yes | 0 | 0 (0) | 0.9991 | 20.74M | 8 | 960 | 0.01 |
| A6 s12301 | teacher | -- | -- | -- | 257 | 1,755,461 (1018) | 1.0000 | -- | -- | -- | -- |
| A6 s12301 | internal | relative | 360 | yes | 0 | 4,482 (5) | 0.9980 | 0.27M | 15 | 686,213 | 0.11 |
| A6 s12301 | internal | k1b | 360 | yes | 0 | 4,482 (5) | 0.9980 | 0.27M | 15 | 686,213 | 0.11 |
| A6 s12301 | robust | relative | 360 | yes | 0 | 0 (0) | 0.9980 | 30.93M | 30 | 7,200 | 0.01 |
| A6 s12301 | robust | k1b | 360 | yes | 0 | 0 (0) | 0.9980 | 30.93M | 30 | 7,200 | 0.01 |
| A6 s12301 | faithful | relative | 360 | yes | 0 | 0 (0) | 0.9980 | 30.93M | 11 | 7,200 | 0.01 |
| A6 s12301 | faithful | k1b | 360 | yes | 0 | 0 (0) | 0.9980 | 30.93M | 11 | 7,200 | 0.01 |
| A6 s12302 | teacher | -- | -- | -- | 87 | 1,787,314 (1024) | 1.0000 | -- | -- | -- | -- |
| A6 s12302 | internal | relative | 360 | yes | 0 | 12 (0) | 0.9993 | 0.27M | 16 | 686,213 | 0.11 |
| A6 s12302 | internal | k1b | 360 | yes | 0 | 12 (0) | 0.9993 | 0.27M | 16 | 686,213 | 0.11 |
| A6 s12302 | robust | relative | 360 | yes | 0 | 0 (0) | 0.9993 | 30.93M | 13 | 7,200 | 0.01 |
| A6 s12302 | robust | k1b | 360 | yes | 0 | 0 (0) | 0.9993 | 30.93M | 13 | 7,200 | 0.01 |
| A6 s12302 | faithful | relative | 360 | yes | 0 | 0 (0) | 0.9993 | 30.93M | 11 | 7,200 | 0.01 |
| A6 s12302 | faithful | k1b | 360 | yes | 0 | 0 (0) | 0.9993 | 30.93M | 11 | 7,200 | 0.01 |
| A6 s12303 | teacher | -- | -- | -- | 52 | 1,645,093 (1010) | 1.0000 | -- | -- | -- | -- |
| A6 s12303 | internal | relative | 360 | yes | 0 | 441 (0) | 0.9996 | 0.30M | 14 | 686,213 | 0.11 |
| A6 s12303 | internal | k1b | 360 | yes | 0 | 441 (0) | 0.9996 | 0.30M | 14 | 686,213 | 0.11 |
| A6 s12303 | robust | relative | 360 | yes | 0 | 0 (0) | 0.9996 | 30.93M | 13 | 7,200 | 0.01 |
| A6 s12303 | robust | k1b | 360 | yes | 0 | 0 (0) | 0.9996 | 30.93M | 13 | 7,200 | 0.01 |
| A6 s12303 | faithful | relative | 360 | yes | 0 | 0 (0) | 0.9996 | 30.93M | 11 | 7,200 | 0.01 |
| A6 s12303 | faithful | k1b | 360 | yes | 0 | 0 (0) | 0.9996 | 30.93M | 11 | 7,200 | 0.01 |

## Verdicts

* NT1 (controls recovered by the robust arm, both rules): PASS
* NT2 (faithful WL* over budget on all three A7): PASS
* A7 recovered, relative rule: {'internal': 3, 'robust': 0, 'faithful': 0}   K1b rule: {'internal': 2, 'robust': 0, 'faithful': 0}
* NT3 (robust matches internal on A7, relative rule): FAIL
* Decision: internal retains a structural selection advantage on A7; this does not imply correct outputs

## Selected structure and output audit

| checkpoint | arm | structure | all outputs | zero errors at 131072 |
| --- | --- | --- | --- | --- |
| a7 s12301 | internal_relative | True | not checked | False |
| a7 s12302 | internal_relative | True | not checked | False |
| a7 s12303 | internal_relative | True | not checked | False |
| a5 s12301 | internal_relative | True | not checked | True |
| a5 s12302 | internal_relative | True | not checked | True |
| a5 s12303 | internal_relative | True | not checked | False |
| a6 s12301 | internal_relative | True | not checked | False |
| a6 s12302 | internal_relative | True | not checked | False |
| a6 s12303 | internal_relative | True | not checked | False |
| a7 s12301 | faithful_relative | False | not checked | False |
| a7 s12302 | faithful_relative | False | not checked | False |
| a7 s12303 | faithful_relative | False | not checked | False |
| a5 s12301 | faithful_relative | True | True | True |
| a5 s12302 | faithful_relative | True | True | True |
| a5 s12303 | faithful_relative | True | True | True |
| a6 s12301 | faithful_relative | True | True | True |
| a6 s12302 | faithful_relative | True | True | True |
| a6 s12303 | faithful_relative | True | True | True |
| a7 s12301 | robust_wide_relative | False | False | False |
| a7 s12302 | robust_wide_relative | True | False | False |
| a7 s12303 | robust_wide_relative | False | False | False |
| a5 s12301 | robust_wide_relative | True | True | True |
| a5 s12302 | robust_wide_relative | True | True | True |
| a5 s12303 | robust_wide_relative | True | True | True |
| a6 s12301 | robust_wide_relative | True | True | True |
| a6 s12302 | robust_wide_relative | True | True | True |
| a6 s12303 | robust_wide_relative | True | True | True |
Geometry keeps the neural decoder; its structure score alone does not certify deployed answers.
Black box task correctness requires the correct start, all transitions and all state outputs.

## Amendment R1 -- the robust arm without the confidence gate (beside the frozen result, not in place of it)

| checkpoint | rule | K | structure recovered | L2048 errors | L131072 errors (tail) | agree teacher @2048 | tokens | extraction s | storage bytes |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| A7 s12301 | relative | 2590 | **no** | 349 | 5,818 (0) | 0.9722 | 60.98M | 99 | 62,160 |
| A7 s12301 | k1b | 3854 | **no** | 10 | 160,772 (192) | 0.9747 | 60.98M | 99 | 92,496 |
| A7 s12302 | relative | 2528 | **no** | 180 | 2,565 (0) | 0.8627 | 55.66M | 48 | 60,672 |
| A7 s12302 | k1b | -- | **no** (no table selected) | -- | -- | -- | 55.66M | 48 | -- |
| A7 s12303 | relative | 2553 | **no** | 750 | 10,589 (5) | 0.7957 | 65.93M | 63 | 61,272 |
| A7 s12303 | k1b | -- | **no** (no table selected) | -- | -- | -- | 65.93M | 63 | -- |
| A5 s12301 | relative | 60 | yes | 0 | 0 (0) | 1.0000 | 20.74M | 8 | 960 |
| A5 s12301 | k1b | 60 | yes | 0 | 0 (0) | 1.0000 | 20.74M | 8 | 960 |
| A5 s12302 | relative | 60 | yes | 0 | 0 (0) | 0.9876 | 20.74M | 8 | 960 |
| A5 s12302 | k1b | 60 | yes | 0 | 0 (0) | 0.9876 | 20.74M | 8 | 960 |
| A5 s12303 | relative | 60 | yes | 0 | 0 (0) | 0.9991 | 20.74M | 8 | 960 |
| A5 s12303 | k1b | 60 | yes | 0 | 0 (0) | 0.9991 | 20.74M | 8 | 960 |
| A6 s12301 | relative | 360 | yes | 0 | 0 (0) | 0.9980 | 30.93M | 13 | 7,200 |
| A6 s12301 | k1b | 360 | yes | 0 | 0 (0) | 0.9980 | 30.93M | 13 | 7,200 |
| A6 s12302 | relative | 360 | yes | 0 | 0 (0) | 0.9993 | 30.93M | 13 | 7,200 |
| A6 s12302 | k1b | 360 | yes | 0 | 0 (0) | 0.9993 | 30.93M | 13 | 7,200 |
| A6 s12303 | relative | 360 | yes | 0 | 0 (0) | 0.9996 | 30.93M | 13 | 7,200 |
| A6 s12303 | k1b | 360 | yes | 0 | 0 (0) | 0.9996 | 30.93M | 13 | 7,200 |

* R1a (controls recovered, both rules): PASS
* A7 recovered, relative rule: amended 0 / internal 3   (K1b rule, amended: 0)
* R1b (amended arm matches internal on A7, relative rule): FAIL

## Amendment R2 -- the gate-free arm with the rho grid extended to 0.6 (beside the frozen result, not in place of it)

| checkpoint | rule | K | structure recovered | L2048 errors | L131072 errors (tail) | agree teacher @2048 | tokens | extraction s | storage bytes |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| A7 s12301 | relative | 2590 | **no** | 349 | 5,818 (0) | 0.9722 | 61.27M | 48 | 62,160 |
| A7 s12301 | k1b | 3854 | **no** | 10 | 160,772 (192) | 0.9747 | 61.27M | 48 | 92,496 |
| A7 s12302 | relative | 2520 | yes | 180 | 2,565 (0) | 0.8627 | 55.87M | 43 | 60,480 |
| A7 s12302 | k1b | -- | **no** (no table selected) | -- | -- | -- | 55.87M | 43 | -- |
| A7 s12303 | relative | 2553 | **no** | 750 | 10,589 (5) | 0.7957 | 66.23M | 52 | 61,272 |
| A7 s12303 | k1b | -- | **no** (no table selected) | -- | -- | -- | 66.23M | 52 | -- |
| A5 s12301 | relative | 60 | yes | 0 | 0 (0) | 1.0000 | 20.74M | 9 | 960 |
| A5 s12301 | k1b | 60 | yes | 0 | 0 (0) | 1.0000 | 20.74M | 9 | 960 |
| A5 s12302 | relative | 60 | yes | 0 | 0 (0) | 0.9876 | 20.74M | 9 | 960 |
| A5 s12302 | k1b | 60 | yes | 0 | 0 (0) | 0.9876 | 20.74M | 9 | 960 |
| A5 s12303 | relative | 60 | yes | 0 | 0 (0) | 0.9991 | 20.74M | 9 | 960 |
| A5 s12303 | k1b | 60 | yes | 0 | 0 (0) | 0.9991 | 20.74M | 9 | 960 |
| A6 s12301 | relative | 360 | yes | 0 | 0 (0) | 0.9980 | 30.93M | 14 | 7,200 |
| A6 s12301 | k1b | 360 | yes | 0 | 0 (0) | 0.9980 | 30.93M | 14 | 7,200 |
| A6 s12302 | relative | 360 | yes | 0 | 0 (0) | 0.9993 | 30.93M | 14 | 7,200 |
| A6 s12302 | k1b | 360 | yes | 0 | 0 (0) | 0.9993 | 30.93M | 14 | 7,200 |
| A6 s12303 | relative | 360 | yes | 0 | 0 (0) | 0.9996 | 30.93M | 14 | 7,200 |
| A6 s12303 | k1b | 360 | yes | 0 | 0 (0) | 0.9996 | 30.93M | 14 | 7,200 |
  A7 s12301 per rho: 0.02: 3085  0.05: 3854  0.1: 2809  0.2: 2590  0.3: 2533  0.4: 2520 STRUCTURE  0.5: 2520 STRUCTURE  0.6: 2520 STRUCTURE
  A7 s12302 per rho: 0.02: 3386  0.05: 2868  0.1: 2654  0.2: 2551  0.3: 2528  0.4: 2520 STRUCTURE  0.5: 2520 STRUCTURE  0.6: 2520 STRUCTURE
  A7 s12303 per rho: 0.02: 5140  0.05: 3615  0.1: 2820  0.2: 2607  0.3: 2553  0.4: 2532  0.5: 2520 STRUCTURE  0.6: 2520 STRUCTURE

* R2a (controls recovered, both rules): PASS
* A7 recovered, relative rule: amended 1 / internal 3   (K1b rule, amended: 0)
* R2b (amended arm matches internal on A7, relative rule): FAIL
* R2c (some rho recovers each A7 transition structure): [True, True, True]
