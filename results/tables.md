Tokens per model step, 2 draft tokens (thinking off / on):

|  | Kazakh | Russian | English |
| --- | --- | --- | --- |
| n-gram (no head) | 1.08 / 1.17 | 1.06 / 1.16 | 1.05 / 1.14 |
| copied head | 1.33 / 1.77 | 1.65 / 1.91 | 2.01 / 2.05 |
| trained head | 1.81 / 2.06 | 1.99 / 2.09 | 2.04 / 2.08 |
| original Qwen, own head | 1.91 / 2.14 | 1.98 / 2.15 | 2.08 / 2.18 |

One-user speed-up over no speculation (thinking off / on):

|  | Kazakh | Russian | English |
| --- | --- | --- | --- |
| copied head | 0.91x / 1.19x | 1.14x / 1.28x | 1.38x / 1.37x |
| trained head | 1.25x / 1.38x | 1.36x / 1.40x | 1.39x / 1.40x |
| original Qwen, own head | 1.31x / 1.44x | 1.38x / 1.44x | 1.46x / 1.47x |

Kazakh speed-up by number of users, trained head (thinking off / on):

| draft tokens | 1 user | 4 users | 16 users | 32 users | 64 users |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.21x / 1.26x | 1.18x / 1.19x | 1.37x / 1.36x | 1.17x / 1.15x | 1.03x / 1.04x |
| 2 | 1.25x / 1.38x | 1.20x / 1.31x | 1.34x / 1.48x | 1.05x / 1.14x | 0.90x / 1.01x |
| 3 | 1.18x / 1.37x | 1.15x / 1.30x | 1.24x / 1.42x | 0.96x / 1.11x | 0.77x / 0.88x |
