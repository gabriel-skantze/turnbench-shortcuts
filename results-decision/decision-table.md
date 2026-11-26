# Decision-point table (dev; held-out over 200 19/19 splits)

| | EOT +0 (silence >= 0.2 s) | EOT +200 (silence >= 0.2 s) | EOT +500 (silence >= 0.5 s) | INT +0 | INT +200 | INT +500 |
|---|---|---|---|---|---|---|
| items | 373/499 | 373/499 | 201/261 | 333/3293 | 333/3191 | 311/2825 |
| no model | 0.575 | 0.575 | 0.556 | 0.528 | 0.531 | 0.539 |
| Binary VAD, last 0.5 s | 0.517 | 0.630 | 0.563 | 0.571 | 0.572 | 0.726 |
| Binary VAD, last 5 s | 0.664 | 0.713 | 0.687 | 0.595 | 0.596 | 0.735 |
| Probabilistic VAD, last 0.5 s | 0.543 | 0.699 | 0.664 | 0.593 | 0.751 | 0.804 |
| Probabilistic VAD, last 5 s | 0.673 | 0.741 | 0.706 | 0.623 | 0.752 | 0.795 |
| VAP | 0.734 | 0.803 | 0.817 | 0.604 | 0.760 | 0.873 |
| VAP + probabilistic VAD, last 5 s | 0.743 | 0.815 | 0.826 | 0.637 | 0.785 | 0.879 |
| VAP, balanced accuracy | 0.673 | 0.737 | 0.724 | 0.579 | 0.731 | 0.810 |
