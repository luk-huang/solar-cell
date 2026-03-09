## Things to compare:

How
Shunt resistance
series resistance 
saturation current, 
n_ideality,
P_max, 
efficiency, 
FF
I_sc


to vary with W and N

## 
W = finger (grid line) width on the front metal contact.
It comes from aW[n] and is assigned to mysolar.linewidth (units are almost certainly µm in a mask layout context).

N = number of fingers (how many parallel grid lines).
It comes from aN[n] and is assigned to mysolar.linecount.

Bigger N or bigger W → lower grid resistance / lower effective series resistance (better current collection)

But bigger N or W → more metal coverage (more shadowing) → lower J_sc

### Mapping: D0–D14 → (W, N)

Using your arrays :

| Cell ID |  n | W = aW[n] (µm) | N = aN[n] |
| ------- | -: | -------------: | --------: |
| D0      |  0 |            204 |        20 |
| D1      |  1 |             36 |        20 |
| D2      |  2 |             24 |        50 |
| D3      |  3 |             20 |       800 |
| D4      |  4 |             24 |       600 |
| D5      |  5 |             24 |       400 |
| D6      |  6 |             54 |        20 |
| D7      |  7 |             24 |       100 |
| D8      |  8 |             24 |       200 |
| D9      |  9 |             24 |         0 |
| D10     | 10 |             14 |        20 |
| D11     | 11 |             24 |        20 |
| D12     | 12 |            104 |        20 |
| D13     | 13 |            404 |        20 |
| D14     | 14 |             24 |         5 |

### Where each ID sits on the wafer (5 columns)

They place dies left→right, then wrap to the next row when `px>4` . So:

* Row 0: D0 D1 D2 D3 D4
* Row 1: D5 D6 D7 D8 D9
* Row 2: D10 D11 D12 D13 D14



