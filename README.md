# Linear Programming Bounds for General $(r,\delta)$-Quantum Locally Recoverable Codes

Source code and data for:

Yang Li, San Ling, and Maosheng Xiong, *Linear Programming Bounds for General $(r,\delta)$-Quantum Locally Recoverable Codes*.

## Files

- `qlrc_lp_bounds.py`
- `results_1230.csv`
- `table1.csv`
- `requirements.txt`

## Notation

### `results_1230.csv`

| Column | Symbol |
| :--- | :--- |
| `q`, `n`, `d`, `r`, `delta` | $(q,n,d,r,\delta)$ |
| `U_BGL` | $U_{\mathrm{BGL}}$ |
| `U_MS`, `U_MS_p` | $U_{\mathrm{MS}}$, $U_{\mathrm{MS}}^{\mathrm{p}}$ |
| `K_LP`, `K_LP_p` | $K_{\mathrm{LP}}$, $K_{\mathrm{LP}}^{\mathrm{p}}$ |

### `table1.csv`

| Column | Symbol |
| :--- | :--- |
| `q`, `n`, `d`, `r`, `delta` | $(q,n,d,r,\delta)$ |
| `omitted_eq` | Omitted equation number in Definition 2: `13`, `14`, `15`, `16`, `17`, `18`, `20` |
| `K_LP_full`, `K_LP_resulting` | $K_{\mathrm{LP}}$ (Full / Resulting) |
| `K_LP_p_full`, `K_LP_p_resulting` | $K_{\mathrm{LP}}^{\mathrm{p}}$ (Full / Resulting) |

## Usage

```bash
pip install -r requirements.txt
python3 qlrc_lp_bounds.py
python3 qlrc_lp_bounds.py --workers 4
python3 qlrc_lp_bounds.py --verify
python3 qlrc_lp_bounds.py --table1
python3 qlrc_lp_bounds.py --tuple 2 11 3 4 3
```
