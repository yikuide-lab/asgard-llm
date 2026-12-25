# Asgard-LLM Gate 1 Empirical Report (v3)

## Run: `cum` (`cumulative`) -> **GATE1_INCONCLUSIVE** (selected Gen 2 via `dev_best`)
- Gen 0 baseline: `blind_pass@1=0.6250`, `blind_pass@K=0.7782`, `he_pass@1=0.6570`, `anchor_nll=2.9038`
- Selected Gen 2: delta=`+0.0287`, 95% CI=`[+0.0088, +0.0491]`, `anchor_nll_delta=+0.1622`, `flip_down=7/257 (2.7%)`
- Failure Status Gen 0 -> Gen 2: `{'FAIL': 0.3731, 'PASS': 0.625, 'SYNTAX_ERROR': 0.0015, 'TIMEOUT': 0.0005}` -> `{'FAIL': 0.3444, 'PASS': 0.6537, 'SYNTAX_ERROR': 0.001, 'TIMEOUT': 0.001}`
- HumanEval cross-set (N=164): delta=`+0.0152`, 95% CI=`[-0.0107, +0.0404]`, +6/-5

| Gen | Mode | OptSteps | Blind@1 | Delta | Raw 95% CI | Bonf CI | Newly/Regr | HE@1 | AnchorNLLΔ | FwdKL |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `cumulative` | 300 | 0.6425 | `+0.0175` | `[-0.0034, +0.0389]` | `[-0.0083, +0.0433]` | +3/-11 | 0.6677 | `+0.2009` | `0.02548` |
| 2 | `cumulative` | 320 | 0.6537 | `+0.0287` | `[+0.0088, +0.0491]` | `[+0.0034, +0.0530]` | +6/-7 | 0.6723 | `+0.1622` | `0.02050` |
| 3 | `cumulative` | 334 | 0.6586 | `+0.0336` | `[+0.0141, +0.0540]` | `[+0.0097, +0.0589]` | +5/-7 | 0.6936 | `+0.1720` | `0.02138` |

## Run: `newonly` (`continual-new-only`) -> **GATE1_INCONCLUSIVE** (selected Gen 2 via `dev_best`)
- Gen 0 baseline: `blind_pass@1=0.6250`, `blind_pass@K=0.7782`, `he_pass@1=0.6570`, `anchor_nll=2.9038`
- Selected Gen 2: delta=`+0.0282`, 95% CI=`[+0.0092, +0.0477]`, `anchor_nll_delta=+0.2562`, `flip_down=9/257 (3.5%)`
- Failure Status Gen 0 -> Gen 2: `{'FAIL': 0.3731, 'PASS': 0.625, 'SYNTAX_ERROR': 0.0015, 'TIMEOUT': 0.0005}` -> `{'FAIL': 0.3458, 'PASS': 0.6532, 'SYNTAX_ERROR': 0.0005, 'TIMEOUT': 0.0005}`
- HumanEval cross-set (N=164): delta=`+0.0030`, 95% CI=`[-0.0252, +0.0328]`, +4/-11

| Gen | Mode | OptSteps | Blind@1 | Delta | Raw 95% CI | Bonf CI | Newly/Regr | HE@1 | AnchorNLLΔ | FwdKL |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `continual-new-only` | 300 | 0.6425 | `+0.0175` | `[+0.0005, +0.0340]` | `[-0.0029, +0.0384]` | +4/-8 | 0.6425 | `+0.1701` | `0.01992` |
| 2 | `continual-new-only` | 250 | 0.6532 | `+0.0282` | `[+0.0092, +0.0477]` | `[+0.0044, +0.0525]` | +4/-9 | 0.6601 | `+0.2562` | `0.03208` |
| 3 | `continual-new-only` | 124 | 0.6513 | `+0.0263` | `[+0.0010, +0.0520]` | `[-0.0049, +0.0584]` | +5/-11 | 0.6463 | `+0.3500` | `0.04937` |
