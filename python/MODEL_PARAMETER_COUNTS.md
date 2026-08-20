# Stage-2 model parameter record

Counts are generated from the locked default factory in `models.py`.  The
trajectory backbones are the fairness-controlled comparison: the
ConditionalField backbone has 43,267 parameters and the DeepONet backbone has
42,531 parameters (1.71% difference).  Closure heads are deliberately counted
and reported separately because the proposed method has three experts and a
context gate.

| Arm | Architecture | Backbone | Total | Extra closure parameters |
|---|---|---:|---:|---:|
| B1 | `conditional_closure` | 43,267 | 47,236 | 3,969 |
| B2 | `conditional_data` | 43,267 | 43,267 | 0 |
| B3 | `deeponet_data` | 42,531 | 42,531 | 0 |
| B4 | `deeponet_static_closure` | 42,531 | 46,500 | 3,969 |
| M | `rc_ricno` | 42,531 | 49,737 | 7,206 |

This record is descriptive rather than an editable training setting.  The
tests recompute the matched backbone counts and reject a difference above 10%.
