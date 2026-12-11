# 放出電子

<a id="放出電子"></a>

境界から $`+z`$ 向きに出る電子の分布は、法線運動エネルギー $`K`$ [eV] に対する外向き微分数流束 $`g(K) = d\Gamma/dK`$ [m⁻² s⁻¹ eV⁻¹] で定まります。境界から最小電位までの障壁を $`B = \phi_H - \phi_{\min} \ge 0`$ とすると、

- $`K \ge B`$：障壁を越えて上流へ抜ける（**escape**、自由集団）
- $`K < B`$：途中で折り返して境界へ戻る（**return**、捕捉集団）

| 放出源の種類 | 指定パラメータ | 外向き流束・脱出流束 |
| --- | --- | --- |
| **Maxwell 源** | 半 Maxwell 分布の規格化 $`N_{\mathrm{em}}`$ [m⁻³]、温度 $`T_{\mathrm{em}}`$ [eV]<br>（外向き半分の境界密度は $`N_{\mathrm{em}}/2`$） | $`\Gamma_{\mathrm{out}} = N_{\mathrm{em}}\sqrt{2eT_{\mathrm{em}}/m_e} / (2\sqrt{\pi})`$<br>$`\Gamma_{\mathrm{escape}} = \Gamma_{\mathrm{out}}\,e^{-B/T_{\mathrm{em}}}`$ |
| **bin 源**（Fortran） | 昇順のエネルギー境界 $`[k_0, k_1, \dots, k_N]`$ [eV] と各 bin の積分数流束 $`\Gamma_j`$ [m⁻² s⁻¹] | 各 bin 内で $`g_j = \Gamma_j / (k_j - k_{j-1})`$ が一定、範囲外は 0。escape / return は各 bin を $`B`$ で分割した割合 |

流束は常に $`\Gamma_{\mathrm{out}} = \Gamma_{\mathrm{escape}} + \Gamma_{\mathrm{return}}`$ を満たします。`return` 流束は境界へ戻る片道 1 回分を数えますが、**局所密度には戻る電子の往路と復路の両方（2 倍）を含めます**。

bin 源の局所密度は、$`v_* = \sqrt{2e/m_e}`$、$`q = \phi_H - \phi`$ とすると、各 bin $`[k_a, k_b]`$ について

```math
n_{\mathrm{free}}(\phi) = \frac{2 g}{v_*}\left[\sqrt{k_b - q} - \sqrt{\max(k_a, B, q) - q}\right] \quad (k_b > \max(k_a, B, q))
```

であり、戻る電子の密度は区間 $`[\max(k_a, q), \min(k_b, B)]`$ に対して往復分として係数を 2 倍（$`4g/v_*`$）にします。戻る放出電子が存在するのは **Type A の極小より境界側** と **Type B の全域** だけです。密度・流束・Poisson 積分はすべて同一の $`g(K)`$ から整合的に計算されます。

---
