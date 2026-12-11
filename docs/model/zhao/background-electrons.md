# 背景電子

<a id="背景電子"></a>

温度を eV、上流電位を 0 V とし、電子熱速度 $`v_{\mathrm{th}} = \sqrt{2eT_e/m_e}`$、無次元ドリフト $`u = v_d / v_{\mathrm{th}}`$、無次元電位 $`\psi = \phi / T_e`$ を用います。

上流（$`\phi = 0`$）で境界向きに進む電子の無次元速さ $`a = \lvert v_\infty \rvert / v_{\mathrm{th}} \ge 0`$ に対する分布を

```math
g(a) = \frac{N_e}{\sqrt{\pi}\,v_{\mathrm{th}}}\,\exp\!\left[-(a - u)^2\right]
```

と定義します。エネルギー保存より局所の無次元速さ $`w = \lvert v_z \rvert / v_{\mathrm{th}}`$ は $`w^2 = a^2 + \psi`$ を満たすため、局所分布は

```math
g_{\mathrm{local}}(v_z) = \frac{N_e}{\sqrt{\pi}\,v_{\mathrm{th}}}\exp\!\left[-\left(\sqrt{w^2 - \psi} - u\right)^2\right] \quad (w^2 \ge \psi)
```

となります（$`w^2 < \psi`$ は上流へつながる軌道を持たないため 0 です。$`u \ne 0`$ では $`e^\psi e^{-(w-u)^2}`$ の形に分離できません。この分離した形は [下](#分離形) の別の選択肢です）。

電子が経路上で越える必要がある最小電位を $`\phi_{\min}`$ とし $`b = \sqrt{-\phi_{\min}/T_e}`$ とおくと、

- $`a \ge b`$ の電子は境界へ到達して吸収されます（自由・通過集団）。境界へ入る数流束は位置によらず

```math
\Gamma_{e,\mathrm{in}} = \frac{N_e v_{\mathrm{th}}}{2\sqrt{\pi}}\left[e^{-(b - u)^2} + \sqrt{\pi}\,u\,\mathrm{erfc}(b - u)\right]
```

  です。
- $`a < b`$ の電子は電位障壁で反射して上流へ戻ります（反射集団）。反射集団が存在するのは **Type A の極小より上流側** と **Type C の全域** だけです。
- Type B では $`\phi_{\min} = 0`$ であり、特に無ドリフト（$`u = 0`$）のとき $`n_e / N_e = \frac{1}{2} e^\psi \mathrm{erfc}(\sqrt{\psi})`$ になります。Type A で $`\phi_{\min} \to 0^-`$ とした極限は Type B と連続につながります。

<a id="分離形"></a>

**分離形（Zhao et al. 2021 の式 (5)）**

Zhao et al. (2021, IEEE Trans. Plasma Sci. 49, 3036) の式 (5) は、背景電子を局所の速度でのドリフト Maxwell 分布に Boltzmann 因子を掛けた形

```math
g_{\mathrm{sep}}(v_z) = \frac{N_e}{\sqrt{\pi}\,v_{\mathrm{th}}}\,e^{\psi}\exp\!\left[-(w - u)^2\right]
```

に置きます。`electron_distribution = "separable"`（Python `ZhaoParams`、Fortran `zhao_equilibrium_input`。既定は上の `"orbit"`）で、背景電子の密度をこの形に替えられます。論文の図の再現と比較のための選択肢です。

- **密度**：局所の障壁の速さを $`s = \sqrt{\psi - \psi_{\min}}`$ として、自由集団は $`n_{\mathrm{free}}/N_e = \tfrac{1}{2} e^{\psi}\,\mathrm{erfc}(s - u)`$、反射集団は $`n_{\mathrm{refl}}/N_e = e^{\psi}\left[\mathrm{erf}(s - u) + \mathrm{erf}(u)\right]`$ です。
- **一致する場合**：上流（$`\psi = 0`$）と無ドリフト（$`u = 0`$）では、上の軌道に沿った写像と同じです。
- **違い**：2 つの分布の比は $`g_{\mathrm{local}}/g_{\mathrm{sep}} = \exp[2u(a - w)]`$ です。$`u \ne 0`$ の分離形はエネルギーだけの関数ではないので、定常 Vlasov 方程式の解ではなく、自由集団の数流束が位置で変わります（月面の既定・太陽高度 60° の A で、壁に入る流束は遠方より 5.5% 多い）。零電流は上の $`\Gamma_{e,\mathrm{in}}`$（上流での流束）で課すので、壁での電流は釣り合いません。
- **上流の帯**：分離形の密度は $`\psi`$ の解析的な関数で、[2.8 節](upstream-band.md#ドリフトのある-ac-と上流の帯) の $`h \ln(1/h)`$ の項を持ちません。そのためドリフトのある A / C も上流の帯なしで解けます。帯が出ないのは別の物理を置いたからではなく、分布が軌道に沿った写像になっていないためです。
- **使えない機能**：解マップ（鍵が軌道に沿った写像を表す）と接合条件（面で電子の軌道をたどる）は、分離形を受け付けません。

月面の既定の入力（`ZhaoParams` の既定値、電子ドリフトは法線成分）で A を解いた表面電位 $`\phi_0`$ と極小 $`\phi_m`$ は次のとおりです。軌道に沿った写像は `upstream_band_tolerance = 0.5` で帯を受理した根です。

| 太陽高度 | 分離形 $`\phi_0`$, $`\phi_m`$ [V] | 軌道に沿った写像 $`\phi_0`$, $`\phi_m`$ [V] | 上流の帯 [mV] |
| ---: | :---: | :---: | ---: |
| 90° | +3.554, −0.692 | +3.222, −1.088 | 77 |
| 60° | +2.971, −0.817 | +2.654, −1.190 | 42 |
| 20° | −0.355, −1.565 | −0.544, −1.778 | 0.1 |

差は 0.2〜0.4 V で、帯の幅より大きくなります。分離形の表面電位は、光電子温度 2.2 eV を単位にすると 60° で 1.35、90° で 1.62 で、論文の図 5 の半解析解（約 1.35 と約 1.6）に対応します。無ドリフト（`electron_drift_mode = "zero"`）では 2 つの形は同じ根（60° で +3.840 V、−0.332 V）を返します。

> [!IMPORTANT]
> **背景電子の規格化** $`N_e`$ **は上流の全電子密度ではありません**  
> 上流（$`\phi = 0`$）での全電子密度は、入射する背景電子・反射して戻る背景電子・上流まで脱出した放出電子の 3 つの和（$`n_{e,\mathrm{total}}(0) = n_{e,\mathrm{free}}(0) + n_{e,\mathrm{reflected}}(0) + n_{\mathrm{em},\mathrm{escape}}(0) = n_{i\infty}`$）です。$`N_e`$ は背景電子 Maxwell 分布の規格化定数であり、入力で固定せず、この上流準中性条件から未知数として決定します。

---
