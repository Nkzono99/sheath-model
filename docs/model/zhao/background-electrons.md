# 背景電子

<a id="背景電子"></a>

背景電子は、上流から境界へ向かって入ってくる電子（月面では太陽風の電子）です。この頁では、上流で与える分布、それをエネルギー保存で各電位へ運んだ局所の分布、境界に届く自由集団と障壁で折り返す反射集団の密度と流束の式を書きます。Zhao et al. (2021) の式 (5) の形（分離形）を選んだ場合の違いも、この頁にまとめます。

## 記号と前提

温度を eV、上流電位を 0 V とし、次の量を用います。

| 記号 | 定義 |
| --- | --- |
| $`T_e`$、$`N_e`$、$`v_d`$ | 背景電子の温度 [eV]、Maxwell 分布の規格化 [m⁻³]、境界向きのドリフト速度 [m/s] |
| $`v_{\mathrm{th}}`$ | 電子熱速度 $`\sqrt{2eT_e/m_e}`$ |
| $`u`$ | 無次元ドリフト $`v_d / v_{\mathrm{th}}`$ |
| $`\psi`$ | 無次元電位 $`\phi / T_e`$ |
| $`a`$ | 上流（$`\phi = 0`$）での無次元の速さ $`\lvert v_\infty \rvert / v_{\mathrm{th}}`$ |
| $`w`$ | 局所の無次元の速さ $`\lvert v_z \rvert / v_{\mathrm{th}}`$ |
| $`\phi_{\min}`$、$`b`$ | 電子が境界までに越える最小の電位と、その障壁の速さ $`b = \sqrt{-\phi_{\min}/T_e}`$ |
| $`s`$ | 局所の障壁の速さ $`s = \sqrt{\psi - \psi_{\min}}`$（$`\psi_{\min} = \phi_{\min}/T_e`$） |

電子は無衝突で、法線方向の全エネルギー $`\tfrac{1}{2} m_e v_z^2 - e\phi`$ を保存します。境界に届いた電子は吸収され、反射や二次放出は背景電子としては扱いません（境界から出る電子はすべて [放出電子](emission.md#放出電子) です）。

## 上流の分布

上流（$`\phi = 0`$）で境界向きに進む電子の無次元速さ $`a = \lvert v_\infty \rvert / v_{\mathrm{th}} \ge 0`$ に対する分布を

```math
g(a) = \frac{N_e}{\sqrt{\pi}\,v_{\mathrm{th}}}\,\exp\!\left[-(a - u)^2\right]
```

と定義します。これは温度 $`T_e`$、境界向きのドリフト $`v_d`$ を持つ Maxwell 分布の、境界向きの半分です。上流で与えるのはこの半分だけで、上流向きに進む電子（反射して戻る背景電子と、脱出した放出電子）は解の結果として決まります。境界向きの半分の密度は $`\tfrac{1}{2} N_e (1 + \mathrm{erf}\,u)`$ です。

## 局所の分布

エネルギー保存より、上流で速さ $`a`$ だった電子の局所の無次元速さ $`w = \lvert v_z \rvert / v_{\mathrm{th}}`$ は $`w^2 = a^2 + \psi`$ を満たします。無衝突の定常状態では分布関数の値が軌道に沿って変わらないので、局所分布は

```math
g_{\mathrm{local}}(v_z) = \frac{N_e}{\sqrt{\pi}\,v_{\mathrm{th}}}\exp\!\left[-\left(\sqrt{w^2 - \psi} - u\right)^2\right] \quad (w^2 \ge \psi)
```

となります（$`w^2 < \psi`$ は上流へつながる軌道を持たないため 0 です。$`u \ne 0`$ では $`e^\psi e^{-(w-u)^2}`$ の形に分離できません。この分離した形は [下](#分離形) の別の選択肢です）。以下、この形を **軌道に沿った写像** と呼びます。

## 自由集団と反射集団

電子が経路上で越える必要がある最小電位を $`\phi_{\min}`$ とし $`b = \sqrt{-\phi_{\min}/T_e}`$ とおくと、上流での速さ $`a`$ によって軌道が 2 つに分かれます。局所の速さでは、境目は $`w = s`$ です（$`a \ge b`$ と $`w \ge s`$ は同じ条件）。

- $`a \ge b`$ の電子は境界へ到達して吸収されます（**自由**・通過集団）。境界向きにだけ進み、戻りはありません。
- $`a < b`$ の電子は電位障壁で反射して上流へ戻ります（**反射** 集団）。行きと帰りの両方があり、分布は $`v_z`$ の正負で対称です。反射集団が存在するのは **Type A の極小より上流側** と **Type C の全域** だけです。

| 場所 | $`\phi_{\min}`$ | ある集団 |
| --- | --- | --- |
| Type A の極小より境界側 | $`\phi_m`$ | 自由だけ（反射集団は極小で折り返しており、ここには来ない） |
| Type A の極小より上流側 | $`\phi_m`$ | 自由と反射 |
| Type B の全域 | 0（上流そのもの） | 自由だけ（$`b = 0`$ で、すべての電子が境界に届く） |
| Type C の全域 | $`\phi_H`$（境界） | 自由と反射 |

## 密度

密度は局所分布を速度で積分して得ます。

```math
\frac{n_{e,\mathrm{free}}(\psi)}{N_e} = \frac{1}{\sqrt{\pi}}\int_{s}^{\infty} \exp\!\left[-\left(\sqrt{w^2 - \psi} - u\right)^2\right] dw
```

```math
\frac{n_{e,\mathrm{refl}}(\psi)}{N_e} = \frac{2}{\sqrt{\pi}}\int_{0}^{s} \exp\!\left[-\left(\sqrt{w^2 - \psi} - u\right)^2\right] dw \quad (\psi \le 0)
```

反射集団の係数 2 は行きと帰りの分です。反射集団があるのは $`\psi \le 0`$ の領域だけなので、積分の下限は 0 です。ドリフトがあるときこの積分は閉じた形にならず、数値積分で評価します（[数値解法と検証](../../numerics.md) の「密度・流束・電場積分の評価」）。次の場合は閉じた形になります。

| 場合 | 自由 $`n_{e,\mathrm{free}} / N_e`$ | 反射 $`n_{e,\mathrm{refl}} / N_e`$ |
| --- | --- | --- |
| 無ドリフト（$`u = 0`$） | $`\tfrac{1}{2} e^{\psi}\,\mathrm{erfc}(s)`$ | $`e^{\psi}\,\mathrm{erf}(s)`$ |
| 上流（$`\psi = 0`$、$`s = b`$） | $`\tfrac{1}{2}\,\mathrm{erfc}(b - u)`$ | $`\mathrm{erf}(b - u) + \mathrm{erf}(u)`$ |

- Type B では $`\phi_{\min} = 0`$ であり、特に無ドリフト（$`u = 0`$）のとき $`n_e / N_e = \frac{1}{2} e^\psi \mathrm{erfc}(\sqrt{\psi})`$ になります。Type A で $`\phi_{\min} \to 0^-`$ とした極限は Type B と連続につながります。
- 無ドリフトで自由と反射を足すと $`e^{\psi}\left[1 - \tfrac{1}{2}\mathrm{erfc}(s)\right]`$ です。Boltzmann 分布 $`e^{\psi}`$ から、境界に吸収されて戻らない電子の分 $`\tfrac{1}{2} e^{\psi}\mathrm{erfc}(s)`$ を引いた形になっています。
- 自由集団の密度は、電位が上がる（電子が加速される）と下がります。流束が一定のまま速くなるためです。

## 流束

自由集団が境界へ運ぶ数流束は、上流の分布で $`a \ge b`$ の部分の流束です。エネルギー保存から $`w\,dw = a\,da`$ なので、どの電位で数えても同じ値になり、

```math
\Gamma_{e,\mathrm{in}} = \frac{N_e v_{\mathrm{th}}}{2\sqrt{\pi}}\left[e^{-(b - u)^2} + \sqrt{\pi}\,u\,\mathrm{erfc}(b - u)\right]
```

です。反射集団は行きと帰りが打ち消し合い、正味の流束を運びません。$`\Gamma_{e,\mathrm{in}}`$ は [零電流の条件](closures.md#閉じ方と未知数) に入ります。無ドリフトでは $`\Gamma_{e,\mathrm{in}} = N_e v_{\mathrm{th}}\,e^{\phi_{\min}/T_e} / (2\sqrt{\pi})`$ で、障壁の Boltzmann 因子が掛かった片側の熱流束です。

<a id="背景電子の規格化"></a>

> [!IMPORTANT]
> **背景電子の規格化** $`N_e`$ **は上流の全電子密度ではありません**  
> 上流（$`\phi = 0`$）での全電子密度は、入射する背景電子・反射して戻る背景電子・上流まで脱出した放出電子の 3 つの和（$`n_{e,\mathrm{total}}(0) = n_{e,\mathrm{free}}(0) + n_{e,\mathrm{reflected}}(0) + n_{\mathrm{em},\mathrm{escape}}(0) = n_{i\infty}`$）です。$`N_e`$ は背景電子 Maxwell 分布の規格化定数であり、入力で固定せず、この上流準中性条件から未知数として決定します。

月面の既定（太陽高度 60°、無ドリフト）の Type A では $`N_e = 9.92`$ cm⁻³ で、イオン密度 8.70 cm⁻³ より大きくなります。上流の背景電子の密度は自由 4.04 ＋ 反射 1.84 = 5.88 cm⁻³（$`N_e`$ の 59%）で、残りの 2.82 cm⁻³ は放出電子です。

## 数値例と図

月面の既定の入力（太陽高度 60°）の Type A での値です。ドリフトありは [上流の帯](upstream-band.md#ドリフトのある-ac-と上流の帯) を `upstream_band_tolerance = 0.5` で受理した根です。

| | 無ドリフト（$`u = 0`$） | ドリフトあり（$`u = 0.197`$） |
| --- | ---: | ---: |
| $`\phi_H`$、$`\phi_m`$ [V] | +3.840、−0.332 | +2.654、−1.190 |
| $`N_e`$ [cm⁻³] | 9.92 | 7.92 |
| 障壁の速さ $`b`$ | 0.166 | 0.315 |
| 境界での自由の密度 [cm⁻³] | 2.76 | 2.82 |
| 極小での自由の密度 [cm⁻³] | 4.82 | 4.57 |
| 上流での自由、反射の密度 [cm⁻³] | 4.04、1.84 | 3.44、2.79 |
| 境界へ入る流束 $`\Gamma_{e,\mathrm{in}}`$ [10¹² m⁻² s⁻¹] | 5.59 | 5.92 |

![月面の既定の入力で太陽高度 60 度、ドリフトのある Type A について、境界、極小、上流の 3 か所での背景電子の法線速度分布を示す。自由集団は境界向きの速度だけにあり、切れ目の速さより速い。反射集団は上流側だけにあり、速度の正負で対称である。破線の分離形は、境界では切れ目の近くで軌道に沿った写像より大きく、極小では小さい。](../../figures/model_zhao_electron_vdf.png)

> 横軸は熱速度で割った法線速度（＋ が上流向き）、縦軸は $`g\,v_{\mathrm{th}}/N_e`$ です。濃い青が自由集団、薄い青が反射集団で、面積が密度（図中の数値）になります。境界（+2.65 V）では、加速された電子が $`s = 0.566`$ より速い側だけに残ります。極小（−1.19 V）では切れ目が 0 になり、上流（0 V）では $`\lvert v_z \rvert < 0.315\,v_{\mathrm{th}}`$ の電子が極小で折り返して両向きにあります。上流の分布は $`v_z = 0`$ に尖った極小を持ち、これが [上流の帯](upstream-band.md#ドリフトのある-ac-と上流の帯) の原因です。赤い破線は分離形を同じ電位で評価したもので、上流では軌道に沿った写像と一致し、境界の切れ目では 10% 大きく、極小の $`v_z = 0`$ では 12% 小さくなります。

![月面の既定の入力で太陽高度 60 度の Type A について、境界から極小を経て上流まで、電位に沿った背景電子の自由集団と反射集団の密度を、無ドリフトとドリフトありで示す。自由集団の密度は極小で最大になり、反射集団は極小で 0 から始まって上流へ向かって増える。](../../figures/model_zhao_electron_density.png)

> 横軸は電位で、左端が境界、点線が極小、右端が上流です（極小の左右で縮尺が違います）。縦軸は $`N_e`$ で割った密度です。自由集団（実線）は極小で最大（無ドリフトで 0.486、ドリフトありで 0.576）になり、境界へ向かって加速されるにつれて下がります。反射集団（破線）は極小で 0 から平方根の形で立ち上がり、上流で無ドリフト 0.186、ドリフトあり 0.352 になります。ドリフトありの赤い点線は、同じ電位構造で分離形の密度を評価したものです。図の作り方は [図と計算例](../../examples.md#モデルの頁の図) にあります。

次のコードは、上流での密度を閉じた式と比べます。

```python
import math
from scipy.special import erf, erfc
from sheath_model import SearchOptions, SheathSolver, ZhaoParams

params = ZhaoParams()
solver = SheathSolver(search=SearchOptions(upstream_band_tolerance=0.5))
root = solver.solve_equilibrium(params, branch="A")
upstream = root.density(0.0, side="upper")
b = math.sqrt(-root.minimum_potential_v / params.electron_temperature_ev)
n_e = root.ambient_electron_density_m3
print(f"{upstream.electron_free_m3 / 1e6:.3f} {0.5 * erfc(b - params.u) * n_e / 1e6:.3f}")
# 3.438 3.438
print(f"{upstream.electron_reflected_m3 / 1e6:.3f} {(erf(b - params.u) + erf(params.u)) * n_e / 1e6:.3f}")
# 2.788 2.788
```

<a id="分離形"></a>

## 分離形（Zhao et al. 2021 の式 (5)）

Zhao et al. (2021, IEEE Trans. Plasma Sci. 49, 3036) の式 (5) は、背景電子を局所の速度でのドリフト Maxwell 分布に Boltzmann 因子を掛けた形

```math
g_{\mathrm{sep}}(v_z) = \frac{N_e}{\sqrt{\pi}\,v_{\mathrm{th}}}\,e^{\psi}\exp\!\left[-(w - u)^2\right]
```

に置きます。`electron_distribution = "separable"`（Python `ZhaoParams`、Fortran `zhao_equilibrium_input`。既定は上の `"orbit"`）で、背景電子の密度をこの形に替えられます。論文の図の再現と比較のための選択肢です。

- **密度**：局所の障壁の速さを $`s = \sqrt{\psi - \psi_{\min}}`$ として、自由集団は $`n_{\mathrm{free}}/N_e = \tfrac{1}{2} e^{\psi}\,\mathrm{erfc}(s - u)`$、反射集団は $`n_{\mathrm{refl}}/N_e = e^{\psi}\left[\mathrm{erf}(s - u) + \mathrm{erf}(u)\right]`$ です。
- **一致する場合**：上流（$`\psi = 0`$）と無ドリフト（$`u = 0`$）では、上の軌道に沿った写像と同じです。
- **違い**：2 つの分布の比は $`g_{\mathrm{local}}/g_{\mathrm{sep}} = \exp[2u(a - w)]`$ です。$`u \ne 0`$ の分離形はエネルギーだけの関数ではないので、定常 Vlasov 方程式の解ではなく、自由集団の数流束が位置で変わります（月面の既定・太陽高度 60° の A で、壁に入る流束は遠方より 5.5% 多い）。零電流は上の $`\Gamma_{e,\mathrm{in}}`$（上流での流束）で課すので、壁での電流は釣り合いません。
- **上流の帯**：分離形の密度は $`\psi`$ の解析的な関数で、[上流の帯](upstream-band.md#ドリフトのある-ac-と上流の帯) の原因になる $`h \ln(1/h)`$ の項を持ちません。そのためドリフトのある A / C も上流の帯なしで解けます。帯が出ないのは別の物理を置いたからではなく、分布が軌道に沿った写像になっていないためです。
- **使えない機能**：解マップ（鍵が軌道に沿った写像を表す）と接合条件（面で電子の軌道をたどる）は、分離形を受け付けません。

月面の既定の入力（`ZhaoParams` の既定値、電子ドリフトは法線成分）で A を解いた境界電位 $`\phi_H`$ と極小 $`\phi_m`$ は次のとおりです。軌道に沿った写像は `upstream_band_tolerance = 0.5` で帯を受理した根です。

| 太陽高度 | 分離形 $`\phi_H`$, $`\phi_m`$ [V] | 軌道に沿った写像 $`\phi_H`$, $`\phi_m`$ [V] | 上流の帯 [mV] |
| ---: | :---: | :---: | ---: |
| 90° | +3.554, −0.692 | +3.222, −1.088 | 77 |
| 60° | +2.971, −0.817 | +2.654, −1.190 | 42 |
| 20° | −0.355, −1.565 | −0.544, −1.778 | 0.05 |

差は 0.2〜0.4 V で、帯の幅より大きくなります。分離形の境界電位は、光電子温度 2.2 eV を単位にすると 60° で 1.35、90° で 1.62 で、論文の図 5 の半解析解（約 1.35 と約 1.6）に対応します。無ドリフト（`electron_drift_mode = "zero"`）では 2 つの形は同じ根（60° で +3.840 V、−0.332 V）を返します。

## API との対応

| 内容 | Python | Fortran |
| --- | --- | --- |
| 温度、ドリフト | `electron_temperature_ev`、`electron_drift_mps`（[`FixedEntryParams`](../../python-api.md#fixedentryparams)）。[`ZhaoParams`](../../python-api.md#zhaoparams) では `electron_drift_mode` | [`plasma_input`](../../fortran-api.md#物理入力) の同名の成分。[`zhao_equilibrium_input`](../../fortran-api.md#j0-の入力) では `electron_drift_mode` |
| 分布の形 | `ZhaoParams.electron_distribution`（`"orbit"` / `"separable"`） | `zhao_equilibrium_input%electron_distribution` |
| 規格化 $`N_e`$ | [`EquilibriumResult.ambient_electron_density_m3`](../../python-api.md#結果) | [`sheath_equilibrium_result%ambient_electron_density_m3`](../../fortran-api.md#j0-の結果) |
| 自由・反射の密度 | `EquilibriumResult.density(...)` の `electron_free_m3`、`electron_reflected_m3` | [`evaluate_density`](../../fortran-api.md#局所密度) の `electron_free_m3`、`electron_reflected_m3` |
| 境界へ入る流束 $`\Gamma_{e,\mathrm{in}}`$ | [`SheathProfile.fluxes(z)`](../../python-api.md#結果) の `-Gamma_swe_signed_m2s`（$`+z`$ 向きが正のため符号を反転） | 結果型の `electron_inward_flux_m2_s` |
| 速度分布 | `SheathProfile.vdf(z, species="swe")` の `g_free_incoming`、`g_reflected_incoming`、`g_reflected_outgoing` | 提供していません |
| 熱速度、無次元ドリフト | 入力型の `v_swe_th_mps`、`u` | 入力から同じ式で計算します |

## 関連する頁

- [Zhao モデルの概要](index.md#zhao-モデル)：3 つの集団と方程式の全体
- [電位の形](potential-types.md#電位の形type-abc)：どの Type のどこに反射集団があるか
- [閉じ方と未知数](closures.md#閉じ方と未知数)：$`N_e`$ を決める上流の準中性と零電流
- [ドリフトのある A/C と上流の帯](upstream-band.md#ドリフトのある-ac-と上流の帯)：ドリフトのある反射集団が上流に作る帯
- [固定入射モデルの粒子集団](../fixed/index.md#fixed-reservoir)：遠方の分布と密度を固定する場合
