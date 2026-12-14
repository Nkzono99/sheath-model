# 閉じ方と未知数

<a id="閉じ方と未知数"></a>

Zhao モデルの未知数（境界電位 $`\phi_H`$、極小 $`\phi_m`$、背景電子の規格化 $`N_e`$）は、上流の準中性と、境界での条件の組で決まります。この頁では、条件の式を書き下し、未知数と式の数え方、入力と出力の区別、太陽風と太陽高度からの入力の変換、Python と Fortran で使える範囲の違いをまとめます。

Zhao モデルでは、境界条件の与え方（閉じ方）を 3 通り用意しています。いずれも上流（$`\phi = 0`$）の準中性を課し、$`N_e`$ を未知数として解きます。

| 閉じ方 | 課す方程式 | 未知数 | 主な出力 |
| --- | --- | --- | --- |
| **零電流**（$`J_z = 0`$） | 上流準中性、正味電流 $`J_z = 0`$、Type A は上流接続 | $`\phi_H`$、$`N_e`$（A は $`\phi_m`$ も） | 境界電位、流束、プロファイル（境界電場は静的評価・結合 API で取得） |
| **境界電場指定**（$`E_H`$ 指定、Fortran） | 上流準中性、境界電場 $`= E_H`$、Type A は上流接続 | 同上 | 境界電位、正味電流 $`J_z`$、流束 |
| **静的評価**（Fortran） | 上流準中性のみ | $`N_e`$ のみ（$`\phi_H`$ と A の $`\phi_m`$ は入力） | 符号付き境界 $`E^2`$、A の接続残差、正味電流 $`J_z`$、流束 |

## 条件の式

記号は各集団の頁と同じです。$`\phi_{\min}`$ は電位の最小値（Type A は $`\phi_m`$、Type B は 0、Type C は $`\phi_H`$）、$`b = \sqrt{-\phi_{\min}/T_e}`$、$`u = v_d/v_{\mathrm{th}}`$、$`B = \phi_H - \phi_{\min}`$ です。放出源は半 Maxwell 源の式で書きます（bin 源では [放出電子](emission.md#放出電子) の bin 源の式に替わります）。

### 上流の準中性

上流（$`\phi = 0`$）で、イオンの密度が、背景電子の自由・反射と、上流まで脱出した放出電子の密度の和に等しいという条件です。

```math
n_{i\infty} = N_e\,c_e + n_{\mathrm{em,free}}(0)
```

```math
c_e = \tfrac{1}{2}\,\mathrm{erfc}(b - u) + \mathrm{erf}(b - u) + \mathrm{erf}(u), \qquad
n_{\mathrm{em,free}}(0) = \frac{N_{\mathrm{em}}}{2}\,e^{-\phi_H/T_{\mathrm{em}}}\,\mathrm{erfc}\sqrt{\frac{-\phi_{\min}}{T_{\mathrm{em}}}}
```

$`c_e`$ は上流の背景電子の密度を $`N_e`$ で割った値です（[背景電子](background-electrons.md#背景電子)）。Type B では $`b = 0`$ で反射集団がなく、$`c_e = \tfrac{1}{2}(1 + \mathrm{erf}\,u)`$ です。この式は $`N_e`$ について 1 次なので、電位を与えれば $`N_e = \left[n_{i\infty} - n_{\mathrm{em,free}}(0)\right]/c_e`$ がすぐに決まります。$`N_e > 0`$ となるのは、上流の放出電子がイオンより少ない電位の範囲だけです。

### 零電流

境界を通る正味の電流が 0 という条件です。電流は $`+z`$ 向きを正とします。

```math
J_z = e\left(\Gamma_{e,\mathrm{in}} - \Gamma_i - \Gamma_{\mathrm{esc}}\right) = 0
```

```math
\Gamma_{e,\mathrm{in}} = \frac{N_e v_{\mathrm{th}}}{2\sqrt{\pi}}\left[e^{-(b - u)^2} + \sqrt{\pi}\,u\,\mathrm{erfc}(b - u)\right], \qquad
\Gamma_i = n_{i\infty} u_{i\infty}, \qquad
\Gamma_{\mathrm{esc}} = \frac{N_{\mathrm{em}} v_{\mathrm{em}}}{2\sqrt{\pi}}\,e^{-B/T_{\mathrm{em}}}
```

境界へ入る背景電子は $`+z`$ 向きの電流を、境界へ入るイオンと上流へ脱出する放出電子は $`-z`$ 向きの電流を運びます。反射した背景電子と境界へ戻る放出電子は、正味の電流を運びません。定常の 1 次元では電流はどの高さでも同じなので、この条件は上流で数えても境界で数えても同じです。

<a id="type-a-の接続条件"></a>

### Type A の上流接続

**Type A の上流接続条件**：Type A では極小 $`\phi_m`$（$`E = 0`$）から上流 $`\phi = 0`$ へ積分した Poisson 一次積分が上流でも $`E = 0`$ になる必要があります：

```math
-\frac{2}{\varepsilon_0}\int_{\phi_m}^{0} \rho_{\mathrm{upper}}(\phi)\,d\phi = 0
```

$`\rho_{\mathrm{upper}}`$ は極小より上流側の電荷密度（イオン、背景電子の自由と反射、放出電子の自由）です。左辺は上流に着いたときの $`E^2`$ で、正なら上流に電場が残り、負なら上流に着く前に $`E^2`$ が負になります。

### 境界電場の指定

零電流の代わりに、境界の電場を指定する条件です。Poisson の一次積分を境界まで積分した値（[電位の形](potential-types.md#電位の形type-abc)）を使います。

```math
E^2(\phi_H) = E_H^2, \qquad E_H \ge 0 \;(\text{Type A / B}), \quad E_H \le 0 \;(\text{Type C})
```

このとき正味電流 $`J_z`$ は条件ではなく、解から決まる出力になります。

## 未知数と式の数

| 閉じ方 | Type A | Type B / C |
| --- | --- | --- |
| 零電流 | 未知数 3（$`\phi_H`$、$`\phi_m`$、$`N_e`$）、式 3（準中性、零電流、接続） | 未知数 2（$`\phi_H`$、$`N_e`$）、式 2（準中性、零電流） |
| 境界電場指定 | 未知数 3、式 3（準中性、境界電場、接続） | 未知数 2、式 2（準中性、境界電場） |
| 静的評価 | 未知数 1（$`N_e`$）、式 1（準中性）。$`\phi_H`$ と $`\phi_m`$ は入力 | 未知数 1（$`N_e`$）、式 1（準中性）。$`\phi_H`$ は入力 |

準中性と零電流はどちらも $`N_e`$ について 1 次なので、$`N_e`$ を消去すると、Type B / C は $`\phi_H`$ についての 1 本の式、Type A は（$`\phi_H`$、$`\phi_m`$）についての 2 本の式になります。同じ入力に対して根は 1 つとは限らず、Type の違う根がともに見つかることも、同じ Type に複数の根があることもあります。得られた根は、[物理解の判定条件](admissibility.md#物理解の判定) を満たすものだけを返します。

静的評価はこの接続条件を課さずに残差として返すため、時間発展する外側の方程式や利用側独自の閉じ方に組み込んで使えます。接続の残差は、SI の値 $`R_{\mathrm{conn}}`$（上の式の左辺）と、無次元化した $`R_A = R_{\mathrm{conn}}\,\varepsilon_0\sqrt{V_s} / \left[e\,n_{i\infty}(-\phi_m)^{3/2}\right]`$（$`V_s`$ は [電位の尺度](index.md#zhao-規格化)）の両方で返します。

![月面の既定の入力で無ドリフトの場合の、閉じ方の残差と根。左は Type B と C について、零電流で背景電子の規格化を消去した上流準中性の残差を境界電位に対して示し、太陽高度 60 度と 20 度は Type B の側で、10 度は Type C の側で 0 を横切る。右は太陽高度 60 度の Type A について、境界電位と極小電位の平面に上流準中性の残差が 0 の線と接続条件が 0 の線を描き、交点が根である。](../../figures/model_zhao_closures.png)

> 左：横軸は境界電位、縦軸は零電流から決めた $`N_e`$ を使った上流の全電子密度のずれ $`n_{e,\mathrm{total}}(0)/n_{i\infty} - 1`$ です。0 を横切る点が根で、太陽高度 60° は Type B の +4.28 V、20° は Type B の +1.62 V、10° は Type C の −4.24 V です。10° の線は $`\phi_H > 0`$ の側で 0 に届かず、Type B の根はありません。右：太陽高度 60° の Type A で、黒が上流準中性の残差 0、赤が接続条件 $`E^2(0) = 0`$ の線です（$`N_e`$ は零電流で消去）。交点が根（$`\phi_H = +3.84`$ V、$`\phi_m = -0.33`$ V）で、赤い線より $`\phi_H`$ が小さい側では上流に電場が残り（$`E^2(0) > 0`$）、大きい側では上流に着く前に $`E^2`$ が負になります。図の作り方は [図と計算例](../../examples.md#モデルの頁の図) にあります。

## 入力と出力

**境界電場指定における固定量と未知量**：

| 呼び出し側が固定する量 | ソルバーが決める量 |
| --- | --- |
| $`E_H`$、上流イオン密度・速度・温度、背景電子温度・ドリフト、粒子質量、放出源 | $`\phi_H`$、Type A の $`\phi_m`$、背景電子の規格化 $`N_e`$、正味電流 $`J_z`$ |

零電流では、左の列から $`E_H`$ が外れて $`J_z = 0`$ が条件になり、右の列の $`J_z`$ の代わりに $`E_H`$ が解から決まります。どの閉じ方でも、背景電子については温度とドリフトだけが入力で、規格化 $`N_e`$ は出力です。

> [!NOTE]
> $`N_e`$ **と** $`E_H`$ **を同時に固定する閉じ方は提供していません。** $`E_H`$ を変えると上流準中性と接続条件を保つために $`N_e`$ も変化します。半無限条件を保ったまま両方を固定すると一般に過剰決定になるため、遠方の電子密度を固定したい場合は [遠方固定モデル](../fixed/index.md#fixed-reservoir) を参照してください。

<a id="太陽風と照射角からの入力"></a>

## 太陽風と照射角からの入力変換

`zhao_equilibrium_input`（Fortran）および `ZhaoParams`（Python）は、太陽高度 $`\alpha`$、全太陽風速 $`v_{\mathrm{sw}}`$、垂直入射時の光電子規格化密度 $`n_{\mathrm{pe,ref}}`$ から法線条件を自動構成します。太陽風は太陽の方向から来るとして、境界の法線方向の成分を取ります。

| 量 | `normal`（既定） | `full` | `zero` |
| --- | --- | --- | --- |
| イオン入口速度 $`u_{i\infty}`$（`ion_drift_mode`） | $`v_{\mathrm{sw}}\sin\alpha`$ | $`v_{\mathrm{sw}}`$ | —（指定不可） |
| 背景電子ドリフト $`v_d`$（`electron_drift_mode`） | $`v_{\mathrm{sw}}\sin\alpha`$ | $`v_{\mathrm{sw}}`$ | 0 |

放出源は温度 $`T_{\mathrm{pe}}`$、規格化密度 $`n_{\mathrm{pe,ref}}\sin\alpha`$ の半 Maxwell 源になります（[放出電子](emission.md#放出電子)）。法線イオン速度が 0 になる入力（`ion_drift_mode = 'normal'` で $`\alpha = 0^\circ`$）は入力エラーです。イオン密度、温度、質量はそのまま使います。

月面の既定（$`v_{\mathrm{sw}} = 468`$ km/s、$`n_{\mathrm{pe,ref}} = 64`$ cm⁻³）で構成される値は次のとおりです。

| 太陽高度 | $`u_{i\infty}`$、$`v_d`$（`normal`）[km/s] | $`u = v_d/v_{\mathrm{th}}`$（`normal`） | $`N_{\mathrm{em}}`$ [cm⁻³] |
| ---: | ---: | ---: | ---: |
| 90° | 468 | 0.228 | 64.0 |
| 60° | 405 | 0.197 | 55.4 |
| 20° | 160 | 0.078 | 21.9 |
| 10° | 81 | 0.040 | 11.1 |

法線の入口条件を直接与える `FixedEntryParams`（Python）と `fixed_entry_equilibrium_input`（Fortran）では、この変換を行わず、$`u_{i\infty}`$、$`v_d`$、放出源をそのまま指定します。

## Python と Fortran で使える範囲

| 機能 | Python | Fortran |
| --- | :---: | :---: |
| 零電流の根、候補の列挙、プロファイル、局所密度 | ○ | ○ |
| 境界電場指定 | — | ○ |
| 静的評価 | — | ○ |
| 半 Maxwell 放出源 | ○ | ○ |
| bin 放出源 | — | ○（太陽高度入力を除く） |
| 太陽高度からの入力 | ○ | ○（零電流のみ） |
| 任意の高さでの流束と速度分布 | ○ | — |
| [粒子シミュレータとの結合](../../coupling.md) | — | ○ |

表の列は各言語の公開 API で利用できる機能を示します。Python の `SheathSolver` は Fortran の平衡解探索とプロファイル再構成を呼び出します。`SheathProfile` が公開する高さごとの流束と速度分布も、補間した電位に対して Fortran が計算します。

## 数値例（月面の既定）

月面の既定の入力（太陽高度 60°、$`n_{i\infty} = 8.70`$ cm⁻³、$`\Gamma_i = 3.526 \times 10^{12}`$ m⁻² s⁻¹）で、零電流の根での各項の値です。ドリフトありの A は [上流の帯](upstream-band.md#ドリフトのある-ac-と上流の帯) を `upstream_band_tolerance = 0.5` で受理した根です。

| | 無ドリフト A | 無ドリフト B | ドリフトあり A | ドリフトあり B |
| --- | ---: | ---: | ---: | ---: |
| $`\phi_H`$ [V] | +3.840 | +4.279 | +2.654 | +4.059 |
| $`\phi_m`$ [V] | −0.332 | — | −1.190 | — |
| $`c_e`$ | 0.593 | 0.500 | 0.786 | 0.610 |
| $`N_e`$ [cm⁻³] | 9.92 | 9.48 | 7.92 | 7.08 |
| 上流の背景電子 $`N_e c_e`$ [cm⁻³] | 5.88 | 4.74 | 6.23 | 4.32 |
| 上流の放出電子 $`n_{\mathrm{em,free}}(0)`$ [cm⁻³] | 2.82 | 3.96 | 2.47 | 4.38 |
| $`\Gamma_{e,\mathrm{in}}`$ [10¹² m⁻² s⁻¹] | 5.59 | 5.49 | 5.92 | 5.70 |
| $`\Gamma_{\mathrm{esc}}`$ [10¹² m⁻² s⁻¹] | 2.06 | 1.97 | 2.40 | 2.17 |

どの列でも、上流の背景電子と放出電子の和は 8.70 cm⁻³、$`\Gamma_{e,\mathrm{in}}`$ は $`\Gamma_i + \Gamma_{\mathrm{esc}}`$ に等しくなっています。ドリフトがあると同じ $`N_e`$ でも境界へ入る流束と上流の密度が増えるので、根の $`N_e`$ は小さくなります。

次のコードは、無ドリフトの Type B の根で 2 つの条件を式のとおりに確かめます。

```python
import math
from scipy.constants import e
from sheath_model import SheathSolver, ZhaoParams

p = ZhaoParams(electron_drift_mode="zero")
root = SheathSolver().solve_equilibrium(p, branch="B")
phi_h, n_e = root.surface_potential_v, root.ambient_electron_density_m3

# 上流の準中性（Type B、無ドリフト：c_e = 1/2）
n_em_upstream = 0.5 * p.emission_density_m3 * math.exp(-phi_h / p.emission_temperature_ev)
print(f"{(0.5 * n_e + n_em_upstream) / p.ion_density_m3:.6f}")
# 1.000000

# 零電流（Type B、無ドリフト：b = 0、B = phi_H）
gamma_e = n_e * p.v_swe_th_mps / (2.0 * math.sqrt(math.pi))
gamma_i = p.ion_density_m3 * p.ion_entry_speed_mps
gamma_esc = (p.emission_density_m3 * p.v_emission_th_mps / (2.0 * math.sqrt(math.pi))
             * math.exp(-phi_h / p.emission_temperature_ev))
print(f"{gamma_e:.4e} {gamma_i + gamma_esc:.4e} {e * (gamma_e - gamma_i - gamma_esc):.1e}")
# 5.4924e+12 5.4924e+12 0.0e+00 （最後の値は丸め誤差の大きさで、実行ごとに符号や桁が変わります）
```

境界電場指定と静的評価（Fortran）で、同じ入力（太陽高度 60°、無ドリフト）を評価した例です。

| 呼び出し | 結果 |
| --- | --- |
| $`E_H = 1.6238`$ V/m を指定（候補の列挙） | Type A（$`\phi_H = +3.840`$ V、$`\phi_m = -0.332`$ V、$`J_z \approx 0`$）と Type B（$`\phi_H = +4.256`$ V、$`N_e/n_{i\infty} = 1.080`$、$`J_z = -0.011`$ µA/m²）の 2 つ |
| $`E_H = 0`$ を指定 | Type C（$`\phi_H = -27.5`$ V、$`N_e/n_{i\infty} = 0.519`$、$`J_z = -2.73`$ µA/m²） |
| 静的評価：Type A、$`\phi_H = 3.0`$ V、$`\phi_m = -0.5`$ V | 判定は不合格（極小が上流の $`E = 0`$ につながらない）。$`R_{\mathrm{conn}} = 2.9 \times 10^{-3}`$ V²/m²、$`R_A = 0.079`$、$`J_z = -0.27`$ µA/m² |
| 静的評価：Type B、$`\phi_H = 3.0`$ V | 判定は合格。$`J_z = -0.83`$ µA/m² |

境界電場を零電流の根の値（1.6238 V/m）に指定すると、零電流の Type A の根が再現され、あわせて同じ境界電場を持つ Type B の状態（わずかに電流が流れる）も候補になります。候補が複数あるとき、1 つだけを返す `solve_prescribed_field` は `SHEATH_AMBIGUOUS_SOLUTION` を返すので、`solve_prescribed_field_candidates` で列挙して利用側で選びます。

## API との対応

| 内容 | Python | Fortran |
| --- | --- | --- |
| 零電流の根 | [`SheathSolver.solve_equilibrium`、`solve_equilibrium_candidates`](../../python-api.md#sheathsolver) | [`solver%solve_equilibrium`、`solve_equilibrium_candidates`](../../fortran-api.md#求解メソッド) |
| 境界電場指定 | 対応していません | [`prescribed_field_input`](../../fortran-api.md#e_h-指定の入力)、`solver%solve_prescribed_field`、`solve_prescribed_field_candidates`、結果は [`prescribed_field_result`](../../fortran-api.md#e_h-指定の結果) |
| 静的評価 | 対応していません | [`evaluate_sheath_state`](../../fortran-api.md#静的評価)（`neutrality_residual_m3`、`boundary_field_squared_v2_m2`、`connection_residual_v2_m2`、`connection_residual_normalized`、`net_current_a_m2`） |
| 太陽高度からの入力 | [`ZhaoParams`](../../python-api.md#zhaoparams)（`sun_elevation_deg`、`solar_wind_speed_mps`、`electron_drift_mode`、`ion_drift_mode`） | [`zhao_equilibrium_input`](../../fortran-api.md#j0-の入力) の同名の成分 |
| 法線の入口条件を直接指定 | [`FixedEntryParams`](../../python-api.md#fixedentryparams) | [`fixed_entry_equilibrium_input`](../../fortran-api.md#j0-の入力)、[`plasma_input`](../../fortran-api.md#物理入力) |
| 構成された法線条件 | `ZhaoParams` の `ion_entry_speed_mps`、`electron_drift_mps`、`emission_density_m3`、`u` | 入力から同じ式で計算します |
| 流束と正味電流 | [`SheathProfile.fluxes(z)`](../../python-api.md#結果) の `Gamma_*_m2s`、`J_net_Apm2` | 結果型の `electron_inward_flux_m2_s`、`ion_inward_flux_m2_s`、`emitted_escape_flux_m2_s`、`net_current_a_m2` |

## 関連する頁

- [Zhao モデルの概要](index.md#zhao-モデル)：系の前提と方程式の全体
- [電位の形](potential-types.md#電位の形type-abc)：Type ごとの $`\phi_{\min}`$ と $`E^2(\phi)`$
- [物理解の判定条件](admissibility.md#物理解の判定)：根を物理解として採る条件
- [数値解法と検証](../../numerics.md#根の探索)：根の方程式の座標変換と探索の手順
- [遠方固定モデル](../fixed/index.md#fixed-reservoir)：遠方の電子密度を固定する閉じ方
