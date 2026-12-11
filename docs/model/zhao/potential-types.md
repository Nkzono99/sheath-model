# 電位の形（Type A / B / C）

<a id="電位の形type-abc"></a>

Zhao モデルの解は、境界から上流までの電位の形で 3 つの Type に分かれます。この頁では、Type A / B / C の定義、それぞれでどの粒子集団がどこにあるか、電位に沿った電荷密度と Poisson の一次積分 $`E^2(\phi)`$、高さ $`z(\phi)`$ の求め方、Type どうしのつながりを書きます。

## 定義

上流の電位を 0 V、境界の電位を $`\phi_H`$、電位の最小値を $`\phi_{\min}`$、放出電子が越える障壁を $`B = \phi_H - \phi_{\min}`$ とします。

| Type | 電位の形 | 背景電子の反射集団 | 放出電子の戻り集団 |
| :---: | --- | --- | --- |
| **A** | 境界と上流の間に極小 $`\phi_m < \min(\phi_H, 0)`$ を持つ（$`\phi_H < 0`$ も可） | 極小より上流側のみ | 極小より境界側のみ |
| **B** | $`\phi_H > 0`$ から上流の 0 V へ単調減少 | なし | 全域（$`B = \phi_H`$） |
| **C** | $`\phi_H < 0`$ から上流の 0 V へ単調増加 | 全域 | なし（$`B = 0`$） |

最小電位は、Type A では内部の極小（$`\phi_{\min} = \phi_m`$）、Type B では上流（$`\phi_{\min} = 0`$）、Type C では境界（$`\phi_{\min} = \phi_H`$）にあります。電子は負電荷なので、電位の極小は電子にとっての障壁です。上流から来る背景電子のうち遅いものは最小電位の手前で折り返し（反射集団）、境界から出る放出電子のうち遅いものも最小電位の手前で折り返します（戻り・捕捉集団）。イオンは正電荷で、電位の高い所で減速されます。

Type A は、極小をはさんで同じ電位を 2 回通ることがあります。そのため密度を評価するときは、極小より境界側（lower）か上流側（upper）かを区別します。

![Type A は内部に電位の極小を持ち、Type B と C は表面から上流へ単調に変化する。上段が電位、下段が電場。](../../figures/sheath_profiles.png)

> 月面の既定の入力（無ドリフト、$`J_z = 0`$）で Type を指定して解いた代表プロファイルです。Type A は太陽高度 60°（$`\phi_H = +3.84`$ V、極小 −0.33 V が高さ 14.9 m）、Type B は 20°（$`\phi_H = +1.62`$ V）、Type C は 10°（$`\phi_H = -4.24`$ V）です。条件とデータは [図と計算例](../../examples.md#profiles) にあります。

下の図は、Type と電位を選んで集団の配置を確かめるためのものです。

<div class="sm-widget" data-widget="zhao-populations"></div>

## 集団の配置

各 Type で、5 つの集団（イオン、背景電子の自由・反射、放出電子の自由・捕捉）がある場所は次のとおりです。式は [背景電子](background-electrons.md#背景電子)、[イオン流体](ions.md#イオン)、[放出電子](emission.md#放出電子) にあります。

| 場所 | イオン | 背景電子・自由 | 背景電子・反射 | 放出電子・自由 | 放出電子・捕捉 |
| --- | :---: | :---: | :---: | :---: | :---: |
| Type A の境界側（lower） | ○ | ○ | — | ○ | ○ |
| Type A の上流側（upper） | ○ | ○ | ○ | ○ | — |
| Type B | ○ | ○ | — | ○ | ○ |
| Type C | ○ | ○ | ○ | ○ | — |

Type A の境界側は Type B と、上流側は Type C と同じ集団の組を持ちます。Type A は、境界側の「捕捉された放出電子が作る負の空間電荷の層」と、上流側の「反射した背景電子を含む層」を、極小でつないだ形です。

## 電荷密度と Poisson の一次積分

各集団の密度は、電位 $`\phi`$ と（$`\phi_H`$、$`\phi_{\min}`$、$`N_e`$）だけで決まるので、電荷密度も電位の関数として書けます。

```math
\rho(\phi) = e\left[n_i(\phi) - n_{e,\mathrm{free}}(\phi) - n_{e,\mathrm{refl}}(\phi) - n_{\mathrm{em,free}}(\phi) - n_{\mathrm{em,capt}}(\phi)\right]
```

Poisson 方程式 $`d^2\phi/dz^2 = -\rho/\varepsilon_0`$ に $`d\phi/dz`$ を掛けて積分すると、$`d(E^2)/d\phi = -2\rho/\varepsilon_0`$ です。$`E = 0`$ の点から積分して、電場の 2 乗を電位の関数として得ます。

```math
E^2(\phi) = \begin{cases}
\dfrac{2}{\varepsilon_0}\displaystyle\int_{\phi}^{0} \rho(\phi')\,d\phi' & (\text{Type B / C：上流の } E = 0 \text{ から}) \\[2ex]
-\dfrac{2}{\varepsilon_0}\displaystyle\int_{\phi_m}^{\phi} \rho(\phi')\,d\phi' & (\text{Type A：極小の } E = 0 \text{ から、境界側と上流側それぞれの } \rho \text{ で})
\end{cases}
```

- **符号の読み方**：負の空間電荷（$`\rho < 0`$）がある電位の範囲では、$`\phi`$ が上がる向きに $`E^2`$ が増えます。正の空間電荷では減ります。
- **電場の向き**：$`E_z = -d\phi/dz`$ なので、電位が高さとともに下がる Type A の境界側と Type B では $`E_z > 0`$、電位が上がる Type A の上流側と Type C では $`E_z < 0`$ です。境界の電場は $`E_H = \pm\sqrt{E^2(\phi_H)}`$ で、Type A / B が正、Type C が負です。
- **Type A の上流側**：極小から積分した $`E^2`$ が上流（$`\phi = 0`$）で 0 に戻る必要があります。これは極小の近くの負の空間電荷と上流に近い側の正の空間電荷が、電位についての積分で打ち消し合うという条件で、[Type A の接続条件](closures.md#type-a-の接続条件) として未知数を決める式の 1 つになります。
- **実数の電場**：$`E^2(\phi) \ge 0`$ がプロファイルの全域で成り立たない根は、物理解として採りません（[物理解の判定条件](admissibility.md#物理解の判定)）。

![月面の既定の入力で無ドリフトの場合に、電位に沿った電荷密度と電場の 2 乗を、Type A の境界側、Type A の上流側、Type B、Type C の 4 つについて示す。Type A の境界側と Type B は負の空間電荷だけで、電場の 2 乗は境界へ向かって増える。Type A の上流側は極小の近くが負、上流の近くが正で、電場の 2 乗は極小と上流の両方で 0 になる。Type C は大部分が正の空間電荷である。](../../figures/model_zhao_charge_field.png)

> 上段が電荷密度 $`\rho/e`$、下段が $`E^2`$ で、横軸は電位です（列ごとに範囲と縦軸の尺度が違います）。Type A（太陽高度 60°）の境界側と Type B（60°）は、捕捉された放出電子による負の空間電荷（境界で −48 cm⁻³）が $`E^2`$ を境界の 2.6 V²/m²（$`E_H = +1.62`$ V/m）まで押し上げます。Type A の上流側は電荷密度が ±0.3 cm⁻³ 以内と小さく、電場は最大でも 14 mV/m で、$`E^2`$ は極小（−0.33 V）と上流（0 V）の両端で 0 です。Type C（10°）は正の空間電荷（最大 1.1 cm⁻³）が主で、境界のごく近くだけ負になり、$`E_H = -0.33`$ V/m です。図の作り方は [図と計算例](../../examples.md#モデルの頁の図) にあります。

## 高さの求め方と上流への近づき方

電位を高さの関数にするには、$`dz = -d\phi/E_z`$ を、境界から電位の経路に沿って積分します（Type A では境界から極小まで下がり、そこから上流へ上がります）。

```math
z = \int \frac{\lvert d\phi' \rvert}{\sqrt{E^2(\phi')}}
```

被積分関数は $`E = 0`$ の点で発散するので、その点での $`E^2`$ の振る舞いが高さを決めます。数値的な扱い（格子の取り方、特異点の処理、打ち切り）は [数値解法と検証](../../numerics.md) の「プロファイルの再構成」にあります。

| 点 | $`E^2`$ の振る舞い | 高さ |
| --- | --- | --- |
| Type A の極小 | $`E^2 \propto \lvert \phi - \phi_m \rvert`$（$`\rho(\phi_m) \ne 0`$） | 積分は収束し、極小は有限の高さ $`z_m`$ にある |
| Type A / C の上流（無ドリフト） | $`E^2 \simeq -\rho'(0)\,\phi^2/\varepsilon_0`$ | 積分は対数的に発散し、電位は減衰長 $`\sqrt{-\varepsilon_0/\rho'(0)}`$ で指数関数的に 0 へ近づく |
| Type B の上流 | $`E^2 \simeq -\dfrac{4eC}{3\varepsilon_0}\,\phi^{3/2}`$（$`C \le 0`$ は [上流漸近条件](admissibility.md#type-b-の上流漸近条件) の係数） | 積分は収束し、電位は有限の高さ $`z_0`$ で 0 に達する（$`\phi \propto (z_0 - z)^4`$）。その先は $`\phi = 0`$、$`E = 0`$ の一様な状態 |

月面の既定（太陽高度 60°、無ドリフト）では、Type A の極小は高さ 14.9 m、上流側の減衰長は 12.0 m（長さの尺度 $`\lambda_s = 1.378`$ m の 8.7 倍）です。Type B は高さ 22.6 m（ドリフトありでは 19.4 m）で 0 V に達します。Type A は Type B より遠くまで電位の構造が続きます。

ドリフトのある Type A / C は、上流のごく近くで $`E^2`$ が負になる狭い電位幅を持ち、厳密には $`\phi = 0`$ へつながりません（[上流の帯](upstream-band.md#ドリフトのある-ac-と上流の帯)）。

## Type どうしのつながり

3 つの Type は、極小の位置が端へ寄る極限でつながっています。

- **A と B**：Type A の極小が上流へ寄る極限（$`\phi_m \to 0^-`$）では、上流側の層と反射集団がなくなり、Type A の式は Type B の式になります。月面の既定（太陽高度 60°、無ドリフト）で背景電子温度だけを下げると、Type A の極小は $`T_e = 12`$ eV の −0.332 V から 8.6 eV で −0.032 V、7.5 eV で −0.001 V と浅くなり、同じ入力の Type B の根（8.6 eV で $`\phi_H = +4.621`$ V、Type A は +4.576 V）に近づきます。2 つが出会う $`T_e \approx 7.26`$ eV は、Type B の上流漸近条件の係数 $`C`$ が 0 になる点です。
- **A と C**：Type A の極小が境界へ寄る極限（$`\phi_m \to \phi_H < 0`$）では、境界側の層と捕捉集団がなくなり、境界の電場が 0 に近づきます。この極限は、Type C の $`E_H = 0`$ 端点として表現されます。月面の既定（無ドリフト）で太陽高度を下げると、11.8° の Type A（$`\phi_H = -1.786`$ V、$`\phi_m = -1.808`$ V、$`E_H = +0.04`$ V/m）が約 11.7° で Type C に移り、11.6° では Type C（$`\phi_H = -1.981`$ V）だけになります。さらに下げると Type C の境界電場は負に大きくなります（10° で −0.33 V/m）。
- **B と C**：$`\phi_H = 0`$ が境です。そこでは電位が全域で 0 の平坦な状態になります。

境界の電場が 0 になる状態について、次の点に注意してください。

- $`E_H = 0`$ は平坦プロファイル（$`\phi \equiv 0`$）だけを意味しません。電荷密度の符号が途中で変わる非平坦な Type B / C の根でも、Poisson の一次積分が境界でちょうど 0 になれば $`E_H = 0`$ を取り得ます。たとえば月面の既定の太陽高度 20°（無ドリフト）で $`E_H = 0`$ を指定すると、$`\phi_H = -5.45`$ V の Type C が得られます（正味電流は $`J_z = -0.72`$ µA/m² で、零電流の解ではありません）。
- 正の規格化密度 $`N_e > 0`$ を持つ平坦状態は、$`E_H`$ 指定探索の候補の一つに含まれます。平坦な状態の準中性は $`n_{i\infty} = \tfrac{1}{2} N_e (1 + \mathrm{erf}\,u) + \tfrac{1}{2} N_{\mathrm{em}}`$ なので、$`N_{\mathrm{em}} < 2 n_{i\infty}`$ のときに限ります。放出源のない無ドリフトの入力では $`N_e = 2 n_{i\infty}`$ です。
- Type A の極小が境界へ近づく極限（$`\phi_m \to \phi_H < 0`$）は、Type C の $`E_H = 0`$ 端点として表現されます。

## 数値例（月面の既定）

月面の既定の入力で、$`J_z = 0`$ の根を Type を指定して探した結果です。ドリフトありは [上流の帯](upstream-band.md#ドリフトのある-ac-と上流の帯) を `upstream_band_tolerance = 0.5` で受理しています。A の欄は $`\phi_H`$ / $`\phi_m`$ [V]、B と C の欄は $`\phi_H`$ [V]、「—」は物理解が見つからないことを表します。

| 太陽高度 | 無ドリフト A | 無ドリフト B | 無ドリフト C | ドリフトあり A | ドリフトあり B | ドリフトあり C |
| ---: | :---: | ---: | ---: | :---: | ---: | ---: |
| 90° | +4.529 / −0.190 | +4.787 | — | +3.222 / −1.088 | +4.495 | — |
| 60° | +3.840 / −0.332 | +4.279 | — | +2.654 / −1.190 | +4.059 | — |
| 30° | +1.459 / −0.927 | +2.621 | — | +0.686 / −1.550 | +2.533 | — |
| 20° | +0.022 / −1.304 | +1.616 | — | −0.544 / −1.778 | +1.566 | — |
| 15° | −0.965 / −1.568 | +0.919 | — | −1.418 / −1.957 | +0.884 | — |
| 12° | −1.728 / −1.789 | +0.387 | — | −2.115 / −2.130 | +0.361 | — |
| 10° | — | — | −4.238 | — | — | −4.798 |
| 5° | — | — | −12.804 | — | — | −13.210 |

- 太陽高度が高いと放出が強く、境界は正に帯電します（Type A または B）。低いと放出が弱まり、背景電子の流入が勝って境界は負になります（Type C）。
- 12° 以上では Type A と Type B の根がともにあります。2 つの根は $`N_e`$ が違います（[仮定と解釈](../../interpretation.md#zhao-の読み方)）。
- Type A は境界が負でも成り立ちます（15°、12°）。12° では極小が境界のすぐ近くにあり（$`\phi_H - \phi_m`$ が無ドリフトで 0.06 V）、Type C への移り変わりの手前です。
- ドリフトがあると、Type A の境界電位は 0.4〜1.3 V 下がり、極小は深くなります。

```python
from sheath_model import SheathSolver, ZhaoParams

solver = SheathSolver()
for elevation, branch in ((60.0, "A"), (60.0, "B"), (10.0, "C")):
    params = ZhaoParams(sun_elevation_deg=elevation, electron_drift_mode="zero")
    profile = solver.solve_profile(params, branch=branch)
    root = profile.equilibrium
    print(f"{elevation:.0f} deg {root.branch}: {root.surface_potential_v:+.3f} V, "
          f"{root.minimum_potential_v:+.3f} V, E_H = {profile.electric_field_v_m[0]:+.3f} V/m")
# 60 deg A: +3.840 V, -0.332 V, E_H = +1.624 V/m
# 60 deg B: +4.279 V, +0.000 V, E_H = +1.626 V/m
# 10 deg C: -4.238 V, -4.238 V, E_H = -0.328 V/m
```

## API との対応

| 内容 | Python | Fortran |
| --- | --- | --- |
| Type の指定 | `solve_equilibrium(..., branch="A")`。`"auto"` は A → B → C（`ZhaoParams` で太陽高度が 20° 未満なら C → A → B）の順で最初の物理解（[`SheathSolver`](../../python-api.md#sheathsolver)） | 入力型の `branch` 成分（[`zhao_equilibrium_input`](../../fortran-api.md#j0-の入力)） |
| すべての Type の根 | `solve_equilibrium_candidates` | [`solve_equilibrium_candidates`](../../fortran-api.md#求解メソッド) |
| 結果の Type、$`\phi_H`$、$`\phi_{\min}`$ | [`EquilibriumResult`](../../python-api.md#結果) の `branch`、`surface_potential_v`、`minimum_potential_v` | [`sheath_equilibrium_result`](../../fortran-api.md#j0-の結果) の同名の成分 |
| 電位での密度（A は側を選ぶ） | `EquilibriumResult.density(potential_v, side="lower" / "upper")` | [`evaluate_density`](../../fortran-api.md#局所密度) |
| $`z`$、$`\phi(z)`$、$`E(z)`$、極小の高さ | [`SheathProfile`](../../python-api.md#結果) の `z_m`、`potential_v`、`electric_field_v_m`、`turning_height_m` | [`sheath_profile_result`](../../fortran-api.md#プロファイル) |
| 境界の $`E^2`$（符号付き） | プロファイルの `electric_field_v_m[0]` | [`evaluate_sheath_state`](../../fortran-api.md#静的評価) の `boundary_field_squared_v2_m2`、`electric_field_v_m` |

結果の `minimum_potential_v` は、Type B では 0、Type C では `surface_potential_v` と同じ値です。

## 関連する頁

- [Zhao モデルの概要](index.md#zhao-モデル)：系の前提と方程式の全体
- [閉じ方と未知数](closures.md#閉じ方と未知数)：Type ごとの未知数と条件
- [物理解の判定条件](admissibility.md#物理解の判定)：$`E^2 \ge 0`$ と Type B の上流漸近条件
- [仮定と解釈](../../interpretation.md#zhao-の読み方)：Type A と B の共存の読み方
- [固定入射モデルの分岐判定](../fixed/branch-criterion.md#fixed-criterion)：遠方の電子分布を固定したときに谷ができる条件
