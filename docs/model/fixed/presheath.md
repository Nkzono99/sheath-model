# 外側領域付きモデル

<a id="presheath"></a>

遠方 0 V の電子分布を固定したまま、壁から遠方までを **薄い無衝突シース** と **準中性の外側領域** に分けて解くモデルです（Python と Fortran の `solve_presheath`）。この頁では、系の分け方、外側領域に加える仮定（電子の置換）、解く方程式と未知数、解の出力を説明します。置換の速さの決め方は [置換則](replacement.md#置換則)、解の種類は [外側領域付きモデルの枝](branches.md#presheath-branches) にあります。

## 系の分け方

![固定入射モデルの A 解を、無衝突シースと準中性の外側領域に分けて描いた図。左上はシースの電位で、壁から谷へ下がり準中性域の端の電位へ近づく。右上は外側領域の電位で、端の電位から遠方の 0 V へ戻る。右下は外側領域の電子密度の内訳で、端では光電子と跳ね返った太陽風電子が合わせて約半分を占め、距離とともに置換された電子に入れ替わる。](../../figures/model_outer_structure.png)

> 太陽高度 60°・電子ドリフト 1000 km/s の `A` 解を、滞在時間に比例する置換で解いたものです（[置換則の図](replacement.md#置換則) と同じ解。再生成は [図と計算例](../../examples.md#モデルの頁の図)）。左上の横軸は壁からの高さ [m]、右の横軸は準中性域の端からの距離を置換長 $`\ell`$ で測った $`\tau`$ です。シースは約 100 m で端の電位（−9.77 V）に近づき、外側領域の電位は $`\tau = 2`$ で −0.53 V まで戻ります。右下の内訳では、端（$`\tau = 0`$）で電子の 29% が谷を越えて抜けた光電子、17% がシースで跳ね返った太陽風電子で、$`\tau = 2`$ ではそれぞれ 2%、3% に減り、置換された電子が 20% を占めます。

| 領域 | 位置の座標 | 電位を決める式 | 粒子の扱い |
| --- | --- | --- | --- |
| 無衝突シース | 壁からの高さ $`z`$ [m]。厚さはデバイ長の 10 倍程度 | Poisson 方程式 | 無衝突。各粒子は法線方向の全エネルギーを保存する |
| 準中性の外側領域 | 準中性域の端からの距離 $`\tau = z/\ell`$（$`\ell`$ は置換長） | 各高さの準中性 $`n_e = n_i`$ | 電子は無衝突の運動に加えて、遠方の分布へ置換される。イオンは無衝突の流体 |
| 遠方 | $`\tau \to \infty`$ | 0 V（入力） | 入力の電子分布（[入力と粒子集団](populations.md)）。全電子密度 ＝ イオン密度 |

2 つの領域の境が **準中性域の端**（シース端）で、その電位 $`\phi_d`$ は未知数です（解の `band_potential_v`）。遠方の電子の密度と分布を固定すると、端で遠方へ向かう電子（谷を越えて抜けた放出電子と、シースで跳ね返った遠方の電子）は、遠方で同じ向きに進む電子と密度も分布も違うので、端は遠方と同じ電位では中性になりません（[仮定と解釈 5.1 節](../../interpretation.md#固定入射の読み方)）。

領域を分けられるのは、2 つの長さが桁違いだからです。月面の既定の入力では、デバイ長 $`\lambda_D \approx 9`$ m に対し、滞在時間に比例する置換の置換長は $`\ell \approx 8900`$ km です。外側領域の空間電荷は $`(\lambda_D/\ell)^2`$ の程度なので、外側では Poisson 方程式を解かずに準中性から電位を決め、シースでは置換を無視します。準中性域はこの尺度の違いから現れるもので、別に置いた仮定ではありません。

## シースの方程式

シースでは、粒子の密度はその場の電位だけで決まります。イオンは [超音速の流体](../zhao/ions.md#イオン)、電子は遠方での法線エネルギーと向きで分けた軌道ごとに、壁か谷で跳ね返るか吸収されるかを追います（[入力と粒子集団](populations.md)）。電荷密度 $`\rho(\phi)`$ が電位の関数になるので、Poisson 方程式は一次積分できます。

```math
\frac{d^2\phi}{dz^2} = -\frac{\rho(\phi)}{\varepsilon_0}
\quad\Longrightarrow\quad
E^2(\phi) = E^2(\phi_d) - \frac{2}{\varepsilon_0}\int_{\phi_d}^{\phi} \rho(\phi')\,d\phi'
```

シースの解は、次の条件を満たします。

- **端の条件**：準中性域の端で電荷密度と電場がどちらも 0（$`\rho(\phi_d) = 0`$、$`E(\phi_d) = 0`$）。シースの電位は高さとともに端の値へ漸近するので、プロファイル（`sheath_z_m`、`sheath_potential_v`）は端の手前で打ち切って返します。
- **壁の零電流**：壁に届く遠方の電子の流束 ＝ イオンの流束 ＋ 壁へ戻らない放出電子の流束。壁電位を与えてこの式を外すこともできます（[壁電位を指定した解](at-wall.md#fixed-reservoir-at-wall)）。
- **電場の二乗が負にならない**：壁から端までの全ての電位で $`E^2(\phi) \ge 0`$。谷のある解では、谷で $`E = 0`$ です。

谷が 0 V 以下の `A` と `C` では、谷（`C` では壁）を越えて外へ出た電子は遠方での法線エネルギーが正なので、外側領域のどこでも跳ね返されません。壁へ戻る電子がシースの中だけで決まるので、シースは外側領域と切り離して先に解けます。それ以外の枝では、放出電子の一部が外側領域で折り返して壁へ戻るので、シースと外側領域を一緒に解きます（[枝](branches.md#presheath-branches)）。

## 外側領域に仮定が要る理由

無衝突・定常・一次元のままでは、各粒子集団の密度はその場の電位だけで決まります。準中性の条件 $`n_e(\phi) = n_i(\phi)`$ は電位だけの式になるので、準中性の領域では電位が一定値に固定され、端の電位 $`\phi_d`$ と遠方の 0 V をつなげません（[仮定と解釈 7.1 節](../../interpretation.md#上の閉じ方)）。

準中性のまま電位が変わるには、同じ電位でも電子の密度が場所ごとに違う必要があります。そこで外側領域だけに、電子の分布が遠方の分布へ入れ替わっていく過程を加えます。上空で電子の分布を変える過程（磁束管の入れ替わり、波による散乱など）を 1 つの緩和項で代表させる、現象論的な閉じ方です。

<a id="presheath-replacement"></a>

## 仮定：外側領域での電子の置換

外側領域の電子の分布関数 $`f(z, v_z)`$ は、無衝突の Vlasov 方程式に、置換先 $`f_{\mathrm{R}}`$ へ戻す緩和項を加えた式に従うとします。

```math
v_z \frac{\partial f}{\partial z} + \frac{e}{m_e}\frac{d\phi}{dz}\frac{\partial f}{\partial v_z} = -\nu\,(f - \gamma f_{\mathrm{R}})
```

| 記号 | 意味 |
| --- | --- |
| $`\nu`$ | 緩和の速さ [s⁻¹]。3 つの [置換則](replacement.md#置換則) から選ぶ |
| $`f_{\mathrm{R}}`$ | 置換先の分布。遠方の分布から決まる（下の式） |
| $`\gamma`$ | 置換先の倍率。滞在時間に比例する置換と距離に比例する置換では 1、数を保存する置換では各高さで電子の数の保存から決める |

**置換先**は、遠方での法線エネルギー $`E = \tfrac{1}{2} m_e v_z^2/e - \phi`$ [eV] と向きだけで決まります。遠方の法線速度分布を $`f_\infty(v)`$ とすると、

```math
f_{\mathrm{R}}(E, \pm) =
\begin{cases}
f_\infty\!\left(\pm\sqrt{2eE/m_e}\right) & (E \ge 0) \\
f_\infty(0) & (E < 0)
\end{cases}
```

です。$`E \ge 0`$ では遠方の同じ向きの分布をエネルギー保存で運んだもの、$`E < 0`$（正の電位の中で閉じた軌道）では遠方の速度 0 の値です。$`f_{\mathrm{R}}`$ は軌道に沿って一定なので、緩和項は軌道に沿った常微分方程式 $`df/dt = -\nu\,(f - \gamma f_{\mathrm{R}})`$ になり、$`\gamma`$ が一定の区間では次のように解けます。

```math
f = \gamma f_{\mathrm{R}} + (f_0 - \gamma f_{\mathrm{R}})\,e^{-\theta}, \qquad \theta = \int \nu\,dt
```

$`f_0`$ は軌道が区間に入ったときの値、$`\theta`$ は置換の進み具合を表す指数です。置換先とずれた電子は $`e^{-\theta}`$ の割合だけ元のまま残り、残りが置換先の分布に入れ替わります。

この仮定の範囲と帰結は次のとおりです。

- **適用する範囲**：外側領域だけです。シースは無衝突のまま解き、そのために置換長 $`\ell`$ がシースの厚さより十分長いとします。イオンは置換しません。
- **境界**：シース端では壁側から来る電子（谷を越えた放出電子と、シースで跳ね返った遠方の電子）の分布、遠方では入ってくる遠方の分布を与えます。遠方から入ってくる電子は置換先そのものなので、どの高さでも遠方の分布のままです。
- **電流**：緩和項は電子だけを生み消しします。滞在時間に比例する置換と距離に比例する置換では、外側領域で電子の流束が保存されず、法線電流は端での値（壁の電流）から遠方の分布の電流 $`e(n_{e\infty} u_d - \Gamma_i)`$（$`u_d`$ は壁向きの電子ドリフト）へ変わります。両端で電流が閉じるのは、電子の法線ドリフトがイオンの法線速度に等しいときです。ドリフトのない遠方分布では、イオン電流がまるごと外側領域で生まれます。数を保存する置換では、各高さで生まれる電子と消える電子が等しく、外側領域のどこでも電流は端の値（零電流の解では 0）のままです。そのために、遠方の分布が電流を持たないこと（電子の法線ドリフト ＝ イオンの法線速度）を入力に要求します（[仮定と解釈 7.4 節](../../interpretation.md#置き換えと電流)）。
- **過程との関係**：どの置換則も特定の散乱過程から導いたものではありません。どの過程に近いかは [置換則の選び方](replacement.md#どれを選ぶか)、結果のどこに効くかは [仮定と解釈 第 7 節](../../interpretation.md#上の閉じ方) にあります。

## 外側領域の電位

外側領域では、各高さ $`\tau`$ で

```math
n_e\bigl(\tau;\ \phi(\cdot)\bigr) = n_i\bigl(\phi(\tau)\bigr)
```

を満たすように電位を決めます。イオン密度はその場の電位だけの関数ですが、電子密度は、その高さを通る各軌道が端からそこまでにたどった電位（指数 $`\theta`$ を通して）にも依ります。このため同じ電位でも高さによって電子密度が違い、準中性を保ったまま電位が端の値から遠方の値へ変わります。上の図の右下が、この内訳です。置換が進むにつれて、遠方へ向かう電子は遠方の外向きの分布に近づき、$`\theta \gg 1`$ で全電子密度が遠方の密度に、電位が 0 V に戻ります。

解くときは、$`\tau`$ の節点で準中性を課します。外側で折り返して壁へ戻る電子がない枝では端から遠方へ順に解き、ある枝では全節点を連立して解きます（[数値解法と検証](../../numerics.md#根の探索)）。解は $`\tau`$ の関数として決まり、置換長 $`\ell`$（$`t_{\mathrm{conv}}`$ や $`\lambda`$）は $`\tau`$ を長さに直すときだけに入ります。外側領域は平面・一次元のまま扱うので、$`\ell\tau`$ は置換の進み具合を長さに直した目安で、高度の分布としては読めません（[置換則](replacement.md#置換則)）。

## 未知数と方程式

入力は、遠方の電子分布、イオンの密度・法線速度・温度、放出電子のスペクトル（[入力と粒子集団](populations.md)）と、置換則、枝の指定です。置換長は入力にありません。

| 解く部分 | 未知数 | 決める式 |
| --- | --- | --- |
| シース（谷が 0 V 以下の `A`） | 壁電位 $`W`$、谷の電位 $`\phi_m`$、端の電位 $`\phi_d`$ | 壁の零電流、端の準中性 $`\rho(\phi_d) = 0`$、谷と端の両方で電場が 0（$`\int_{\phi_m}^{\phi_d}\rho\,d\phi = 0`$） |
| シース（`C`） | 壁電位 $`W`$、端の電位 $`\phi_d`$（壁の電場は結果） | 壁の零電流（放出電子はすべて抜ける）、端の準中性 |
| 外側領域 | 各節点の電位 $`\phi(\tau_k)`$ | 各節点の準中性 |
| 谷が正の `A`、`B_out`、`B_nw` | 上の未知数を一緒に解く。外側で折り返して壁へ戻る放出電子が、壁の電流とシースの密度に入る | 上の式の連立 |
| 数を保存する置換 | 節点の間ごとの倍率 $`\gamma`$ | 各節点で電子の正味流束が端での値に等しい |

## 解の出力

| 量 | Python（`PresheathSolution`） | Fortran（`presheath_result`） |
| --- | --- | --- |
| 枝と置換則 | `branch`, `replacement` | `branch`, `replacement` |
| 壁電位、端の電位、谷の電位 [V] | `wall_potential_v`, `band_potential_v`, `minimum_potential_v`（谷がなければ `None`） | `wall_potential_v`, `band_potential_v`, `minimum_potential_v`（`has_minimum` が谷の有無） |
| シースのプロファイル | `sheath_z_m`, `sheath_potential_v`, `sheath_field_v_m` | 同じ名前。壁の電場は `wall_field_v_m` |
| 外側領域の電位 | `outer_tau`, `outer_potential_v` | 同じ名前 |
| 外側領域の法線電流 [A/m²] | `outer_current_a_m2` | 同じ名前 |
| 区間ごとの率の割合 $`a`$ と倍率 $`\gamma`$、係数 $`\beta`$ | `outer_time_share`, `outer_amplitude`, `time_share_coefficient` | 同じ名前 |
| 外側で折り返し、置換されて壁へ戻る放出電子の表 | `replaced_return_energy_ev` ほか | 同じ名前 |
| 残差 | `current_residual_a_m2`, `outer_neutrality_residual_m3` | 同じ名前 |

成分の単位と配列の長さは [Python API](../../python-api.md#fixed-reservoir) と [Fortran API](../../fortran-api.md#fixed-reservoir-results) にあります。

## 計算例

月面の既定の入力（太陽高度 60°、太陽風 8.7 cm⁻³・12 eV・468 km/s、光電子 64 cm⁻³・2.2 eV）で、電子の法線ドリフトをイオンの法線速度に等しくした場合を、3 つの置換則で解きます。

```python
import math

import numpy as np

from sheath_model import FixedReservoir, MaxwellianElectrons, MaxwellianEmission, solve_presheath

QE, ME = 1.602176634e-19, 9.1093837015e-31
normal_speed = 468e3 * math.sin(math.radians(60.0))           # ion speed along the normal [m/s]
reservoir = FixedReservoir(
    (MaxwellianElectrons(8.7e6, 12.0, normal_speed),),        # density [m^-3], temperature [eV], drift [m/s]
    8.7e6, normal_speed,                                      # ion density [m^-3] and normal speed [m/s]
)
emission_density = 64e6 * math.sin(math.radians(60.0))
emission = MaxwellianEmission(emission_density * math.sqrt(2 * QE * 2.2 / ME) / (2 * math.sqrt(math.pi)), 2.2)

for law in ("time", "distance", "conserving"):
    s = solve_presheath(reservoir, emission, replacement=law)
    at_one = float(np.interp(1.0, s.outer_tau, s.outer_potential_v))
    print(f"{law:10s} {s.branch}  wall {s.wall_potential_v:+.4f} V  valley {s.minimum_potential_v:+.4f} V  "
          f"edge {s.band_potential_v:+.4f} V  phi(tau=1) {at_one:+.3f} V  "
          f"largest outer current {np.max(np.abs(s.outer_current_a_m2)):.1e} A/m^2")
```

```text
time       A  wall +1.1296 V  valley -2.7623 V  edge -1.9124 V  phi(tau=1) +0.118 V  largest outer current 6.9e-08 A/m^2
distance   A  wall +1.1296 V  valley -2.7623 V  edge -1.9124 V  phi(tau=1) -0.677 V  largest outer current 6.5e-09 A/m^2
conserving A  wall +1.1296 V  valley -2.7623 V  edge -1.9124 V  phi(tau=1) -0.587 V  largest outer current 1.1e-18 A/m^2
```

谷が 0 V 以下の `A` なので、壁・谷・端の電位は置換則に依らず、外側領域の電位と電流だけが変わります。イオン電流は $`5.6 \times 10^{-7}`$ A/m² で、外側を流れる電流は滞在時間に比例する置換でその 12%、距離に比例する置換で 1.2%、数を保存する置換では数値誤差です。滞在時間に比例する置換では、外側の電位が $`\tau = 1`$ で 0 V を越えています（[置換則による違い](replacement.md#置換則による違い)）。

## 関連する頁

- 置換の速さ $`\nu`$ の 3 つの決め方と、結果の違い → [置換則](replacement.md#置換則)
- `A`、`B_out`、`B_nw`、`C` の定義、試す順、受理の条件 → [外側領域付きモデルの枝](branches.md#presheath-branches)
- 壁電位を与えて壁電流を求める解 → [壁電位を指定した解](at-wall.md#fixed-reservoir-at-wall)
- 上端を 0 V に固定する別の閉じ方 → [有限箱](finite-column.md)
- 仮定が結果のどこに効くか → [仮定と解釈 第 7 節](../../interpretation.md#上の閉じ方)
