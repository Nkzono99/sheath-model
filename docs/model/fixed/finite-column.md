# 有限箱

<a id="finite-column"></a>

有限箱（`solve_finite_column`）は、壁から有限の高さ $`H`$ に 0 V の上端を置き、上端から入ってくる電子とイオンの分布を固定して、壁の電流が 0 になる電位の形を求めます。箱全体が無衝突で、上空についての追加の仮定（電子の置換）を使いません。粒子シミュレーションの箱と同じ条件で比べるときに使います。この頁では、設定、未知数と式、3 つの枝、箱の高さへの依存、出力を説明します。

## 仮定

- 壁は $`z = 0`$、上端は $`z = H`$ で、上端の電位を 0 V とします。
- 上端から入ってくる電子は、遠方の分布 $`f_\infty`$ の壁向きの半分です。イオンは上端で遠方の密度と速度を持ちます（[入力と粒子集団](populations.md#fixed-populations)）。
- 上端から出ていく電子（箱を抜けた放出電子と、箱の中で跳ね返った電子）は戻りません。
- 上端の電場は指定しません。解の一部として決まります。
- 箱の中は無衝突で、粒子は法線方向の全エネルギーを保存します。Poisson 方程式は箱全体で解きます（準中性を仮定する領域はありません）。
- 壁は放出源を除いて完全吸収で、壁の電流は 0 です。

上端は、0 V で遠方の分布を供給し続ける面を有限の高さに置いたものです。遠方（[外側領域付きモデル](presheath.md#presheath) の $`\tau \to \infty`$）とは違い、上端で電荷中性も無電場も要求しません。

## 未知数と式

電位が単調な区間では、各集団の密度は、その点の電位 $`\phi`$ と、経路の最低電位 $`\phi_{\min}`$、壁電位 $`W`$ だけで決まります（[電位のある点での電子の集団](populations.md#fixed-populations)）。式は次の 3 つです。

**壁の零電流**

```math
\Gamma_{e,\mathrm{in}}(-\phi_{\min}) - \Gamma_i - G(W - \phi_{\min}) = 0
```

$`\Gamma_{e,\mathrm{in}}(d)`$ は深さ $`d`$ を越えて壁へ届く電子の流束、$`\Gamma_i`$ はイオンの流束、$`G(B)`$ は障壁 $`B`$ を越えて抜ける放出電子の流束です。

**Poisson 方程式の一次積分**

Poisson 方程式 $`d^2\phi/dz^2 = (e/\varepsilon_0)(n_e - n_i)`$ に $`d\phi/dz`$ を掛けて積分すると、電場 $`E = -d\phi/dz`$ の二乗が電位の関数として決まります。

```math
E^2(\phi) = E_0^2 + \frac{2e}{\varepsilon_0}\int_{\phi_0}^{\phi}\big[n_e(\phi') - n_i(\phi')\big]\,d\phi'
```

$`\phi_0`$ は基準の点の電位、$`E_0`$ はそこでの電場です。

**長さ**

電位が単調な区間の長さは $`\int d\phi/\lvert E(\phi)\rvert`$ です。区間の長さの和が箱の高さ $`H`$ に等しいという条件が、残った 1 つの未知数を決めます。

未知数は枝ごとに次のとおりです。

| 枝 | 電位の形 | 最低電位 | 零電流で決まるもの | 長さ ＝ $`H`$ で決まるもの |
| --- | --- | --- | --- | --- |
| `B` | 壁が正で、上端へ単調に下がる | 上端（0 V） | 壁電位 $`W`$（$`G(W) = \Gamma_{e,\mathrm{in}}(0) - \Gamma_i`$） | 上端の電場 |
| `C` | 壁が負で、上端へ単調に上がる | 壁 | 壁電位 $`W`$（$`\Gamma_{e,\mathrm{in}}(-W) = \Gamma_i + \Gamma_{\mathrm{out}}`$。放出電子は全部抜ける） | 上端の電場 |
| `A` | 壁と上端の間に谷がある | 谷（$`\phi_m = -\psi`$） | 谷の深さ $`\psi`$ ごとの障壁 $`B(\psi)`$ と壁電位 $`W = B - \psi`$（$`G(B) = \Gamma_{e,\mathrm{in}}(\psi) - \Gamma_i`$） | 谷の深さ $`\psi`$ |

![十分高い有限箱の電位の模式図。左の A は壁のシース内に谷を持ち、中央の B_out 相当は平らな準中性域より上の上端近くに浅い谷を持つ。右の B_nw 相当は谷がなく、正電位の準中性域から上端の 0 V まで単調に下がる。](../../figures/interpretation_finite_column.png)

> 十分高い箱での電位の形の模式図です（[仮定と解釈 7.5 節](../../interpretation.md#上の閉じ方) と同じ図）。水色は平らな準中性の高さ、淡い橙色は電位を上端の 0 V につなぐ非中性の層です。この頁の枝の名前では、左と中央が谷のある `A`、右が単調な `B` です。外側領域付きモデルの `B_out`・`B_nw` との対応は下の [外側領域付きモデルとの関係](#外側領域付きモデルとの関係) にあります。

### 単調な解（`B` と `C`）

単調な解では最低電位が箱の端にあるので、壁電位は零電流だけで決まり、箱の高さに依りません。半 Maxwell 源の `B` では

```math
W = T_{\mathrm{em}}\,\ln\frac{\Gamma_{\mathrm{out}}}{\Gamma_{e,\mathrm{in}}(0) - \Gamma_i}
```

です。`B` は $`0 < \Gamma_{e,\mathrm{in}}(0) - \Gamma_i < \Gamma_{\mathrm{out}}`$（0 V の面を通る電子とイオンの流束の差を、放出電子の一部の脱出で打ち消せる）のとき、`C` は $`\Gamma_{e,\mathrm{in}}(0) - \Gamma_i > \Gamma_{\mathrm{out}}`$（放出電子が全部抜けても足りない）のときの形です。

残る未知数は上端の電場 $`E_{\mathrm{top}}`$ です。上端を基準にとると $`E^2(\phi) = E_{\mathrm{top}}^2 + F(\phi)`$（$`F`$ は上端からの電荷の積分の項）で、$`E_{\mathrm{top}}^2`$ を大きくすると電場が全体に強くなり、箱は短くなります。高さ $`H`$ に合う $`E_{\mathrm{top}}`$ を探します。$`E^2`$ は箱の中で負になれないので、$`E_{\mathrm{top}}^2`$ には下限があり、単調な解で届く高さには次の 2 通りがあります。

- **上端の電場が先に 0 になる**（$`F \ge 0`$。上端のすぐ下から電子が過剰）：$`E_{\mathrm{top}} = 0`$ のときの長さが、単調な解で届く最大の高さ $`H_{\max}`$ です（出力の `monotone_max_height_m`）。上端の電荷は 0 でないので、この長さは有限です。
- **箱の内部で電場と電荷が同時に 0 に近づく**（$`F`$ が内部の電位で最小になる）：その電位は $`n_e = n_i`$ を満たす準中性の電位で、そこでの電場を 0 に近づけると、その高さに平らな区間ができて長さがいくらでも伸びます。単調な解に高さの上限はなく、`monotone_max_height_m` は無限大です。

### 谷のある解（`A`）

谷では電場が 0 です。谷の深さ $`\psi`$ を与えると、零電流から障壁 $`B(\psi)`$ と壁電位が決まり、谷を基準にした一次積分

```math
E^2 = \frac{2e}{\varepsilon_0}\int_{\phi_m}^{\phi}\big[n_e(\phi') - n_i(\phi')\big]\,d\phi'
```

から、谷の壁側（谷から壁まで電位差 $`B`$）と上端側（谷から上端まで電位差 $`\psi`$）の長さが決まります。2 つの長さの和が $`H`$ に等しくなる $`\psi`$ を探します。両側で式が違うのは、壁側には壁へ戻る放出電子が、上端側には谷で跳ね返る遠方の電子がいるためです（この差は [`turning_field_difference`](branch-criterion.md#turning-field-difference) の量です）。

探す範囲は、放出電子が全部抜ける深さ（`B` の条件では 0）から、放出電子が全く抜けない深さ（$`\Gamma_{e,\mathrm{in}}(\psi) = \Gamma_i`$）までです。この範囲を浅い側から走査し、長さの和が $`H`$ を横切る最初の深さを解にします。

## 箱の高さへの依存

**低い箱は単調、高い箱は谷を持つ**

$`H \le H_{\max}`$ の箱では単調な解があり、壁電位は $`H`$ に依りません。$`H`$ が $`H_{\max}`$ を超えると、上端に深さ 0 の谷が現れて `A` に移り、箱が高くなるにつれて谷が深くなります。2 つの解は $`H_{\max}`$ で連続につながります（月面の既定の入力・太陽高度 60° では、$`H_{\max}`$ = 6.632 m の 0.1% 上で谷 −1.4 µV、壁電位は `B` の +3.027175 V に対し +3.027174 V）。

**十分高い箱では値が高さに依らなくなる**

箱の中に、電場と電荷が同時に 0 になる準中性の高さができる条件では、谷の深さがある値 $`\psi_\infty`$ に近づくにつれて、その高さの平らな区間が伸び、箱の高さは対数的に発散します。

```math
H \simeq \mathrm{const} + \lambda\,\ln\frac{1}{\lvert\psi_\infty - \psi\rvert},
\qquad
\lambda = \left[\frac{e}{\varepsilon_0}\,\frac{d(n_e - n_i)}{d\phi}\right]^{-1/2}
```

$`\lambda`$ は準中性の高さでの遮蔽の長さで、微分はその電位での値です。逆に言うと、箱を $`\lambda`$ だけ高くするごとに、谷の深さと壁電位は高い箱の極限へ $`1/e`$ ずつ近づきます。箱が $`\lambda`$ の数倍より高ければ、解は箱の高さに依らず、準中性の高さより下の構造は上端の位置から切り離されます。

| 条件 | $`H_{\max}`$ [m] | 低い箱（`B`）の壁電位 [V] | 高い箱の極限：壁 / 谷 / 準中性の高さの電位 [V] | 谷の位置 | $`\lambda`$ [m] |
| --- | ---: | ---: | ---: | --- | ---: |
| 月面の既定・60°・ドリフトあり（$`R`$ = 2.56） | 6.632 | +3.0272 | +1.1296 / −2.7623 / −1.9124 | 壁から 11.98 m | 13.84 |
| 月面の既定・20°・ドリフトなし（$`R`$ = 3.54） | 4.520 | +0.8749 | −0.4142 / −1.7443 / −0.4414 | 壁から 7.34 m | 12.3（図の勾配） |
| 一様な流れ・$`T_e`$ = 5 eV（$`R`$ = 1.07） | 10.254 | +8.7801 | +8.7143 / −0.4277 / −0.4248 | 壁から 25.1 m | 7.26 |
| 一様な流れ・$`T_e`$ = 4 eV（$`R`$ = 0.885） | 14.555 | +9.1949 | +9.2038 / −0.1492 / −0.1398 | 上端の 11.84 m 下 | 7.08 |

「ドリフトあり」は電子ドリフト ＝ イオンの法線速度、一様な流れは [分岐判定の数値例](branch-criterion.md#fixed-criterion) と同じ入力（20 cm⁻³、400 km/s、$`T_i`$ = 10 eV、放出 36 µA/m²・2.2 eV）です。月面の既定・60° の箱の高さごとの値は次のとおりです。

| $`H`$ [m] | 枝 | 壁電位 [V] | 谷の電位 [V] | 谷の高さ [m] |
| ---: | --- | ---: | ---: | ---: |
| 3、6.632 | `B` | +3.0272 | —（最低電位は上端の 0 V） | — |
| 10 | `A` | +2.8436 | −0.2505 | 6.87 |
| 20 | `A` | +1.9603 | −1.5047 | 8.53 |
| 50 | `A` | +1.2075 | −2.6404 | 11.45 |
| 100 | `A` | +1.1316 | −2.7592 | 11.96 |
| 300 以上 | `A` | +1.1296 | −2.7623 | 11.98 |

![箱の高さを変えたときの有限箱の電位。上段は月面の既定の入力で、低い箱は壁から上端へ単調に下がり、高い箱は壁の近くに谷ができて、箱が高いほど谷が深くなる。下段は一様な流れの 4 eV で、高い箱では平らな区間が伸び、浅い谷が上端のすぐ下にできる。](../../figures/model_fixed_column_profiles.png)

> 箱の高さ $`H`$ を変えて解いた電位です（丸が上端、▼ が谷）。青は単調な解 `B`、橙は谷のある解 `A` です。上段は月面の既定の入力・太陽高度 60°（$`R`$ = 2.56）で、谷は壁のシースの側にでき、谷と上端の間に準中性の高さ（−1.91 V）が伸びます。下段は一様な流れ・$`T_e`$ = 4 eV（$`R`$ = 0.885）で、縦軸は 0 V 付近の拡大です。壁のシースの上に準中性の高さ（−0.140 V）が伸び、谷（−0.149 V）は上端の 11.8 m 下にできます。図は `examples/plot_model_fixed.py` の `column_profiles` が描きます（[物理モデルの頁の図](../../examples.md#モデルの頁の図)）。

**谷ができる側**

準中性の高さが谷のどちら側にできるかは、[局所的な分岐判定](branch-criterion.md#fixed-criterion) の $`R`$ に対応します。上の表と図の例では、$`R > 1`$ の条件で谷が壁のシースの中にあり、準中性の高さはその上（上端側）にできます。$`R < 1`$ の条件では準中性の高さが壁のシースのすぐ上（谷の壁側）にでき、谷は上端のすぐ下に付きます。箱で見ると、2 つの違いは谷が壁の側に付くか、上端の側に付くかです。

**準中性の高さができない条件**

谷を深くしていったとき、準中性の高さができる前に上端の電場が 0 になる条件では、`A` にも高さの上限があります。月面の既定の入力・太陽高度 30°・電子ドリフトなしでは、単調な解は 7.61 m まで、谷のある解は 49.59 m までで、それより高い箱では、ここで探す形（単調、または谷が 1 つ）の解は見つかりません。上限に近づくと上端の電場が 0 に近づきます（48 m で −1.4 mV/m、49.5 m で −0.08 mV/m。そのときの壁は +1.593 V、谷は −0.794 V）。この入力では、準中性になる電位が上端の 0 V より上にあり（外側領域付きモデルの `A` では端の電位が +0.165 V）、谷と上端の間に収まりません。対応する外側領域付きモデルの解と、定常解が見つかっていない条件は [仮定と解釈 第 10 節](../../interpretation.md#未解決) にあります。

**単調な解の中に準中性の高さができる条件**

`monotone_max_height_m` が無限大の入力では、どの高さでも単調な解のままで、箱が高くなると内部の平らな区間が伸びます。例は次のとおりです（箱 100 m）。

| 条件 | 枝 | 壁電位 [V] | 準中性の高さの電位 [V] |
| --- | --- | ---: | ---: |
| 一様な流れ・$`T_e`$ = 2.75 eV | `B` | +9.9479 | +0.5400 |
| 月面の既定・60°・ドリフトなし | `B` | +4.8513 | +0.3398 |
| 月面の既定・10°・ドリフトあり | `C` | −5.5843 | −1.0695 |

> [!NOTE]
> 単調な解では、平らな区間の長さを上端の電場（積分定数）の最後の桁で調整します。箱が高くなって倍精度で分解できなくなると、`ArithmeticError`（`requested height is too close to the interior zero-field limit`）になります。上の 3 つの例では、それぞれ約 205 m、218 m、587 m より高い箱です。これより高い箱の値は、届く高さでの値と変わりません（100 m と 200 m で壁電位と準中性の高さの電位が表の桁まで一致）。谷のある解は、この場合に準中性の高さを引き延ばして残りの長さに当てるので、高さの制限がありません（1000 m 以上でも解けます）。

![箱の高さに対する壁電位と谷の電位。左は 3 つの条件で、低い箱では壁電位が一定で谷がなく、箱が高くなると谷が現れて深くなり、十分高い箱で一定値に落ち着く。1 つの条件は 49.6 m で解が途切れる。右は谷の電位と高い箱の極限との差に対する箱の高さで、片対数で直線になる。](../../figures/model_fixed_column_height.png)

> 左は箱の高さ $`H`$ に対する壁電位（実線）と谷の電位（破線）です。青（月面の既定・60°・ドリフトあり）と緑（20°・ドリフトなし）は高い箱で一定値に落ち着き、橙（30°・ドリフトなし）は 49.6 m で解が途切れます（×）。右は、谷の電位と高い箱の極限との差 $`\phi_m - \phi_{m,\infty}`$ に対する箱の高さで、差が $`1/e`$ になるごとに箱が 13.8 m（青）、12.3 m（緑）ずつ高くなります。図は `examples/plot_model_fixed.py` の `column_height` が描きます（[物理モデルの頁の図](../../examples.md#モデルの頁の図)）。

## 枝の探索順

`branch` を省略すると、次の順に探して最初に解けたものを返します。

1. $`\Gamma_{e,\mathrm{in}}(0) \le \Gamma_i`$ なら解はありません（`ArithmeticError`：`electron influx at 0 V does not exceed the ion flux`）。0 V の面を通る電子がイオンより少なく、放出電子の脱出では電流を打ち消せません。
2. $`\Gamma_{e,\mathrm{in}}(0) - \Gamma_i = \Gamma_{\mathrm{out}}`$ がちょうど成り立ち、0 V で電荷中性なら、電位が全域で 0 V の `B` を返します。
3. $`\Gamma_{e,\mathrm{in}}(0) - \Gamma_i > \Gamma_{\mathrm{out}}`$ なら単調な `C` を、そうでなければ単調な `B` を試し、高さ $`H`$ に届けばそれを返します。
4. 単調な解が $`H`$ に届かなければ、谷のある `A` を探します。

`branch` に `"A"`、`"B"`、`"C"` を指定すると、その枝だけを探します。解が見つからないときは `ArithmeticError` で、文が理由を示します。

| 文（抜粋） | 意味 |
| --- | --- |
| `the monotone positive-wall branch cannot span the requested height` | `B` を指定したが、$`H > H_{\max}`$、または `B` の条件でない |
| `the monotone negative-wall branch cannot span the requested height` | `C` を指定したが、$`H`$ が `C` で届く最大の高さを超える |
| `zero current with all emitted electrons escaping requires a negative wall` | `C` を指定したが、`C` の条件（$`\Gamma_{e,\mathrm{in}}(0) - \Gamma_i > \Gamma_{\mathrm{out}}`$）でない |
| `no real turning orbit was bracketed at the requested height` | 谷のある解が、その高さでは見つからない（$`H < H_{\max}`$ で `A` を指定した場合、`A` の高さの上限を超えた場合など） |
| `requested height is too close to the interior zero-field limit` | 単調な解の内部の平らな区間を、倍精度で分解できない高さ |

探索は有限の走査です。同じ高さに別の解がないこと、返した解が安定であることは示しません（[仮定と解釈 第 8 節](../../interpretation.md#一意性)）。壁電位を与えて、その壁電位を持つ有限箱の解を全て求める計算は [壁電位を指定した解](at-wall.md#fixed-reservoir-at-wall) にあります。

## 出力

`solve_finite_column` は `FiniteColumnSolution` を返します。

| 成分 | 単位 | 意味 |
| --- | --- | --- |
| `branch` | — | `"A"`、`"B"`、`"C"` |
| `z_m` | m | 壁（0）から上端（$`H`$）までの高さ。単調な解は `points` 点、`A` は谷の両側を `points` 点ずつ（合わせて `2 × points − 1` 点）。高さについて等間隔ではない |
| `potential_v` | V | 各点の電位。上端で 0 |
| `field_v_m` | V/m | 各点の電場 $`-d\phi/dz`$ |
| `escaping_flux_m2_s` | m⁻² s⁻¹ | 上端から抜ける放出電子の数流束 $`\Gamma_{\mathrm{esc}}`$ |
| `minimum_height_m` | m | 最低電位の高さ。`A` は谷、`B` は上端（$`H`$）、`C` は壁（0） |
| `monotone_max_height_m` | m | 単調な解で届く最大の高さ $`H_{\max}`$（上限がなければ `inf`）。`A` の解にも入る |

```python
import numpy as np
from scipy.constants import electron_mass, elementary_charge
from sheath_model import FixedReservoir, MaxwellianElectrons, MaxwellianEmission, solve_finite_column

normal = np.sin(np.radians(60.0))
wind = FixedReservoir(
    (MaxwellianElectrons(density_m3=8.7e6, temperature_ev=12.0, drift_mps=468e3 * normal),),
    ion_density_m3=8.7e6, ion_speed_mps=468e3 * normal,
)
flux = 64e6 * normal * np.sqrt(2 * elementary_charge * 2.2 / electron_mass) / (2 * np.sqrt(np.pi))
emission = MaxwellianEmission(flux_m2_s=flux, temperature_ev=2.2)

for height in (5.0, 10.0, 30.0, 100.0, 1000.0):
    column = solve_finite_column(wind, emission, height)
    print(f"H = {height:6.0f} m: {column.branch}, wall {column.potential_v[0]:+.4f} V, "
          f"minimum {column.potential_v.min():+.4f} V at z = {column.minimum_height_m:.2f} m, "
          f"top field {column.field_v_m[-1]:+.4f} V/m")
print(f"monotone solution up to {column.monotone_max_height_m:.3f} m")
```

```text
H =      5 m: B, wall +3.0272 V, minimum +0.0000 V at z = 5.00 m, top field +0.1712 V/m
H =     10 m: A, wall +2.8436 V, minimum -0.2505 V at z = 6.87 m, top field -0.1488 V/m
H =     30 m: A, wall +1.4969 V, minimum -2.1952 V at z = 10.00 m, top field -0.2161 V/m
H =    100 m: A, wall +1.1316 V, minimum -2.7592 V at z = 11.96 m, top field -0.1642 V/m
H =   1000 m: A, wall +1.1296 V, minimum -2.7623 V at z = 11.98 m, top field -0.1638 V/m
monotone solution up to 6.632 m
```

十分高い箱でも上端の電場は 0 になりません（この例で −0.164 V/m）。準中性の高さ（−1.91 V）と上端の 0 V の電位差を、上端のすぐ下の非中性の層が受け持つためです。

<a id="外側領域付きモデルとの関係"></a>

## 外側領域付きモデルとの関係

有限箱と [外側領域付きモデル](presheath.md#presheath) は、同じ入力と同じ無衝突シースを使い、準中性の高さより上の扱いだけが違います。有限箱は準中性の高さと 0 V の間を上端の非中性の層でつなぎ、外側領域付きモデルは電子の置換を仮定した準中性の領域でつなぎます。

| 有限箱の解（十分高い箱） | 外側領域付きモデルの枝 | 値の一致 |
| --- | --- | --- |
| `A`（谷がシースの中、谷が 0 V 以下） | `A` | 壁、谷、準中性の高さの電位が一致する（下の確認） |
| `A`（谷が上端のすぐ下、$`R < 1`$） | fold 端の `B_out` | 壁電位は 4 桁一致し、準中性域と谷の電位は数〜十数 mV 違う（[仮定と解釈 7.7 節](../../interpretation.md#閉じ方による違い) の表） |
| 単調な `B`（内部に正の電位の準中性の高さ） | 谷が正の `A`、`B_nw`、正則な端の `B_out` | 置換則によって値も枝も変わる（同じ表） |
| `C` | `C` | 壁電位が一致する（月面の既定の入力・ドリフトありの 5°、8°、10° で確認） |

- 谷が 0 V 以下の `A` と `C` では、谷（`C` では壁）を越えた電子が上空で跳ね返されないので、シースは上空の扱いから切り離されます。400 m の箱と `solve_presheath` の `A` を比べると、壁電位の差は $`2 \times 10^{-8}`$ V、谷の電位の差は $`3 \times 10^{-8}`$ V、準中性の高さの電位と端の電位の差は 1 mV 以下でした（月面の既定の入力の 60°・ドリフトあり、20°・ドリフトありとなし、一様な流れの 5 eV）。
- 準中性の高さが正の電位にある解では、0 V との間で跳ね返る電子があり、その戻り方が閉じ方で違うので、値が変わります。枝ごとの比較は [仮定と解釈 7.5 節・7.7 節](../../interpretation.md#閉じ方による違い) にあります。

## API との対応

| この頁の量 | Python | Fortran |
| --- | --- | --- |
| 求解 | `solve_finite_column(reservoir, emission, height_m, *, branch=None, points=2049, order=80)` | `solver%solve_finite_column(input, column, status, message [, branch])`。高さと格子は `fixed_reservoir_solver` の `height_m`、`column_points`（既定 2049）、`column_order`（既定 80） |
| 枝の指定 | `branch`：`"A"`、`"B"`、`"C"`、`None`（上の探索順） | `branch`：`'A'`、`'B'`、`'C'`、`'auto'`（既定） |
| 結果 | `FiniteColumnSolution` | `finite_column_result`。Python の成分に加えて `valid`、`wall_potential_v`、`minimum_potential_v`、`wall_field_v_m`、`current_residual_a_m2` を持つ。`monotone_max_height_m` の上限なしは `huge` |
| 引数の制約 | `height_m > 0`、`points >= 129`、`order >= 24`、正の外向き流束を持つ `MaxwellianEmission` か `BinnedEmission`（違えば `ValueError`） | 同じ制約（[ソルバー](../../fortran-api.md#fixed-reservoir-solver)） |
| 壁電位を指定した解 | — | `solver%solve_finite_column_at_wall(...)`（[壁電位を指定した解](at-wall.md#fixed-reservoir-at-wall)） |

`order` は軌道積分の求積次数です。格子の取り方、長さの積分、谷の深さの探索の詳細は [数値解法](../../numerics.md#根の探索) にあります。シミュレータの上端面への接続は [固定入射モデルを外部解にする](../../coupling.md#fixed-reservoir-coupling) を参照してください。

## 関連する頁

- 入力と、電位ごとの電子の集団 → [入力と粒子集団](populations.md#fixed-populations)
- 谷がどちらの側にできるかの判定 → [仮の中性谷底での局所的な分岐判定](branch-criterion.md#fixed-criterion)
- 遠方まで解く閉じ方 → [外側領域付きモデル](presheath.md#presheath)、[枝](branches.md#presheath-branches)
- 壁電位を与えて解く → [壁電位を指定した解](at-wall.md#fixed-reservoir-at-wall)
- 箱の中の構造と、閉じ方による違いの読み方 → [仮定と解釈 7.5 節](../../interpretation.md#上の閉じ方)、[7.7 節](../../interpretation.md#閉じ方による違い)
- モデルの位置づけ → [固定入射モデル](index.md#fixed-reservoir)
