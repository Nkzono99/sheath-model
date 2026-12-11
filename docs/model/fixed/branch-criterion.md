# 仮の中性谷底での局所的な分岐判定

<a id="fixed-criterion"></a>

`classify_branch` は、電位の形を解かずに、入力だけから「谷が壁のシースの内側にできる側（A）か、準中性域の外側に出る側（B）か」を診断します。電位の谷がちょうど中性になる深さを仮に置き、その谷底で法線速度 0 になる放出電子と背景電子の位相空間密度の比 $`R`$ を計算します。この頁では、判定の手順、$`R`$ の式、戻り値、谷の両側の電場を比べる `turning_field_difference` を説明します。$`R`$ の物理的な読み方と、解の枝との対応は [仮定と解釈 第 6 節](../../interpretation.md#分岐の量) にあります。

## 仮定

- 入力は [入力と粒子集団](populations.md#fixed-populations) の遠方の電子分布、イオン、放出電子です。この頁では遠方の電子を背景電子と呼びます。
- 谷は 1 つで、遠方 0 V から測った深さを $`d \ge 0`$ [V]（谷底の電位は $`-d`$）、壁から谷までの障壁を $`B \ge 0`$ [V] とします。壁電位は $`W = B - d`$ です。
- 谷底を通るのは、谷を越えて壁へ届く背景電子（遠方の法線エネルギー $`E \ge d`$）、谷を越えて遠方へ抜ける放出電子（壁での法線エネルギー $`K \ge B`$）、イオンだけです。
- 壁の電流は 0 です。
- 判定は谷底の 1 点での比較です。電位の形、解の存在、一意性、安定性は調べません。

## 判定の手順

1. **零電流から脱出流束を決める**：深さ $`d`$ の谷を越えて壁へ届く背景電子の流束 $`\Gamma_{e,\mathrm{in}}(d)`$ からイオンの流束 $`\Gamma_i`$ を引いたものが、零電流に必要な放出電子の脱出流束 $`\Gamma_{\mathrm{esc}}(d) = \Gamma_{e,\mathrm{in}}(d) - \Gamma_i`$ です。
2. **障壁と中性の深さを探す**：放出スペクトルから $`G(B) = \Gamma_{\mathrm{esc}}(d)`$ となる障壁 $`B(d)`$ を逆算し、谷底の電荷 $`\Delta n(d) = n_{\mathrm{bg},m}(d) + n_{\mathrm{em},m}(d) - n_i(-d)`$ が 0 になる深さ $`d`$ を探します。$`n_{\mathrm{bg},m}`$ は谷底を通る背景電子の密度（[通過密度](populations.md#fixed-populations) $`n_{\mathrm{pass}}(d)`$）、$`n_{\mathrm{em},m} = \int_B^\infty g(K)\,dK / (v_*\sqrt{K - B})`$ は谷底を通る放出電子の密度、$`n_i(-d)`$ は谷底のイオン密度です。
3. **谷底の位相空間密度比を計算する**：その谷底で法線速度 0 になる放出電子と背景電子の位相空間密度の比 $`R`$ を計算します。

```math
R = \frac{f_{\mathrm{em}}(v_z = 0)}{f_{\mathrm{bg}}(v_z = 0)}
```

境目（$`R = 1`$）の近くで連続につながる解では、$`R`$ と谷の位置が次のように対応します。

- $`R > 1`$：谷が壁と準中性域の間（無衝突シースの中）にできる **A** の側
- $`R < 1`$：壁から準中性域までが単調で、谷は準中性域の外側に出る **B** の側

手順 2 で探す範囲は、放出電子が全部抜ける深さ（$`\Gamma_{\mathrm{esc}} = \Gamma_{\mathrm{out}}`$、$`B = 0`$。$`\Gamma_{e,\mathrm{in}}(0) - \Gamma_i \le \Gamma_{\mathrm{out}}`$ なら 0）から、放出電子が全く抜けない深さ（$`\Gamma_{e,\mathrm{in}}(d) = \Gamma_i`$）までです。この範囲を `scan_points` 点（既定 96。両端の近くにはさらに細かい点を足します）で走査し、$`\Delta n`$ の符号が浅い側の正（電子過剰）から深い側の負（イオン過剰）へ 1 回だけ変わるとき、その変わり目を中性の深さとします。

> [!NOTE]
> $`d`$ は実際の解の谷の深さではありません。電位の極小では電子が過剰でなければならないので、実際の谷は $`\Delta n > 0`$ の側、つまり $`d`$ より浅い所にあります。$`d`$ は谷が平らな準中性域に重なる極限の深さで、実際の谷と一致するのは $`R = 1`$ のときです。月面の既定の入力（太陽高度 60°）では $`d`$ = 3.355 V に対し、十分高い [有限箱](finite-column.md#finite-column) の谷は −2.762 V です。一様な流れの例（下の表）では、$`T_e`$ = 5 eV で $`d`$ = 0.429 V に対し谷 −0.428 V、4 eV で $`d`$ = 0.154 V に対し谷 −0.149 V です。

## 位相空間密度比の式

**一般形**

谷底で法線速度 0 になる電子は、谷底を通る各集団のうち最も遅い電子です。位相空間密度は軌道に沿って保存されるので、分子は壁で障壁 $`B`$ をちょうど越える放出電子、分母は遠方で深さ $`d`$ をちょうど越える背景電子の位相空間密度に等しくなります。

```math
f_{\mathrm{em}}(0) = \frac{m_e}{e}\,g(B), \qquad f_{\mathrm{bg}}(0) = \frac{m_e}{e}\,h(d) = f_\infty\!\left(-v_*\sqrt{d}\right),
\qquad R = \frac{g(B)}{h(d)}
```

$`g(K)`$ は放出電子の外向きの微分数流束、$`h(E)`$ は遠方で壁へ向かう背景電子の微分数流束です（どちらも [m⁻² s⁻¹ eV⁻¹]。定義は [入力と粒子集団](populations.md#fixed-populations)）。

しきい値より上の流束をしきい値での微分数流束で割った量を、それぞれの集団の**実効温度** [eV] とします。

```math
T_{\mathrm{em,eff}} = \frac{\Gamma_{\mathrm{esc}}(d)}{g(B)}, \qquad T_{\mathrm{bg,eff}} = \frac{\Gamma_{e,\mathrm{in}}(d)}{h(d)}
```

すると分布の形によらず、$`R`$ は零電流で決まる流束比と実効温度の比の積で書けます。

```math
R = \frac{\Gamma_{\mathrm{esc}}}{\Gamma_{e,\mathrm{in}}}\cdot\frac{T_{\mathrm{bg,eff}}}{T_{\mathrm{em,eff}}}
  = \left(1 - \frac{\Gamma_i}{\Gamma_{e,\mathrm{in}}(d)}\right)\frac{T_{\mathrm{bg,eff}}}{T_{\mathrm{em,eff}}}
```

- 第 1 因子は、谷を越えて壁へ届く背景電子の流束のうち、放出電子の脱出で打ち消す割合です。零電流から決まり、常に 1 より小さくなります。
- 第 2 因子は、しきい値付近で分布がどれだけ急に減るかの比です。
- 放出が半 Maxwell 源なら $`T_{\mathrm{em,eff}} = T_{\mathrm{em}}`$ です。このとき谷底を通る放出電子の分布は $`\Gamma_{\mathrm{esc}}`$ と $`T_{\mathrm{em}}`$ だけで決まるので、放出の全流束 $`\Gamma_{\mathrm{out}}`$ は障壁 $`B = T_{\mathrm{em}} \ln(\Gamma_{\mathrm{out}}/\Gamma_{\mathrm{esc}})`$ だけを変え、$`\Gamma_{\mathrm{out}} \ge \Gamma_{\mathrm{esc}}(d)`$ である限り、背景電子の分布によらず $`d`$ と $`R`$ には入りません。
- $`\kappa`$ 分布の背景電子や bin 源では、この一般形で評価します。bin 源の $`g(B)`$ は [連続に再構成したスペクトル](binned-emission.md#fixed-binned-emission) の値です。

以下では背景電子を単一の Maxwell 分布（温度 $`T_e`$、遠方の全密度 $`n_{e\infty}`$、壁向きを正とするドリフト $`v_d`$）、放出を半 Maxwell 源（温度 $`T_{\mathrm{em}}`$）とし、$`v_{\mathrm{th}} = \sqrt{2eT_e/m_e}`$、$`u = v_d/v_{\mathrm{th}}`$、$`b = \sqrt{d/T_e}`$ とおきます。

**ドリフトのない Maxwell 分布**

$`u = 0`$ では $`T_{\mathrm{bg,eff}} = T_e`$、$`\Gamma_{e,\mathrm{in}}(d) = n_{e\infty}\sqrt{eT_e/(2\pi m_e)}\,e^{-d/T_e}`$ なので、

```math
R = \frac{T_e}{T_{\mathrm{em}}}\left(1 - \frac{\Gamma_i}{\Gamma_{e,\mathrm{in}}(d)}\right)
```

です。このとき谷底を通る 2 つの集団は、どちらも法線速度 0 で最大になる片側の Maxwell 分布です（背景電子は壁向き、放出電子は遠方向き）。片側 Maxwell 分布の速度 0 での位相空間密度は、密度 $`n`$ と温度 $`T`$ から $`n\sqrt{2m_e/(\pi e T)}`$ と決まるので、同じ $`R`$ を谷底の密度で書くこともできます。

```math
R = \frac{n_{\mathrm{em},m}}{n_{\mathrm{bg},m}}\left(\frac{T_e}{T_{\mathrm{em}}}\right)^{1/2},
\qquad
n_{\mathrm{bg},m} = \frac{n_{e\infty}}{2}\,e^{-d/T_e},
\qquad
n_{\mathrm{em},m} = \Gamma_{\mathrm{esc}}(d)\sqrt{\frac{\pi m_e}{2 e T_{\mathrm{em}}}}
```

$`n_{\mathrm{bg},m}`$ と $`n_{\mathrm{em},m}`$ は手順 2 の中性の条件 $`n_{\mathrm{bg},m} + n_{\mathrm{em},m} = n_i(-d)`$ を満たします。位相空間密度は速度 0 近くの密度を速度の広がりで割った量なので、谷底での 2 つの密度が同程度なら、温度の低い集団の方が大きくなります。背景電子が放出電子より熱いほど $`R`$ は大きくなります。

**ドリフトのある Maxwell 分布**

$`\Gamma_{e,\mathrm{in}}(d)`$ は [入力と粒子集団](populations.md#fixed-populations) の表の式で、背景電子の実効温度は

```math
T_{\mathrm{bg,eff}} = T_e\left[1 + \sqrt{\pi}\,u\,e^{(b-u)^2}\,\mathrm{erfc}(b-u)\right]
```

です。したがって

```math
R = \frac{T_e}{T_{\mathrm{em}}}\left[1 + \sqrt{\pi}\,u\,e^{(b-u)^2}\,\mathrm{erfc}(b-u) - \frac{2\sqrt{\pi}\,\Gamma_i}{n_{e\infty} v_{\mathrm{th}}}\,e^{(b-u)^2}\right]
```

となり、$`u = 0`$ でドリフトのない場合の式に戻ります。

- 壁向きのドリフト（$`u > 0`$）では、流束に比べて、しきい値ちょうどの遅い電子が少なくなるので $`T_{\mathrm{bg,eff}} > T_e`$ となり、$`R`$ が大きくなります。たとえば $`n_{e\infty}`$ = 5 cm⁻³、$`T_e`$ = 10 eV、イオンの法線速度 100〜200 km/s の中性谷底では、$`v_d`$ = 400 km/s で $`T_{\mathrm{bg,eff}} \approx 12`$ eV、1000 km/s で 14.5〜15 eV です。
- 谷底の背景電子は片側 Maxwell 分布にならず、通過密度は初等関数で書けません。このため密度で書いた形はなく、谷の深さ $`d`$ は中性の条件を数値で解いて求めます。ドリフトの有無によらず、$`R`$ が閉じた式になるのは $`d`$ を与えたときです。

<div class="sm-widget" data-widget="branch-ratio"></div>

## 戻り値

`classify_branch` は `outcome` と 4 つの数値を返します。数値が入るのは `A`・`B`・`marginal` のときだけです。

| `outcome` | 条件 | 意味 |
| --- | --- | --- |
| `A` | 中性の深さが 1 つ決まり、$`R > 1`$ | 谷がシースの中にできる側 |
| `B` | 中性の深さが 1 つ決まり、$`R < 1`$ | 谷が準中性域の外側に出る側 |
| `marginal` | $`\lvert R - 1 \rvert \le`$ `ratio_tolerance`（既定 $`10^{-7}`$） | 境目。どちらとも決めない |
| `no_current` | 放出の全流束が 0、または $`\Gamma_{e,\mathrm{in}}(0) \le \Gamma_i`$ | 0 V 以下の谷では、放出電子の脱出で電流を打ち消す構成にならない |
| `no_minimum` | 走査した全ての深さで $`\Delta n < 0`$ | 0 V 以下のどの深さの谷でもイオンが過剰で、中性の谷底がない。$`R`$ は定義されない |
| `unresolved` | $`\Delta n`$ の符号の変わり目が 1 つに決まらない（変わり目がなく全てが負でもない、2 つ以上ある、負から正へ変わる）、または $`\Gamma_{e,\mathrm{in}}(d) = \Gamma_i`$ となる深さが見つからない | 判定しない |

| 成分 | 意味 |
| --- | --- |
| `neutral_depth_v` | 中性の谷底の深さ $`d`$ [V] |
| `emission_barrier_ev` | 壁から谷までの障壁 $`B`$ [V]（放出電子のしきい値エネルギー [eV]） |
| `ratio` | $`R`$ |
| `effective_emission_temperature_ev` | $`T_{\mathrm{em,eff}} = \Gamma_{\mathrm{esc}}/g(B)`$ [eV] |

`no_minimum` は 1 つの物理状態を指しません。次の例は 3 つとも `no_minimum` ですが、解ける枝は違います（枝の意味は [枝](branches.md#presheath-branches)）。

- 月面の既定の入力で電子ドリフトなし、太陽高度 45.1° より上：有限箱では谷のない単調解 `B`、外側領域付きモデル（滞在時間に比例する置換）では谷が正の電位にある `A` です（60° と 90° で確認）。
- 下の一様な流れで $`T_e`$ が 3.45 eV より低い：有限箱では谷のない単調解 `B` で、準中性域が正の電位にあります（2.75 eV で確認）。外側領域付きモデルで解ける枝は [仮定と解釈 7.7 節](../../interpretation.md#閉じ方による違い) にあります。
- 月面の既定の入力（電子ドリフト ＝ イオンの法線速度）で太陽高度 8° 以下：放出が弱く、全部抜けても壁が負のままの `C` です（5° と 8° で、有限箱と外側領域付きモデルの両方で確認）。

> [!NOTE]
> 判定が `A` でも、`A` の解があるとは限りません。月面の既定の入力（電子ドリフト ＝ イオンの法線速度）の太陽高度 10° では判定は `A`（$`R`$ = 4.44、$`B`$ = 0.14 V）ですが、有限箱でも外側領域付きモデルでも、解けるのは壁が最低電位の `C`（壁 −5.58 V）です。判定は走査も有限で、根を見落とすことがあります。枝を決めるには、解を求めて確かめます。

## 数値例

**月面の既定の入力**（8.7 cm⁻³、$`T_e`$ = 12 eV、法線速度 468 km/s × sin（太陽高度）、光電子 64 cm⁻³ × sin（太陽高度）・2.2 eV、冷たいイオン。[入力の書き方](populations.md#月面の既定の入力の例)）で、電子ドリフトをイオンの法線速度に等しくした場合：

| 太陽高度 | `outcome` | $`d`$ [V] | $`B`$ [V] | $`1 - \Gamma_i/\Gamma_{e,\mathrm{in}}`$ | $`T_{\mathrm{bg,eff}}`$ [eV] | $`R`$ |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10° | `A` | 6.212 | 0.140 | 0.785 | 12.45 | 4.444 |
| 20° | `A` | 4.873 | 1.626 | 0.651 | 12.97 | 3.836 |
| 30° | `A` | 4.275 | 2.578 | 0.547 | 13.51 | 3.361 |
| 45° | `A` | 3.705 | 3.521 | 0.440 | 14.31 | 2.865 |
| 60° | `A` | 3.355 | 4.115 | 0.375 | 14.99 | 2.558 |
| 90° | `A` | 3.100 | 4.562 | 0.329 | 15.63 | 2.337 |

同じ入力で電子ドリフトを 0 にした場合（$`T_{\mathrm{bg,eff}} = T_e`$ = 12 eV）：

| 太陽高度 | `outcome` | $`d`$ [V] | $`B`$ [V] | $`1 - \Gamma_i/\Gamma_{e,\mathrm{in}}`$ | $`R`$ |
| ---: | --- | ---: | ---: | ---: | ---: |
| 10° | `A` | 5.015 | 0.119 | 0.787 | 4.293 |
| 20° | `A` | 2.880 | 1.643 | 0.649 | 3.540 |
| 30° | `A` | 1.524 | 2.628 | 0.542 | 2.954 |
| 45° | `A` | 0.007 | 3.626 | 0.429 | 2.338 |
| 60°、90° | `no_minimum` | — | — | — | — |

どちらも $`R`$ は 2 より大きく、境目から離れています。太陽高度が上がるとイオンの流束が増えて第 1 因子が小さくなり、$`R`$ は下がります。ドリフトのない場合は、$`T_e/T_{\mathrm{em}}`$ = 5.45 と第 1 因子の積がそのまま $`R`$ です。

**一様な流れ**（電子とイオンが 20 cm⁻³・400 km/s で壁へ流れ、$`T_i`$ = 10 eV、放出 36 µA/m²・2.2 eV）で、遠方の電子温度を変えた場合：

| $`T_e`$ [eV] | `outcome` | $`d`$ [V] | $`B`$ [V] | $`1 - \Gamma_i/\Gamma_{e,\mathrm{in}}`$ | $`T_{\mathrm{bg,eff}}`$ [eV] | $`R`$ |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2.0、3.0 | `no_minimum` | — | — | — | — | — |
| 3.5 | `B` | 0.020 | 9.478 | 0.274 | 6.69 | 0.834 |
| 4.0 | `B` | 0.154 | 9.358 | 0.285 | 6.82 | 0.885 |
| 4.5 | `B` | 0.287 | 9.245 | 0.296 | 7.23 | 0.973 |
| 5.0 | `A` | 0.429 | 9.143 | 0.306 | 7.70 | 1.069 |
| 5.5 | `A` | 0.581 | 9.054 | 0.314 | 8.19 | 1.170 |
| 6.0 | `A` | 0.744 | 8.974 | 0.322 | 8.69 | 1.273 |

- $`R = 1`$ になるのは $`T_e`$ = 4.6426 eV です。中性の谷底があるのは $`T_e`$ = 3.447 eV より上で、この温度で $`d \to 0`$ になります（そのときの $`R`$ は 0.864）。
- 放出電流を変えても $`d`$ と $`R`$ は変わらず、$`B`$ だけが変わります。$`T_e`$ = 4 eV では、5、20、100、1000 µA/m² で $`B`$ = 5.02、8.07、11.61、16.67 V です。脱出に必要な電流 $`e\,\Gamma_{\mathrm{esc}}(d)`$ = 0.512 µA/m² を放出電流が下回ると（0.5 µA/m² 以下）、`no_minimum` になります。

![R と中性谷底の深さ d の計算値。上段は一様な流れで遠方の電子温度を変えた場合で、R は 3.45 eV より上で定義され、4.64 eV で 1 を横切る。流束の因子は 0.3 前後でほぼ変わらず、温度の因子が増えて R が増える。下段は月面の既定の入力で太陽高度を変えた場合で、R は 2.3 から 4.4 の範囲にある。](../../figures/model_fixed_criterion_scan.png)

> 上段は一様な流れ、下段は月面の既定の入力で、左が $`R`$、右が中性谷底の深さ $`d`$ です。上段左の青は流束の因子 $`1 - \Gamma_i/\Gamma_{e,\mathrm{in}}(d)`$、橙は温度の因子 $`T_{\mathrm{bg,eff}}/T_{\mathrm{em}}`$ で、黒の $`R`$ はその積です。灰色の範囲は中性の谷底がなく（`no_minimum`）、$`R`$ が定義されません。下段の青は電子ドリフト ＝ イオンの法線速度、橙は電子ドリフトなしで、後者は 45.1° より上で中性の谷底がなくなります。図は `examples/plot_model_fixed.py` の `criterion_scan` が描きます（[物理モデルの頁の図](../../examples.md#モデルの頁の図)）。

次のコードは一様な流れの 3 点を計算します。

```python
from scipy.constants import elementary_charge
from sheath_model import (
    FixedReservoir, MaxwellianElectrons, MaxwellianEmission, classify_branch, turning_field_difference,
)

emission = MaxwellianEmission(flux_m2_s=36e-6 / elementary_charge, temperature_ev=2.2)
for te in (3.0, 4.0, 5.0):
    wind = FixedReservoir((MaxwellianElectrons(20e6, te, 400e3),), 20e6, 400e3, ion_temperature_ev=10.0)
    c = classify_branch(wind, emission)
    if c.ratio is None:
        print(f"T_e = {te} eV: {c.outcome}")
        continue
    difference = turning_field_difference(wind, emission, c.neutral_depth_v, c.emission_barrier_ev, offset_v=0.01)
    print(f"T_e = {te} eV: {c.outcome}, R = {c.ratio:.3f}, d = {c.neutral_depth_v:.3f} V, "
          f"B = {c.emission_barrier_ev:.3f} V, E_wall^2 - E_up^2 = {difference:+.2e} V^2/m^2")
```

```text
T_e = 3.0 eV: no_minimum
T_e = 4.0 eV: B, R = 0.885, d = 0.154 V, B = 9.358 V, E_wall^2 - E_up^2 = -3.01e-05 V^2/m^2
T_e = 5.0 eV: A, R = 1.069, d = 0.429 V, B = 9.143 V, E_wall^2 - E_up^2 = +1.74e-05 V^2/m^2
```

<a id="turning-field-difference"></a>

## 谷の両側の電場の差

$`R`$ は谷底の 1 点での比です。谷から有限の電位差だけ離れた所まで比べるには、`turning_field_difference` を使います。谷底より $`\Delta\phi`$ だけ電位の高い点を谷の壁側と遠方側にとり、それぞれの電場を $`E_{\mathrm{wall}}`$、$`E_{\mathrm{up}}`$ とします。谷底で電場が 0 のとき、Poisson 方程式の一次積分から、各側の電場の二乗は谷底からの電荷の積分 $`(2e/\varepsilon_0)\int (n_e - n_i)\,d\phi`$ です。イオンと、谷を越える電子は両側で同じ密度なので、差に残るのは、壁側だけにいる「壁へ戻る放出電子」と、遠方側だけにいる「谷で跳ね返る背景電子」です。

```math
E_{\mathrm{wall}}^2 - E_{\mathrm{up}}^2
= \frac{8e}{\varepsilon_0 v_*}\int_0^{\Delta\phi}\sqrt{\Delta\phi - t}\,\Big[g(B - t) - h(d - t)\Big]\,dt
```

$`t`$ は、谷を越えるしきい値から測ったエネルギーの不足分 [eV] です。$`\Delta\phi`$ が小さいときは

```math
E_{\mathrm{wall}}^2 - E_{\mathrm{up}}^2 \approx \frac{16e}{3\varepsilon_0 v_*}\,h(d)\,(R - 1)\,\Delta\phi^{3/2}
```

で、符号は $`R - 1`$ の符号です。

- 関数は深さ `depth_v`（$`d`$）と障壁 `barrier_ev`（$`B`$）を引数に取り、中性の谷底に限らず、1 つの谷を持つ任意の構成で使えます。`offset_v`（$`\Delta\phi`$）は $`0 \le \Delta\phi \le \min(d, B)`$ の範囲です（両側がその電位差に届く必要があります）。
- 中性の谷底（谷底で電場も電荷も 0）に使うと、どちらの側の電場が強いか、つまりどちらの側が先に無電場に達して準中性域につながり得るかが分かります。$`R > 1`$ では壁側の電場が強く、$`R < 1`$ では遠方側の電場が強くなります。$`R`$ が 1 をまたぐと、準中性域ができる側が入れ替わります。この読み方と、境目をまたぐ計算の結果は [仮定と解釈 6.2 節](../../interpretation.md#分岐の量) にあります。
- $`R`$ が 1 に近いと、小さい $`\Delta\phi`$ での符号と大きい $`\Delta\phi`$ での符号が違うことがあります。下の図の $`T_e`$ = 4.40 eV（$`R`$ = 0.955）では、$`\Delta\phi`$ が約 0.2 V より小さい範囲で負、それより大きい範囲で正です。

![中性谷底の両側の電場の二乗の差。左は谷底からの電位差に対する値で、R が 1 より小さい条件では負から始まり、1 より大きい条件では正に増える。右は電位差の 3/2 乗で割った値で、電位差が小さい極限で R − 1 に比例する一定値に近づく。](../../figures/model_fixed_turning_field.png)

> 一様な流れの 5 つの電子温度について、`classify_branch` が返した $`d`$ と $`B`$ での $`E_{\mathrm{wall}}^2 - E_{\mathrm{up}}^2`$ です。左は $`\Delta\phi`$ を $`d`$ まで変えた値、右は $`\Delta\phi^{3/2}`$ で割った値で、丸は上の近似式の係数です。青系は $`R < 1`$、黒の破線は $`R = 1`$（$`T_e`$ = 4.64 eV）、橙と赤は $`R > 1`$ です。図は `examples/plot_model_fixed.py` の `turning_field` が描きます（[物理モデルの頁の図](../../examples.md#モデルの頁の図)）。

![仮の中性谷底で法線速度が 0 になる放出電子と背景電子の分布値を比べる。R が 1 より大きい側では準中性域が谷の遠方側にできる A に、1 より小さい側では谷の壁側にできる B_out につながる。](../../figures/interpretation_branch_ratio.png)

> 模式図です（[仮定と解釈 6.2 節](../../interpretation.md#分岐の量) と同じ図）。左は仮の中性谷底と、そこへ近づく放出電子（壁側から）と背景電子（遠方側から）、右は $`R`$ の大小と境目付近の枝の対応です。

## API との対応

| この頁の量 | Python | Fortran |
| --- | --- | --- |
| 判定 | `classify_branch(reservoir, emission, *, ratio_tolerance=1e-7, scan_points=96)` → `BranchCriterion` | `solver%classify_branch(input, criterion, status, message)` → `fixed_branch_criterion`。`ratio_tolerance` と `scan_points` は `fixed_reservoir_solver` の成分 |
| `outcome`、$`d`$、$`B`$、$`R`$、$`T_{\mathrm{em,eff}}`$ | `outcome`、`neutral_depth_v`、`emission_barrier_ev`、`ratio`、`effective_emission_temperature_ev`（判定できないときは `None`） | 同じ名前の成分（`A`・`B`・`marginal` のときだけ設定） |
| 両側の電場の二乗の差 | `turning_field_difference(reservoir, emission, depth_v, barrier_ev, offset_v)` [V²/m²] | なし |
| 放出スペクトル | `MaxwellianEmission`、`BinnedEmission`、または `flux_above(K)` と `differential_flux(K)` を持つ任意のオブジェクト（`EmissionSpectrum`） | `maxwellian_emission`、`binned_emission` |

引数の制約は [Python API](../../python-api.md#fixed-reservoir) と [Fortran API](../../fortran-api.md#fixed-reservoir-solver) にあります。

## 関連する頁

- 入力と、$`g`$、$`h`$、$`\Gamma_{e,\mathrm{in}}`$ の定義 → [入力と粒子集団](populations.md#fixed-populations)
- bin 源で $`g(B)`$ を決める再構成 → [bin スペクトルの連続再構成](binned-emission.md#fixed-binned-emission)
- 箱の中で谷がどちらの側にできるか → [有限箱](finite-column.md#finite-column)
- 枝の定義と受理の条件 → [枝](branches.md#presheath-branches)
- $`R`$ の読み方、排他性、流束比との関係 → [仮定と解釈 第 6 節](../../interpretation.md#分岐の量)
- `A` が成り立つための条件（$`R > 1`$ は必要条件の 1 つ）→ [仮定と解釈 5.5 節](../../interpretation.md#a-が成り立つ条件)
