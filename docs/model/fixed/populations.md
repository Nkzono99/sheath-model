# 入力と粒子集団

<a id="fixed-populations"></a>

固定入射モデルは、遠方（0 V）の電子の速度分布、イオンの流れ、壁からの放出電子の 3 つを入力として受け取り、どれも解の途中で調整しません。この頁では、それぞれの入力の定義と単位、そこから決まる流束と密度の式、電位のある点で電子がどの集団に分かれるかを説明します。局所的な分岐判定、有限箱、外側領域付きモデルは、どれもここで定義した量を使います。

## 仮定

- 平面・一次元・定常で、壁（$`z = 0`$）から遠方へ $`+z`$ をとります。電位 $`\phi`$ は遠方を 0 V とします。
- 電子は無衝突で、法線方向の全エネルギーを保存します（外側領域付きモデルの外側領域だけは、これに置換の項が加わります。[外側領域付きモデル](presheath.md#presheath)）。
- 壁は放出源を除いて完全吸収です。壁に届いた電子とイオンは戻りません。
- 遠方の電子分布は入力のまま固定します。[Zhao モデル](../zhao/index.md#zhao-モデル) が背景電子の規格化 $`N_e`$ を未知数にするのに対し、固定入射モデルでは密度も分布の形も動かしません。

## 入力の一覧

| 入力 | 与える量 | Python | Fortran |
| --- | --- | --- | --- |
| 遠方の電子 | 成分ごとの全密度 [m⁻³]、温度 [eV]、壁向きの法線ドリフト [m/s]。$`\kappa`$ 分布は全密度、核の温度 [eV]、$`\kappa`$ | `MaxwellianElectrons`、`KappaElectrons` を `FixedReservoir.electrons` に並べる | `maxwellian_electrons`、`kappa_electrons` を `fixed_reservoir_input%electrons(:)` に並べる |
| イオン | 遠方の密度 [m⁻³]、壁向きの法線速度 [m/s]、温度 [eV]、圧力係数、質量 [kg] | `FixedReservoir` の `ion_density_m3`、`ion_speed_mps`、`ion_temperature_ev`、`ion_pressure_factor`、`ion_mass_kg` | `fixed_reservoir_input` の `ion_density_m3`、`ion_entry_speed_mps`、`ion_temperature_ev`、`ion_pressure_factor`、`ion_mass_kg` |
| 放出電子 | 半 Maxwell 源（外向き数流束と温度）、または bin 源（法線エネルギーの境界と bin ごとの数流束） | `MaxwellianEmission`、`BinnedEmission`（関数の引数） | `fixed_reservoir_input%emission` に `maxwellian_emission`、`binned_emission` |
| 電子の質量 | [kg]（既定は電子質量） | `FixedReservoir.electron_mass_kg` | `fixed_reservoir_input%electron_mass_kg` |

入力のドリフトとイオンの速度は、壁へ向かう向き（$`-z`$ 向き）を正として与えます。式の中の法線速度 $`v_z`$ は $`+z`$ 向き（遠方向き）が正です。温度と法線エネルギーの単位は eV で、速度と法線エネルギーの換算には

```math
v_* = \sqrt{\frac{2e}{m_e}} \approx 593\ \mathrm{km/s}
```

（1 eV の法線エネルギーを持つ電子の速さ）を使います。

## 遠方の電子分布

遠方の電子は、法線速度 $`v_z`$ についての分布 $`f_\infty(v_z)`$ [m⁻³ (m/s)⁻¹] で与えます。面に平行な速度成分は一次元の式に入らないので、積分済みとします。成分をいくつ並べてもよく、分布は成分の和です。

**ドリフト Maxwell 分布**

成分 $`k`$ の全密度を $`n_k`$、温度を $`T_k`$、壁向きのドリフトを $`v_{d,k}`$、熱速度を $`v_{\mathrm{th},k} = \sqrt{2eT_k/m_e}`$ として、

```math
f_\infty(v_z) = \sum_k \frac{n_k}{\sqrt{\pi}\,v_{\mathrm{th},k}}
\exp\!\left[-\frac{(v_z + v_{d,k})^2}{v_{\mathrm{th},k}^2}\right]
```

です。壁向きのドリフト $`v_{d,k} > 0`$ では、分布の中心が $`v_z = -v_{d,k}`$ に来ます。密度 $`n_k`$ は壁向きと遠方向きの両方を含む全速度域の値です。ドリフトは負（遠方向き）でも構いません。

**中心静止の κ 分布**

全密度 $`n`$、核の温度 $`T_c`$（$`v_c = \sqrt{2eT_c/m_e}`$）、指数 $`\kappa`$ の成分は

```math
f_\infty(v_z) = \frac{n}{\sqrt{\kappa}\,v_c\,\mathrm{B}\!\left(\tfrac{1}{2},\,\kappa - \tfrac{1}{2}\right)}
\left(1 + \frac{v_z^2}{\kappa v_c^2}\right)^{-\kappa}
```

です（$`\mathrm{B}`$ はベータ関数）。これは 3 次元の $`\kappa`$ 分布 $`\propto (1 + \lvert\boldsymbol{v}\rvert^2/\kappa v_c^2)^{-(\kappa+1)}`$ を面に平行な 2 成分で積分した形です。

- 分布の裾は $`\lvert v_z \rvert^{-2\kappa}`$ のべきで、壁向きの流束が有限であるために $`\kappa > 1`$ が必要です。入力はこの条件だけを確かめます。
- 法線方向の平均エネルギーの 2 倍（Maxwell 分布なら温度）は $`\kappa T_c/(\kappa - 3/2)`$ で、$`\kappa > 3/2`$ のときに有限です。$`\kappa \to \infty`$ で温度 $`T_c`$ の Maxwell 分布になります。
- ドリフトは持てません（中心静止）。流れのある分布が要るときは、ドリフト Maxwell 分布の和で表します。

**壁向きの微分数流束と流束**

電子は、遠方での法線エネルギー $`E = m_e v_z^2/2e`$ [eV] と向きで分類します。遠方で壁へ向かう電子の、法線エネルギーあたりの数流束（微分数流束）は

```math
h(E) = \frac{e}{m_e}\,f_\infty\!\left(-v_*\sqrt{E}\right) \quad [\mathrm{m^{-2}\,s^{-1}\,eV^{-1}}]
```

です（$`\lvert v_z \rvert\,f_\infty\,dv_z = h\,dE`$ から）。途中の最低電位が $`-d`$（$`d \ge 0`$）のとき、これを越えて壁側へ進めるのは $`E \ge d`$ の電子で、その数流束は

```math
\Gamma_{e,\mathrm{in}}(d) = \int_d^\infty h(E)\,dE
```

です。無衝突なので、この流束は位置に依りません。成分ごとの閉じた式は次のとおりです（$`u = v_d/v_{\mathrm{th}}`$、$`b = \sqrt{d/T}`$）。

| 成分 | $`h(E)`$ | $`\Gamma_{e,\mathrm{in}}(d)`$ |
| --- | --- | --- |
| ドリフト Maxwell | $`\dfrac{n\,v_{\mathrm{th}}}{2\sqrt{\pi}\,T}\exp\!\left[-\left(\sqrt{E/T} - u\right)^2\right]`$ | $`\dfrac{n\,v_{\mathrm{th}}}{2\sqrt{\pi}}\left[e^{-(b-u)^2} + \sqrt{\pi}\,u\,\mathrm{erfc}(b-u)\right]`$ |
| $`\kappa`$ 分布 | $`h(0)\left(1 + \dfrac{E}{\kappa T_c}\right)^{-\kappa}`$、$`h(0) = \dfrac{e}{m_e}f_\infty(0)`$ | $`h(0)\,\dfrac{\kappa T_c}{\kappa - 1}\left(1 + \dfrac{d}{\kappa T_c}\right)^{1-\kappa}`$ |

ドリフトのない Maxwell 分布では $`\Gamma_{e,\mathrm{in}}(d) = n\sqrt{eT/(2\pi m_e)}\,e^{-d/T}`$ です。ドリフト Maxwell 分布の式は、[Zhao モデルの背景電子](../zhao/background-electrons.md#背景電子) の流束で $`N_e`$ を全密度 $`n`$ に置き換えたものと同じです。

![遠方の電子分布の例。左は法線速度分布で、ドリフトのない Maxwell 分布、壁向きにドリフトした Maxwell 分布、2 成分の和、κ 分布を比べる。右は同じ分布の壁向きの微分数流束を法線エネルギーに対して対数軸で描いたもので、Maxwell 分布は直線、2 成分の和は折れた直線、κ 分布はべきの裾になる。](../../figures/model_fixed_far_distributions.png)

> どの分布も全密度は 8.7 cm⁻³ です。左は法線速度 $`v_z`$（$`+`$ が遠方向き）に対する分布で、色を付けた $`v_z < 0`$ の半分が壁へ向かいます。右は壁向きの微分数流束 $`h(E)`$ です。Maxwell 分布は $`E`$ に対して指数関数、2 成分の和は高エネルギー側で高温の成分の傾きへ移り、$`\kappa`$ 分布（$`\kappa = 3`$）はべきで減ります。凡例の $`\Gamma_{e,\mathrm{in}}(0)`$ は、0 V の面を壁向きに通る数流束です。壁向きのドリフト 405 km/s（月面の既定の太陽風速度 468 km/s の、太陽高度 60° での法線成分）で、流束はドリフトなしの 5.04 から 7.00 × 10¹² m⁻² s⁻¹ に増えます。図は `examples/plot_model_fixed.py` の `far_distributions` が描きます（[物理モデルの頁の図](../../examples.md#モデルの頁の図)）。

有限箱と局所的な分岐判定が使うのは、$`f_\infty`$ のうち壁へ向かう半分（$`v_z < 0`$）だけです。遠方へ向かう半分（$`v_z > 0`$）は、外側領域付きモデルで、遠方へ向かう電子の置換先として使います（[置換則](replacement.md#置換則)）。

## 電位のある点での電子の集団

電位 $`\phi`$ の点での電子の法線運動エネルギーは $`E + \phi`$ [eV] です。位相空間密度は軌道に沿って保存されるので、その点の分布は、同じ軌道の遠方（または壁）での分布の値をそのまま持ちます。したがって、ある向きに進む電子のうち遠方エネルギーが $`E_a \le E < E_b`$ のものの密度は

```math
n(\phi;\,E_a, E_b) = \int_{E_a}^{E_b} \frac{h(E)}{v_*\sqrt{E + \phi}}\,dE
```

です（微分数流束を、その点での速さで割って積分したもの）。どの範囲の $`E`$ がどの向きにいるかは、その点と遠方・壁の間にある最低電位 $`\phi_{\min}`$ で決まります。谷のある解では $`\phi_{\min}`$ は谷の電位 $`\phi_m`$、壁が最低電位の解では壁電位 $`W`$、上端が最低電位の単調な有限箱では 0 V です。

| 集団 | 遠方エネルギー | いる場所 | 向き |
| --- | --- | --- | --- |
| 壁へ届く遠方の電子（通過） | $`E \ge -\phi_{\min}`$ | 全域 | 壁向き。壁で吸収される |
| 跳ね返る遠方の電子（反射） | $`\max(0, -\phi) \le E < -\phi_{\min}`$ | 最低電位より上流側 | 壁向きと遠方向きの両方（同じ分布の値） |
| 遠方へ抜ける放出電子（脱出） | $`E \ge -\phi_{\min}`$ | 全域 | 遠方向き |
| 壁へ戻る放出電子（戻り） | $`E < -\phi_{\min}`$ | 最低電位より壁側 | 遠方向きと壁向きの両方 |

放出電子の遠方エネルギーは、壁での法線エネルギー $`K`$ と壁電位 $`W`$ から $`E = K - W`$ です（[下](#放出電子)）。条件 $`E \ge -\phi_{\min}`$ は、壁から最低電位までの障壁 $`B = W - \phi_{\min}`$ を使うと $`K \ge B`$ と書けます。

最低電位の点を通る遠方の電子は通過する分だけで、その密度（片方の向き）は

```math
n_{\mathrm{pass}}(d) = \int_0^\infty f_\infty\!\left(-\sqrt{v^2 + v_*^2 d}\right)dv, \qquad d = -\phi_{\min}
```

です。ドリフトのない Maxwell 分布では $`\tfrac{1}{2} n\,e^{-d/T}`$、$`\kappa`$ 分布では $`\tfrac{1}{2} n\,(1 + d/\kappa T_c)^{1/2 - \kappa}`$ と閉じ、ドリフトのある Maxwell 分布では数値積分します。ドリフトのない Maxwell 分布では、電位 $`\phi`$ の点で片方の向きに進む $`E \ge E_a`$ の電子の密度も $`\tfrac{1}{2} n\,e^{\phi/T}\,\mathrm{erfc}\sqrt{(E_a + \phi)/T}`$ と閉じます。

![谷のある有限箱の解での電子の分類。上段は壁から上端までの電位で、壁は正、谷は負、上端は 0 V。下段は高さと法線速度の位相空間で、谷をちょうど越えるエネルギーの軌道を境に、壁へ届く遠方の電子、谷で跳ね返る遠方の電子、遠方へ抜ける放出電子、壁へ戻る放出電子の 4 つの領域に分かれる。](../../figures/model_fixed_orbit_classes.png)

> 月面の既定の入力（太陽高度 60°、電子ドリフト ＝ イオンの法線速度。[下の例](#月面の既定の入力の例)）を、高さ 60 m の [有限箱](finite-column.md#finite-column) で解いた解です。上段が電位（壁 +1.17 V、谷 −2.70 V）、下段が位相空間で、白線は軌道（$`E`$ が一定の線）です。黒い線は谷をちょうど越える軌道 $`E = -\phi_m`$ で、これより外側（速い側）の壁向きの電子は遠方から壁へ届き、遠方向きの電子は壁から遠方へ抜けます。内側は、谷より上流では谷で跳ね返る遠方の電子、谷より壁側では壁へ戻る放出電子です。図は `examples/plot_model_fixed.py` の `orbit_classes` が描きます（[物理モデルの頁の図](../../examples.md#モデルの頁の図)）。

**正の電位にある閉じた軌道**

電位が正の点には、$`-\phi \le E < 0`$ の軌道があります。この軌道は遠方へも届かないので、無衝突のままでは遠方の電子は入りません。有限箱ではこの範囲に遠方の電子はなく、壁が正なら戻る放出電子だけがいます。外側領域付きモデルでは、置換がこの範囲を遠方の速度 0 の値 $`f_\infty(0)`$ で埋めます（[外側領域での電子の置換](presheath.md#presheath-replacement)）。

**壁の電流**

無衝突の経路だけで閉じる解（有限箱と、谷が 0 V 以下の `A`・`C`）では、壁の電流は上の集団から

```math
J_z = e\left[\Gamma_{e,\mathrm{in}}(-\phi_{\min}) - \Gamma_i - G(B)\right], \qquad B = W - \phi_{\min}
```

です（$`+z`$ 向きの通常電流。壁へ向かう電子が正。$`\Gamma_i`$ はイオンの流束、$`G(B)`$ は障壁 $`B`$ を越える放出電子の流束）。零電流の解は $`J_z = 0`$ を課します。外側領域で折り返して壁へ戻る放出電子がある枝では、その分が加わります（[枝](branches.md#presheath-branches)）。

## イオン

イオンは Zhao モデルと同じ、上流から連続する超音速の流体です。密度比の式、超音速の入口条件、越えられる最大電位 $`\phi_{\mathrm{crit}}`$ は [イオン流体](../zhao/ions.md#イオン) にあります。固定入射モデルの入力は次の 5 つです。

| 量 | Python（`FixedReservoir`） | Fortran（`fixed_reservoir_input`） | 既定値 |
| --- | --- | --- | --- |
| 遠方の密度 $`n_{i\infty}`$ [m⁻³] | `ion_density_m3` | `ion_density_m3` | Python は必須、Fortran は 8.7 × 10⁶ |
| 壁向きの法線速度 $`u_{i\infty}`$ [m/s] | `ion_speed_mps` | `ion_entry_speed_mps` | Python は必須、Fortran は 468 km/s × sin 60° |
| 温度 $`T_i`$ [eV] | `ion_temperature_ev` | `ion_temperature_ev` | 0（冷たいイオン） |
| 圧力係数 | `ion_pressure_factor` | `ion_pressure_factor` | 1 |
| 質量 [kg] | `ion_mass_kg` | `ion_mass_kg` | 陽子の質量 |

- イオンの流束 $`\Gamma_i = n_{i\infty} u_{i\infty}`$ は位置に依らず、すべて壁で吸収されます。
- 電位 $`\phi`$ での密度は $`n_i(\phi) = n_{i\infty}\,r(\phi)`$ で、$`r`$ はイオン流体の式の超音速側の根です。冷たいイオンでは $`r = (1 - \phi/K_i)^{-1/2}`$（$`K_i = m_i u_{i\infty}^2/2e`$）です。400 km/s の陽子は $`K_i`$ = 835 eV なので、数 V の電位ではイオン密度は 1% も変わりません（−3 V で 0.2% 減）。
- 入力は入口が超音速であること（$`2K_i >`$ `ion_pressure_factor` $`\times T_i`$）を確かめます。イオンが越えられる最大電位 $`\phi_{\mathrm{crit}}`$ に壁電位が届く解は、イオンが壁へ届かないので扱いません。
- Python では `reservoir.ion_flux_m2_s`、`reservoir.ion_density(potential_v)`、`reservoir.ion_energy_ev`（$`K_i`$）で値を取れます。

## 遠方の電荷中性と電流

**電荷中性**：外側領域付きモデル（`solve_presheath`）は、遠方が電荷中性であること、つまり電子成分の全密度の和がイオン密度に等しいこと

```math
\sum_k n_k = n_{i\infty}
```

を入力に要求します（相対 $`10^{-10}`$ 以内。違えば入力の誤りとして返します）。有限箱と局所的な分岐判定は、上端または遠方から入ってくる半分だけを使うので、この条件を確かめません。

**電流**：遠方の分布が運ぶ電子の正味の流束（壁向き）は $`\sum_k n_k v_{d,k}`$ です（$`\kappa`$ 分布は 0）。遠方の法線電流は

```math
J_\infty = e\left(\sum_k n_k v_{d,k} - n_{i\infty} u_{i\infty}\right)
```

で、これが 0 になるのは電子の正味の流束がイオンの流束に等しいときです。1 成分で電荷中性なら、電子の法線ドリフト ＝ イオンの法線速度がその条件です。

- 零電流の解は壁で $`J_z = 0`$ を課すので、$`J_\infty \ne 0`$ の入力では、壁と遠方の間のどこかで電流が変わる必要があります。外側領域付きモデルの滞在時間に比例する置換と距離に比例する置換では、置換の項がその差を生みます。有限箱は上端で入射分布を与えるだけなので、遠方の電流は問いません。
- 数を保存する置換は $`J_\infty = 0`$（相対 $`10^{-6}`$ 以内）の入力だけを受け付けます（[数を保存する置換](replacement.md#数を保存する置換)、電流の読み方は [仮定と解釈 7.4 節](../../interpretation.md#置き換えと電流)）。
- ドリフトのない分布（$`v_d = 0`$）は、遠方でイオン電流がそのまま残る入力です。

<a id="放出電子"></a>

## 放出電子

壁から $`+z`$ 向きに出る電子は、壁での法線運動エネルギー $`K`$ [eV] に対する外向きの微分数流束 $`g(K)`$ [m⁻² s⁻¹ eV⁻¹] で与えます（定義は Zhao モデルの [放出電子](../zhao/emission.md#放出電子) と同じ）。$`K`$ より上の外向き流束を

```math
G(K) = \int_K^\infty g(K')\,dK'
```

と書くと、全放出流束は $`\Gamma_{\mathrm{out}} = G(0)`$、障壁 $`B`$ を越えて抜ける流束は $`\Gamma_{\mathrm{esc}} = G(B)`$ です。光電子、二次電子など、放出の由来は問いません。

| 源 | 与える量 | $`g(K)`$ |
| --- | --- | --- |
| 半 Maxwell 源 | 外向き数流束 $`\Gamma_{\mathrm{out}}`$ [m⁻² s⁻¹] と温度 $`T_{\mathrm{em}}`$ [eV] | $`\dfrac{\Gamma_{\mathrm{out}}}{T_{\mathrm{em}}}\,e^{-K/T_{\mathrm{em}}}`$、$`G(K) = \Gamma_{\mathrm{out}}\,e^{-K/T_{\mathrm{em}}}`$ |
| bin 源 | 昇順のエネルギー境界 [eV] と bin ごとの数流束 [m⁻² s⁻¹] | 各 bin の流束を保つ連続なスペクトルに再構成（[bin スペクトルの連続再構成](binned-emission.md#fixed-binned-emission)） |
| 任意のスペクトル（Python、局所判定だけ） | $`G(K)`$ と $`g(K)`$ を返すオブジェクト（`EmissionSpectrum`） | 与えた関数のまま |

**流束と規格化密度の換算**

Python の `MaxwellianEmission` は外向き数流束で与えます。Zhao モデル（と Fortran の `maxwellian_emission`）は半 Maxwell 分布の規格化密度 $`N_{\mathrm{em}}`$ [m⁻³] で与えるので、換算は

```math
\Gamma_{\mathrm{out}} = \frac{N_{\mathrm{em}}}{2\sqrt{\pi}}\sqrt{\frac{2eT_{\mathrm{em}}}{m_e}}
```

です。放出電流密度 $`J_{\mathrm{em}}`$ [A/m²] からは $`\Gamma_{\mathrm{out}} = J_{\mathrm{em}}/e`$ です。たとえば 2.2 eV で 36 µA/m² は $`\Gamma_{\mathrm{out}}`$ = 2.247 × 10¹⁴ m⁻² s⁻¹、$`N_{\mathrm{em}}`$ = 9.054 × 10⁸ m⁻³ に当たります。Fortran では `source%with_outward_flux(total_flux_m2_s, mass_kg)` で、形を保ったまま全流束を指定した源を作れます（[放出源](../../fortran-api.md#放出源)）。

**密度と、受け付ける源**

- **位相空間密度**：壁電位が $`W`$ のとき、放出電子の遠方エネルギーは $`E = K - W`$ で、電位 $`\phi`$ の点での法線運動エネルギーは $`K - W + \phi`$ です。遠方の電子の $`h(E)`$ に当たる量が $`g(K)`$ なので、ある向きに進む放出電子の密度は、上の密度の式で $`h(E)`$ を $`g(E + W)`$ に置き換えたものです。半 Maxwell 源では、電位 $`\phi`$ の点で片方の向きに進む $`E \ge E_a`$ の放出電子の密度が $`\tfrac{1}{2} N_{\mathrm{em}}\,e^{(\phi - W)/T_{\mathrm{em}}}\,\mathrm{erfc}\sqrt{(E_a + \phi)/T_{\mathrm{em}}}`$ と閉じます（壁の直上で外へ向かう全部は $`N_{\mathrm{em}}/2`$）。
- **戻る電子の数え方**：障壁を越えられない放出電子（$`K < B`$）は壁へ戻って吸収されます。密度には行きと帰りの両方を数えます。
- **求解に使える源**：有限箱と外側領域付きモデルは、正の外向き流束を持つ半 Maxwell 源か bin 源を受け付けます。`EmissionSpectrum` を受け付けるのは `classify_branch` と `turning_field_difference` です。

## 参照温度

遠方の電子成分の最高温度（$`\kappa`$ 分布では核の温度）を参照温度 $`T_{\mathrm{ref}}`$ とします。外側領域付きモデルは、置換則の参照速度 $`v_{\mathrm{ref}} = \sqrt{2eT_{\mathrm{ref}}/m_e}`$（[置換則](replacement.md#置換則)）と、外側の電位が遠方で 0 V に戻ったとみなす許容幅 $`0.01\,T_{\mathrm{ref}}`$（[受理の条件](branches.md#受理の条件)）にこの値を使います。上の図の 2 成分の和（10 eV と 60 eV）では $`T_{\mathrm{ref}}`$ = 60 eV です。局所的な分岐判定と有限箱の式には $`T_{\mathrm{ref}}`$ は入りません。

<a id="月面の既定の入力の例"></a>

## 月面の既定の入力の例

Zhao モデルの既定の入力（[`ZhaoParams`](../../python-api.md#zhaoparams)：イオン密度 8.7 cm⁻³、$`T_e`$ = 12 eV、太陽風速度 468 km/s、光電子 $`n_{\mathrm{pe,ref}}`$ = 64 cm⁻³・2.2 eV、冷たいイオン）を、太陽高度 60° の固定入射モデルの入力に書くと次のようになります。遠方の電子密度をイオン密度に等しく置き、電子の法線ドリフトをイオンの法線速度に等しくするので、遠方は電荷中性で電流を持ちません。

```python
import numpy as np
from scipy.constants import electron_mass, elementary_charge
from sheath_model import FixedReservoir, MaxwellianElectrons, MaxwellianEmission

normal = np.sin(np.radians(60.0))            # 太陽高度 60° の法線成分

# 遠方 0 V：8.7 cm^-3・12 eV の電子と冷たい陽子が、法線速度 468 km/s × sin 60° で壁へ流れる
wind = FixedReservoir(
    (MaxwellianElectrons(density_m3=8.7e6, temperature_ev=12.0, drift_mps=468e3 * normal),),
    ion_density_m3=8.7e6,
    ion_speed_mps=468e3 * normal,
)

# 放出：Zhao モデルの規格化密度 N_em = 64 cm^-3 × sin 60°（2.2 eV）を外向き数流束に直す
n_em, t_em = 64e6 * normal, 2.2
flux = n_em * np.sqrt(2 * elementary_charge * t_em / electron_mass) / (2 * np.sqrt(np.pi))
emission = MaxwellianEmission(flux_m2_s=flux, temperature_ev=t_em)

print(f"emission flux    {emission.flux_above(0.0):.3e} m^-2 s^-1 ({flux * elementary_charge * 1e6:.2f} uA/m^2)")
print(f"electron influx  {wind.inward_flux(0.0):.3e} m^-2 s^-1 at 0 V, {wind.inward_flux(3.0):.3e} above 3 eV")
print(f"ion flux         {wind.ion_flux_m2_s:.3e} m^-2 s^-1")
print(f"at -3 V          passing electrons {wind.passing_density(3.0):.3e} m^-3, ions {wind.ion_density(-3.0):.3e} m^-3")
```

```text
emission flux    1.375e+13 m^-2 s^-1 (2.20 uA/m^2)
electron influx  7.000e+12 m^-2 s^-1 at 0 V, 5.779e+12 above 3 eV
ion flux         3.526e+12 m^-2 s^-1
at -3 V          passing electrons 4.512e+06 m^-3, ions 8.685e+06 m^-3
```

0 V の面を壁向きに通る電子の流束はイオンの流束の約 2 倍で、その差を放出電子の脱出が打ち消します。全放出流束はこの差より大きいので、放出電子の一部が壁へ戻る電位の形になります（この条件の解は [有限箱](finite-column.md#finite-column) と [枝](branches.md#presheath-branches) にあります）。電子ドリフトのない入力にするには `drift_mps=0.0` とします。

複数の成分、$`\kappa`$ 分布、bin 源は次のように書きます。

```python
from sheath_model import BinnedEmission, FixedReservoir, KappaElectrons, MaxwellianElectrons

# 核（10 eV）と暈（60 eV）の和。どちらもイオンと同じ法線速度で流れ、遠方の電流は 0
core_halo = FixedReservoir(
    (MaxwellianElectrons(8.0e6, 10.0, 405e3), MaxwellianElectrons(0.7e6, 60.0, 405e3)),
    ion_density_m3=8.7e6, ion_speed_mps=405e3,
)
# 中心静止の κ 分布（κ = 3、核の温度 12 eV）
kappa = FixedReservoir((KappaElectrons(8.7e6, 12.0, 3.0),), ion_density_m3=8.7e6, ion_speed_mps=405e3)
# bin 源：法線エネルギーの境界 [eV] と bin ごとの数流束 [m^-2 s^-1]
binned = BinnedEmission(energy_edges_ev=(0.0, 1.0, 3.0, 8.0), bin_flux_m2_s=(2.0e12, 5.0e11, 1.0e11))

for name, reservoir in (("core + halo", core_halo), ("kappa", kappa)):
    print(f"{name:12s} influx at 0 V {reservoir.inward_flux(0.0):.3e}, above 30 eV {reservoir.inward_flux(30.0):.3e} m^-2 s^-1")
print(f"binned       flux above 0 eV {binned.flux_above(0.0):.3e}, above 2 eV {binned.flux_above(2.0):.3e} m^-2 s^-1")
```

```text
core + halo  influx at 0 V 7.104e+12, above 30 eV 1.149e+12 m^-2 s^-1
kappa        influx at 0 V 6.570e+12, above 30 eV 1.955e+12 m^-2 s^-1
binned       flux above 0 eV 2.600e+12, above 2 eV 2.094e+11 m^-2 s^-1
```

## API との対応

| この頁の量 | Python | Fortran |
| --- | --- | --- |
| 遠方の入力一式 | `FixedReservoir(electrons, ion_density_m3, ion_speed_mps, ...)` | `fixed_reservoir_input`（放出源も含む） |
| ドリフト Maxwell の成分 | `MaxwellianElectrons(density_m3, temperature_ev, drift_mps=0.0)` | `maxwellian_electrons(density_m3, temperature_ev [, drift_mps])` |
| $`\kappa`$ 分布の成分 | `KappaElectrons(density_m3, core_temperature_ev, kappa)` | `kappa_electrons(density_m3, core_temperature_ev, kappa)` |
| $`v_*`$ | `reservoir.speed_unit` [m/s] | — |
| $`f_\infty`$ | `reservoir.phase(w)`：壁向きを正とする速度 $`w = -v_z/v_*`$ [√eV] に対する分布 [m⁻³ (√eV)⁻¹]。$`f_\infty(v_z) =`$ `phase(-v_z / speed_unit) / speed_unit`、$`h(E) =`$ `speed_unit * phase(sqrt(E)) / 2` | — |
| $`\Gamma_{e,\mathrm{in}}(d)`$ | `reservoir.inward_flux(depth)` | — |
| $`n_{\mathrm{pass}}(d)`$ | `reservoir.passing_density(depth)` | — |
| $`\Gamma_i`$、$`n_i(\phi)`$、$`K_i`$ | `reservoir.ion_flux_m2_s`、`reservoir.ion_density(potential_v)`、`reservoir.ion_energy_ev` | `ion_density_ratio`、`ion_critical_potential`（[補助関数](../../fortran-api.md#補助関数と定数)） |
| 半 Maxwell 源 | `MaxwellianEmission(flux_m2_s, temperature_ev)` | `maxwellian_emission(density_m3, temperature_ev)`（規格化密度 $`N_{\mathrm{em}}`$） |
| bin 源 | `BinnedEmission(energy_edges_ev, bin_flux_m2_s)` | `binned_emission(energy_edges_ev, bin_flux_m2_s)` |
| $`G(K)`$、$`g(K)`$ | `emission.flux_above(K)`、`emission.differential_flux(K)` | `emitted_fluxes`（bin 源は区分一定のまま数えるので、bin の内側では再構成した値と違う） |

引数の制約と既定値は [Python API](../../python-api.md#fixed-reservoir) と [Fortran API](../../fortran-api.md#fixed-reservoir-input) にあります。Fortran の `reservoir_electrons` は `kappa = 0` が Maxwell 成分で、$`\kappa`$ 成分はドリフトを持てません。

## 関連する頁

- モデルの位置づけと 2 つの閉じ方 → [固定入射モデル](index.md#fixed-reservoir)
- ここで定義した流束と位相空間密度から分岐側を診断する → [仮の中性谷底での局所的な分岐判定](branch-criterion.md#fixed-criterion)
- bin 源の扱い → [bin スペクトルの連続再構成](binned-emission.md#fixed-binned-emission)
- 入力を上端に置いて解く → [有限箱](finite-column.md#finite-column)
- 遠方まで解く → [外側領域付きモデル](presheath.md#presheath)
- Zhao モデルの対応する集団 → [背景電子](../zhao/background-electrons.md#背景電子)、[イオン流体](../zhao/ions.md#イオン)、[放出電子](../zhao/emission.md#放出電子)
- 単位と符号 → [共通の規約](../../conventions.md)
