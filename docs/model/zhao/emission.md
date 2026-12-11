# 放出電子

<a id="放出電子"></a>

放出電子は、境界から上流向きに出る電子（月面では光電子が代表）です。この頁では、放出源を表す微分数流束、障壁で分かれる脱出と戻り、半 Maxwell 源と bin 源それぞれの密度と流束の式、電位の形による違い、太陽高度から光電子源を作る規則を書きます。

## 記号と前提

| 記号 | 定義 |
| --- | --- |
| $`K`$ | 境界を出るときの法線運動エネルギー [eV] |
| $`g(K)`$ | 外向きの微分数流束 $`d\Gamma/dK`$ [m⁻² s⁻¹ eV⁻¹] |
| $`\phi_{\min}`$、$`B`$ | 境界から上流までの電位の最小値と、放出電子が越える障壁 $`B = \phi_H - \phi_{\min} \ge 0`$ [V] |
| $`q`$ | 境界からその電位までに失うエネルギー $`q = \phi_H - \phi`$ [eV]（電位が境界より高い場所では負） |
| $`v_*`$ | 1 eV の電子の速さ $`\sqrt{2e/m_e}`$ |
| $`N_{\mathrm{em}}`$、$`T_{\mathrm{em}}`$、$`v_{\mathrm{em}}`$ | 半 Maxwell 源の規格化 [m⁻³]、温度 [eV]、熱速度 $`\sqrt{2eT_{\mathrm{em}}/m_e}`$ |

- 放出電子は境界から $`+z`$ 向きに出て、衝突せず、法線方向の全エネルギーを保存します。エネルギー $`K`$ で出た電子の、電位 $`\phi`$ での法線の速さは $`v_*\sqrt{K - q}`$ です。
- 境界へ戻ってきた電子は吸収されます。
- 放出源は電位によりません。境界電位が変わっても $`g(K)`$ は同じで、変わるのは脱出と戻りの分かれ方です。
- 光電子・二次電子など放出の由来は区別せず、1 つの $`g(K)`$ として与えます。

## 微分数流束と、脱出・戻り

境界から $`+z`$ 向きに出る電子の分布は、法線運動エネルギー $`K`$ [eV] に対する外向き微分数流束 $`g(K) = d\Gamma/dK`$ [m⁻² s⁻¹ eV⁻¹] で定まります。境界から最小電位までの障壁を $`B = \phi_H - \phi_{\min} \ge 0`$ とすると、

- $`K \ge B`$：障壁を越えて上流へ抜ける（**escape**、自由集団）
- $`K < B`$：途中で折り返して境界へ戻る（**return**、捕捉集団）

となり、数流束は

```math
\Gamma_{\mathrm{out}} = \int_0^{\infty} g(K)\,dK, \qquad
\Gamma_{\mathrm{esc}} = \int_B^{\infty} g(K)\,dK, \qquad
\Gamma_{\mathrm{ret}} = \int_0^{B} g(K)\,dK
```

です。流束は常に $`\Gamma_{\mathrm{out}} = \Gamma_{\mathrm{esc}} + \Gamma_{\mathrm{ret}}`$ を満たします。上流へ運ばれる正味の流束は $`\Gamma_{\mathrm{esc}}`$ で、[零電流の条件](closures.md#閉じ方と未知数) にはこれが入ります。

密度は、流束を速さで割って積分します。

```math
n_{\mathrm{em,free}}(\phi) = \int_{\max(B,\,q)}^{\infty} \frac{g(K)}{v_*\sqrt{K - q}}\,dK, \qquad
n_{\mathrm{em,capt}}(\phi) = 2\int_{\max(q,\,0)}^{B} \frac{g(K)}{v_*\sqrt{K - q}}\,dK
```

`return` 流束は境界へ戻る片道 1 回分を数えますが、**局所密度には戻る電子の往路と復路の両方（2 倍）を含めます**。捕捉集団の式の係数 2 がこれに当たります。捕捉集団は、その電位まで届くエネルギー（$`K \ge q`$）を持ち、障壁は越えない（$`K < B`$）電子です。

放出源の与え方は 2 通りです。

| 放出源の種類 | 指定パラメータ | 外向き流束・脱出流束 |
| --- | --- | --- |
| **Maxwell 源** | 半 Maxwell 分布の規格化 $`N_{\mathrm{em}}`$ [m⁻³]、温度 $`T_{\mathrm{em}}`$ [eV]<br>（外向き半分の境界密度は $`N_{\mathrm{em}}/2`$） | $`\Gamma_{\mathrm{out}} = N_{\mathrm{em}}\sqrt{2eT_{\mathrm{em}}/m_e} / (2\sqrt{\pi})`$<br>$`\Gamma_{\mathrm{esc}} = \Gamma_{\mathrm{out}}\,e^{-B/T_{\mathrm{em}}}`$ |
| **bin 源**（Fortran） | 昇順のエネルギー境界 $`[k_0, k_1, \dots, k_N]`$ [eV] と各 bin の積分数流束 $`\Gamma_j`$ [m⁻² s⁻¹] | 各 bin 内で $`g_j = \Gamma_j / (k_j - k_{j-1})`$ が一定、範囲外は 0。escape / return は各 bin を $`B`$ で分割した割合 |

## Maxwell 源

境界での外向きの速度分布を、規格化 $`N_{\mathrm{em}}`$、温度 $`T_{\mathrm{em}}`$ の Maxwell 分布の外向き半分 $`f(v_z) = N_{\mathrm{em}}\,e^{-v_z^2/v_{\mathrm{em}}^2} / (\sqrt{\pi}\,v_{\mathrm{em}})`$（$`v_z > 0`$）とします。$`v_z\,dv_z = (v_*^2/2)\,dK`$ から、微分数流束は

```math
g(K) = \frac{\Gamma_{\mathrm{out}}}{T_{\mathrm{em}}}\,e^{-K/T_{\mathrm{em}}}, \qquad
\Gamma_{\mathrm{out}} = \frac{N_{\mathrm{em}} v_{\mathrm{em}}}{2\sqrt{\pi}}
```

です。脱出と戻りの流束は

```math
\Gamma_{\mathrm{esc}} = \Gamma_{\mathrm{out}}\,e^{-B/T_{\mathrm{em}}}, \qquad
\Gamma_{\mathrm{ret}} = \Gamma_{\mathrm{out}}\left(1 - e^{-B/T_{\mathrm{em}}}\right)
```

で、密度の積分は閉じた形になります。

```math
n_{\mathrm{em,free}}(\phi) = \frac{N_{\mathrm{em}}}{2}\,e^{(\phi - \phi_H)/T_{\mathrm{em}}}\,\mathrm{erfc}\!\left(\sqrt{\frac{\phi - \phi_{\min}}{T_{\mathrm{em}}}}\right)
```

```math
n_{\mathrm{em,capt}}(\phi) = N_{\mathrm{em}}\,e^{(\phi - \phi_H)/T_{\mathrm{em}}}\,\mathrm{erf}\!\left(\sqrt{\frac{\phi - \phi_{\min}}{T_{\mathrm{em}}}}\right)
```

- 境界（$`\phi = \phi_H`$）では、自由が $`\tfrac{1}{2} N_{\mathrm{em}}\,\mathrm{erfc}\sqrt{B/T_{\mathrm{em}}}`$、捕捉が $`N_{\mathrm{em}}\,\mathrm{erf}\sqrt{B/T_{\mathrm{em}}}`$ です。障壁がない（$`B = 0`$）と外向きの半分 $`N_{\mathrm{em}}/2`$ だけが残り、障壁が高いとほぼすべてが戻って密度は $`N_{\mathrm{em}}`$ に近づきます。
- 最小電位（$`\phi = \phi_{\min}`$）では捕捉集団の密度が 0 になり、自由集団の密度は最大の $`\tfrac{1}{2} N_{\mathrm{em}}\,e^{-B/T_{\mathrm{em}}}`$ になります。自由集団はここで最も遅くなるためです。
- 上流（$`\phi = 0`$）の自由集団の密度 $`\tfrac{1}{2} N_{\mathrm{em}}\,e^{-\phi_H/T_{\mathrm{em}}}\,\mathrm{erfc}\sqrt{-\phi_{\min}/T_{\mathrm{em}}}`$ は、[上流の準中性](closures.md#閉じ方と未知数) に入ります。

## bin 源

bin 源は、昇順のエネルギー境界 $`[k_0, k_1, \dots, k_N]`$ [eV] と各 bin の積分数流束 $`\Gamma_j`$ で与えます。Zhao モデルは各 bin の中で $`g_j = \Gamma_j/(k_j - k_{j-1})`$ を一定とし、範囲外を 0 とします。粒子シミュレーションで数えたエネルギー別の流束を、分布の形を仮定せずに渡すための形です。

脱出流束は、各 bin のうち $`B`$ より上にある部分の和です。

```math
\Gamma_{\mathrm{esc}} = \sum_j g_j\,\max\!\left(0,\; k_j - \max(k_{j-1}, B)\right)
```

bin 源の局所密度は、$`v_* = \sqrt{2e/m_e}`$、$`q = \phi_H - \phi`$ とすると、各 bin $`[k_a, k_b]`$（微分数流束 $`g`$）について

```math
n_{\mathrm{free}}(\phi) = \frac{2 g}{v_*}\left[\sqrt{k_b - q} - \sqrt{\max(k_a, B, q) - q}\right] \quad (k_b > \max(k_a, B, q))
```

```math
n_{\mathrm{capt}}(\phi) = \frac{4 g}{v_*}\left[\sqrt{\min(k_b, B) - q} - \sqrt{\max(k_a, q) - q}\right] \quad (\min(k_b, B) > \max(k_a, q))
```

で、条件を満たさない bin の寄与は 0 です。全体の密度は bin についての和です。戻る電子の密度は区間 $`[\max(k_a, q), \min(k_b, B)]`$ に対して往復分として係数を 2 倍（$`4g/v_*`$）にしています。密度・流束・Poisson 積分はすべて同一の $`g(K)`$ から整合的に計算されます。

固定入射モデルは、同じ bin 源を各 bin の流束を保つ連続なスペクトルに再構成して使います（[bin 放出源の再構成](../fixed/binned-emission.md#fixed-binned-emission)）。Zhao モデルは再構成せず、区分一定のまま使います。

## 電位の形による違い

戻る放出電子が存在するのは **Type A の極小より境界側** と **Type B の全域** だけです。

| 場所 | $`\phi_{\min}`$ | 障壁 $`B`$ | ある集団 |
| --- | --- | --- | --- |
| Type A の極小より境界側 | $`\phi_m`$ | $`\phi_H - \phi_m`$ | 自由と捕捉 |
| Type A の極小より上流側 | $`\phi_m`$ | $`\phi_H - \phi_m`$ | 自由だけ（捕捉集団は極小の手前で折り返す） |
| Type B の全域 | 0（上流） | $`\phi_H`$ | 自由と捕捉 |
| Type C の全域 | $`\phi_H`$（境界） | 0 | 自由だけ（すべて脱出し、$`\Gamma_{\mathrm{esc}} = \Gamma_{\mathrm{out}}`$） |

Type B では、捕捉集団の折り返し点が上流の 0 V まで連続に分布します。上流に近づくと捕捉集団の密度は $`\sqrt{\phi}`$ に比例して 0 に近づき、この平方根の項が [Type B の上流漸近条件](admissibility.md#type-b-の上流漸近条件) に現れます。

## 太陽高度から作る光電子源

`ZhaoParams`（Python）と `zhao_equilibrium_input`（Fortran）は、太陽高度 $`\alpha`$ から半 Maxwell の光電子源を作ります。

```math
N_{\mathrm{em}} = n_{\mathrm{pe,ref}}\,\sin\alpha, \qquad T_{\mathrm{em}} = T_{\mathrm{pe}}
```

$`n_{\mathrm{pe,ref}}`$（`photoelectron_reference_density_m3`）は垂直入射（$`\alpha = 90^\circ`$）での規格化で、斜めに入る太陽光では単位面積あたりの光量が $`\sin\alpha`$ 倍になることを表します（Zhao et al. 2021 の $`64\sin\alpha`$ cm⁻³ に当たります）。温度は太陽高度によりません。外向きの放出流束は $`\Gamma_{\mathrm{out}} = n_{\mathrm{pe,ref}}\sin\alpha\;v_{\mathrm{em}}/(2\sqrt{\pi})`$ で、月面の既定（64 cm⁻³、2.2 eV）では 90° で 1.59 × 10¹³ m⁻² s⁻¹（電流密度 2.54 µA/m²）、60° で 1.38 × 10¹³ m⁻² s⁻¹（2.20 µA/m²）です。

放出電流密度 $`J_{\mathrm{ph}}`$ と温度から与えたい場合は、$`N_{\mathrm{em}} = 2\sqrt{\pi}\,J_{\mathrm{ph}} / (e\,v_{\mathrm{em}})`$ で規格化に直し、`FixedEntryParams` / `maxwellian_emission` に渡します（4.5 µA/m²・2.2 eV なら 113 cm⁻³）。

## 数値例と図

月面の既定の入力（太陽高度 60°、$`N_{\mathrm{em}} = 55.4`$ cm⁻³、$`\Gamma_{\mathrm{out}} = 13.75 \times 10^{12}`$ m⁻² s⁻¹）での値です。ドリフトありの A は [上流の帯](upstream-band.md#ドリフトのある-ac-と上流の帯) を `upstream_band_tolerance = 0.5` で受理した根です。

| | 無ドリフト A | 無ドリフト B | ドリフトあり A | ドリフトあり B |
| --- | ---: | ---: | ---: | ---: |
| 障壁 $`B`$ [V] | 4.172 | 4.279 | 3.844 | 4.059 |
| 脱出 $`\Gamma_{\mathrm{esc}}`$ [10¹² m⁻² s⁻¹]（割合） | 2.06（15.0%） | 1.97（14.3%） | 2.40（17.4%） | 2.17（15.8%） |
| 戻り $`\Gamma_{\mathrm{ret}}`$ [10¹² m⁻² s⁻¹] | 11.69 | 11.79 | 11.36 | 11.58 |
| 境界での捕捉の密度 [cm⁻³] | 52.6 | 52.7 | 52.0 | 52.4 |
| 境界での自由の密度 [cm⁻³] | 1.43 | 1.35 | 1.71 | 1.52 |
| 上流での自由の密度 [cm⁻³] | 2.82 | 3.96 | 2.47 | 4.38 |

放出された電子の 83〜86% は境界へ戻ります。Type B は Type A より上流の放出電子が多くなります。Type A では極小を越えた電子が上流へ向かって加速されて薄くなるのに対し、Type B では障壁を越えたところがそのまま上流で、遅いまま残るためです。太陽高度 10° の Type C（無ドリフト、$`\phi_H = -4.24`$ V）では障壁がなく、放出された電子はすべて脱出します。境界での密度は $`N_{\mathrm{em}}/2 = 5.56`$ cm⁻³ で、上流では加速されて 1.89 cm⁻³ になります。

![月面の既定の入力で太陽高度 60 度、無ドリフトの Type A について、左に放出電子の微分数流束が障壁 4.17 ボルトで境界へ戻る部分と上流へ脱出する部分に分かれる様子、右に電位に沿った自由集団と捕捉集団の密度を示す。捕捉集団は境界で 52.6 毎立方センチメートルあり、極小で 0 になる。自由集団は極小で最大になる。](../../figures/model_zhao_emission.png)

> 左：$`g(K)`$（実線は 2.2 eV の Maxwell 源）のうち、障壁 $`B = 4.17`$ V より下の薄い色の面積が境界へ戻る流束（11.69）、上の濃い色の面積が脱出する流束（2.06、全体の 15.0%）です（単位 10¹² m⁻² s⁻¹）。右：横軸は電位で、左端が境界、点線が極小、右端が上流です（極小の左右で縮尺が違います）。捕捉集団（破線）は境界の 52.6 cm⁻³ から極小で 0 まで下がり、自由集団（実線）は境界 1.43、極小 4.16、上流 2.82 cm⁻³ です。黒い破線は、同じ流束を 8 個の bin（境界 0、0.25、0.5、1、2、3.5、5.5、9、20 eV）に分けた bin 源を同じ電位構造で評価したもので、bin の端で密度の傾きが折れます。この bin 源で $`J_z = 0`$ を解き直すと、Type A の根は $`\phi_H = +4.05`$ V、$`\phi_m = -0.31`$ V になります（Maxwell 源では +3.84 V、−0.33 V）。図の作り方は [図と計算例](../../examples.md#モデルの頁の図) にあります。

次のコードは、境界での密度を閉じた式と比べます。

```python
import math
from scipy.special import erf, erfc
from sheath_model import SheathSolver, ZhaoParams

params = ZhaoParams(electron_drift_mode="zero")
root = SheathSolver().solve_equilibrium(params, branch="A")
barrier = root.surface_potential_v - root.minimum_potential_v
x = math.sqrt(barrier / params.emission_temperature_ev)
wall = root.density(root.surface_potential_v, side="lower")
n_em = params.emission_density_m3
print(f"{wall.emitted_free_m3 / 1e6:.3f} {0.5 * n_em * erfc(x) / 1e6:.3f}")
# 1.427 1.427
print(f"{wall.emitted_captured_m3 / 1e6:.2f} {n_em * erf(x) / 1e6:.2f}")
# 52.57 52.57
gamma_out = n_em * params.v_emission_th_mps / (2.0 * math.sqrt(math.pi))
print(f"{gamma_out:.3e} {gamma_out * math.exp(-barrier / params.emission_temperature_ev):.3e}")
# 1.375e+13 2.065e+12
```

## API との対応

| 内容 | Python | Fortran |
| --- | --- | --- |
| Maxwell 源 | `emission_density_m3`、`emission_temperature_ev`（[`FixedEntryParams`](../../python-api.md#fixedentryparams)） | [`maxwellian_emission(density_m3, temperature_ev)`](../../fortran-api.md#放出源) |
| bin 源 | Zhao モデルでは対応していません | [`binned_emission(energy_edges_ev, bin_flux_m2_s)`](../../fortran-api.md#放出源) |
| 太陽高度からの光電子源 | [`ZhaoParams`](../../python-api.md#zhaoparams) の `photoelectron_reference_density_m3`、`photoelectron_temperature_ev`。構成された値は `emission_density_m3`、`emission_temperature_ev` | [`zhao_equilibrium_input`](../../fortran-api.md#j0-の入力) の同名の成分 |
| 外向き・脱出・戻りの流束 | `SheathProfile.fluxes(z)` の `Gamma_phe_free_outgoing_m2s`、`Gamma_phe_captured_outgoing_m2s`、`Gamma_phe_captured_returning_m2s` | [`emitted_fluxes(source, mass_kg, barrier_v, outward, escape, returning)`](../../fortran-api.md#放出源)、結果型の `emitted_escape_flux_m2_s` ほか |
| 自由・捕捉の密度 | [`DensityResult`](../../python-api.md#結果) の `emitted_free_m3`、`emitted_captured_m3` | [`evaluate_density`](../../fortran-api.md#局所密度) の `emitted_free_m3`、`emitted_captured_m3` |
| 速度分布 | `SheathProfile.vdf(z, species="phe")` の `g_free_outgoing`、`g_captured_outgoing`、`g_captured_returning` | 提供していません |

Python の固定入射モデルは `BinnedEmission` を受け取りますが、これは連続に再構成したスペクトルで、この頁の区分一定の bin 源とは別のものです。

## 関連する頁

- [Zhao モデルの概要](index.md#zhao-モデル)：3 つの集団と方程式の全体
- [電位の形](potential-types.md#電位の形type-abc)：どの Type のどこに捕捉集団があるか
- [閉じ方と未知数](closures.md#太陽風と照射角からの入力)：太陽高度と太陽風からの入力の変換
- [bin 放出源の再構成](../fixed/binned-emission.md#fixed-binned-emission)：固定入射モデルでの bin 源の扱い
- [粒子シミュレータとの結合](../../coupling.md)：シミュレータで数えた流束を放出源として渡す方法
