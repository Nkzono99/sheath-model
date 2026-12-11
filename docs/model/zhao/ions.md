# イオン流体

<a id="イオン"></a>

イオンは、上流から境界へ流れ込む超音速の流体ビームとして扱います。この頁では、連続の式と運動方程式から密度比 $`r(\phi) = n_i / n_{i\infty}`$ の式を導き、2 つある解のどちらを採るか、イオンが越えられる電位の上限（臨界電位）、冷たい極限、Bohm 条件との関係を書きます。Zhao モデルと [固定入射モデル](../fixed/index.md#fixed-reservoir) は同じイオンの式を使います。

## 記号と前提

| 記号 | 定義 |
| --- | --- |
| $`n_{i\infty}`$、$`u_{i\infty}`$ | 上流（$`\phi = 0`$）でのイオン密度 [m⁻³] と、境界向きの法線速度 [m/s] |
| $`T_i`$、$`\gamma`$ | イオン温度 [eV] と圧力項の係数（入力の `ion_pressure_factor`） |
| $`K_i`$ | 上流の法線運動エネルギー $`m_i u_{i\infty}^2 / (2e)`$ [eV] |
| $`\alpha_i`$ | 圧力エネルギー $`\gamma T_i`$ [eV] |
| $`r`$ | 密度比 $`n_i / n_{i\infty}`$ |

- イオンは 1 価の正イオンで、衝突せず、定常です。分布関数は持たず、密度 $`n_i`$ と流速 $`u_i`$（境界向きが正）だけで表します。
- 境界に届いたイオンは吸収されます。反射や境界からのイオン放出はありません。
- 圧力は $`dp_i / dn_i = \gamma\,e T_i`$ と置き、$`\gamma`$ と $`T_i`$ は上流の値のまま一定とします。$`\gamma = 1`$ が等温、$`\gamma = 3`$ が 1 次元の断熱に当たります。
- 既定は冷たいイオン（`ion_temperature_ev = 0`、`ion_pressure_factor = 1`）です。

[数値解法](../../numerics.md#規格化) の解マップの鍵では、$`\alpha_i`$ を $`\alpha`$ と書いています。放出電子の頁の $`K`$（放出電子の法線エネルギー）と区別するため、この節ではイオンの量に添字 $`i`$ を付けます。

## 密度比の式

定常の連続の式から、数流束はどの高さでも同じです。

```math
n_i u_i = n_{i\infty} u_{i\infty} \equiv \Gamma_i
```

定常の運動方程式は、電場の力と圧力勾配を右辺に持ちます。

```math
m_i u_i \frac{du_i}{dz} = -e\frac{d\phi}{dz} - \frac{\gamma\,e T_i}{n_i}\frac{dn_i}{dz}
```

これを上流（$`\phi = 0`$、$`u_i = u_{i\infty}`$、$`n_i = n_{i\infty}`$）から積分すると

```math
\frac{1}{2} m_i \left(u_i^2 - u_{i\infty}^2\right) + \gamma\,e T_i \ln\frac{n_i}{n_{i\infty}} + e\phi = 0
```

となります（Sana & Mishra 2026, Phys. Plasmas の式 (A7) と同じ形）。連続の式から $`u_i = u_{i\infty}/r`$ を代入し、$`e`$ で割ると、密度比を決める式

```math
K_i\left(\frac{1}{r^2} - 1\right) + \alpha_i \ln r + \phi = 0
```

が得られます。密度比は局所の電位だけの関数で、$`\phi = 0`$ で $`r = 1`$ です。

## 超音速側の解と臨界電位

上の式を $`\phi`$ について解くと $`\phi(r) = K_i (1 - 1/r^2) - \alpha_i \ln r`$ で、その傾きは

```math
\frac{d\phi}{dr} = \frac{2K_i}{r^3} - \frac{\alpha_i}{r}
```

です。$`\phi(r)`$ は $`r_s = \sqrt{2K_i/\alpha_i}`$ で最大になります。この点では流速が $`u_i = u_{i\infty}/r_s = \sqrt{e\alpha_i/m_i}`$ で、イオンの音速に等しくなります（音速点）。$`r < r_s`$ が超音速側、$`r > r_s`$ が亜音速側です。

- **入口の条件**：上流の $`r = 1`$ が超音速側にあるには $`r_s > 1`$、すなわち $`2K_i > \alpha_i`$（$`m_i u_{i\infty}^2 > \gamma\,e T_i`$）が必要です。これを満たさない入力は受け付けません。
- **解の選択**：ある電位に対して式を満たす $`r`$ は、超音速側と亜音速側に 1 つずつあります。上流の $`r = 1`$ から連続につながるのは超音速側だけなので、実装は常に超音速側の解（$`0 < r \le r_s`$）を採ります。
- **電位に対する変化**：超音速側では $`d\phi/dr > 0`$ なので、電位が上がるとイオンは減速して密度が上がり、電位が下がると加速されて密度が下がります。
- **臨界電位**：イオンが越えられる電位の上限は、音速点の電位

```math
\phi_{\mathrm{crit}} = K_i - \frac{\alpha_i}{2} - \frac{\alpha_i}{2}\ln\frac{2K_i}{\alpha_i}
```

です。$`\phi > \phi_{\mathrm{crit}}`$ を満たす $`r`$ はなく、イオンはそこへ届きません。プロファイル上の最高電位（Type A / B では $`\phi_H`$、$`\phi_H < 0`$ の Type A と Type C では上流の 0）が $`\phi_{\mathrm{crit}}`$ を超える根は棄却されます（[物理解の判定条件](admissibility.md#物理解の判定)）。

冷たいイオン（$`\alpha_i = 0`$）では、式は閉じた形になります。

```math
r = \left(1 - \frac{\phi}{K_i}\right)^{-1/2}, \qquad \phi_{\mathrm{crit}} = K_i
```

これは Zhao et al. (2021) の式 (11) です。臨界電位は、ビームが止まる電位に当たります。

## 上流での傾きと Bohm 条件

上流での密度比の傾きは

```math
\left.\frac{dr}{d\phi}\right|_{\phi = 0} = \frac{1}{2K_i - \alpha_i}
```

です。電荷密度が上流で $`\rho \simeq \rho'(0)\,\phi`$ と書けるとき、Poisson の一次積分は $`E^2 \simeq -\rho'(0)\,\phi^2/\varepsilon_0`$ を与えるので、実数の電場には $`\rho'(0) \le 0`$、すなわち

```math
\frac{n_{i\infty}}{2K_i - \alpha_i} \le \left.\frac{d(n_e + n_{\mathrm{em}})}{d\phi}\right|_{\phi = 0}
```

が必要です。電子が Boltzmann 分布（傾き $`n_{i\infty}/T_e`$）なら、これは $`m_i u_{i\infty}^2 \ge e(T_e + \gamma T_i)`$ という一般化 Bohm 条件になります。このモデルの電子は自由・反射の背景電子と放出電子の和で、傾きは解ごとに違います。そのため、実装は Bohm 速度を使った条件を置かず、次の 2 つだけを課します。

1. 入口が超音速側にある（$`2K_i > \alpha_i`$）。
2. 解いたプロファイルの全域で $`E^2 \ge 0`$ で、イオンが全域に届く（[物理解の判定条件](admissibility.md#物理解の判定)）。

入口速度を Bohm 速度へ書き換えることもしません。入力型の `cs_mps`（$`\sqrt{eT_e/m_i}`$）と `mach` は規格化のための量で、解の条件には使いません。遅い流入は、2 の判定を通らないことで棄却されます。放出源のない冷たいイオン・無ドリフトの入力（`FixedEntryParams(emission_density_m3=0)`、$`T_e = 12`$ eV）で流入速度だけを変えると、Type C の根は `mach` が 1.00 以上では採用され（1.05 で $`\phi_H = -33.6`$ V、1.00 で −34.2 V）、0.98 以下では棄却されます。月面の既定で太陽高度を下げた場合も、`mach` が 1.08 の 4.5° では Type C の根（−14.1 V）があり、0.96 の 4° では棄却されます。

Type B と、ドリフトのある Type A / C では、電子の密度が上流で $`\phi`$ の 1 次より強い項を持つので、上の傾きの比較は成り立ちません。これらは [Type B の上流漸近条件](admissibility.md#type-b-の上流漸近条件) と [上流の帯](upstream-band.md#ドリフトのある-ac-と上流の帯) で扱います。

## 数値例と図

月面の既定（陽子、$`v_{\mathrm{sw}} = 468`$ km/s）では、法線の流入エネルギーは太陽高度で決まり、高い太陽高度ではシースの電位（数 V）よりずっと大きいので、冷たいイオンの密度はほとんど変わりません。

| 太陽高度 | $`u_{i\infty}`$ [km/s] | $`K_i`$ [eV] | `mach` | シース内の密度比の例 |
| ---: | ---: | ---: | ---: | --- |
| 90° | 468 | 1143 | 13.80 | — |
| 60° | 405 | 857 | 11.95 | 無ドリフトの A の境界（+3.84 V）で 1.0022、ドリフトありの A の極小（−1.19 V）で 0.9993 |
| 20° | 160 | 134 | 4.72 | — |
| 10° | 81 | 34.5 | 2.40 | 無ドリフトの C の境界（−4.24 V）で 0.944 |

温かいイオンにすると臨界電位が下がります。太陽高度 60°（$`K_i = 857`$ eV）では次のとおりです。

| $`T_i`$ [eV]、$`\gamma`$ | $`\alpha_i`$ [eV] | 音速 $`\sqrt{e\alpha_i/m_i}`$ [km/s] | $`r_s`$ | $`\phi_{\mathrm{crit}}`$ [V] |
| --- | ---: | ---: | ---: | ---: |
| 0（既定） | 0 | 0 | — | 857 |
| 10、1 | 10 | 31.0 | 13.1 | 827 |
| 10、3 | 30 | 53.6 | 7.56 | 782 |
| 100、3 | 300 | 170 | 2.39 | 446 |

この流入エネルギーでは、$`T_i = 100`$ eV・$`\gamma = 3`$ としても無ドリフトの Type A の根は $`\phi_H`$、$`\phi_m`$ とも 0.4 mV しか動きません。イオンの温度が根に効くのは、太陽高度が低く $`K_i`$ が $`\alpha_i`$ や電位の大きさに近づく場合です。

![流体イオンの密度比と臨界電位。左は電位を流入エネルギーで割った値に対する密度比で、冷たい極限と、圧力エネルギーが流入エネルギーの 2 倍に対して 0.2、0.5 の場合を示し、音速点で超音速側の解が終わる。中央は臨界電位が圧力エネルギーの増加とともに下がることを示す。右は月面の既定での密度の変化で、太陽高度 10 度では電位マイナス 15 ボルトで 16 パーセント下がる。](../../figures/model_zhao_ions.png)

> 左：横軸は $`\phi/K_i`$、縦軸は密度比 $`r`$ です。実線が採る解（超音速側）、破線が採らない解（亜音速側）、丸が音速点で、そこより高い電位にイオンは届きません。冷たい極限（黒）は $`\phi = K_i`$ で発散します。中央：$`\phi_{\mathrm{crit}}/K_i`$ を $`\alpha_i/2K_i`$ に対して示したもので、印は太陽高度 60° の流入（$`K_i = 857`$ eV）での既定（857 V）、$`T_i = 10`$ eV・$`\gamma = 3`$（782 V）、$`T_i = 100`$ eV・$`\gamma = 3`$（446 V）です。右：冷たいイオンの $`r - 1`$ を電位に対して示したもので、60° と 90° では ±1% 以内、10° では −15 V で −16% です。図の作り方は [図と計算例](../../examples.md#モデルの頁の図) にあります。

```python
from scipy.constants import e
from sheath_model import ZhaoParams, ion_critical_potential, ion_density_ratio

params = ZhaoParams()
entry_ev = 0.5 * params.ion_mass_kg * params.ion_entry_speed_mps**2 / e
print(f"{entry_ev:.1f} eV")
# 857.5 eV
print(f"{ion_density_ratio(3.840, entry_ev):.4f} {ion_critical_potential(entry_ev):.1f}")
# 1.0022 857.5
print(f"{ion_density_ratio(3.840, entry_ev, 30.0):.4f} {ion_critical_potential(entry_ev, 30.0):.1f}")
# 1.0023 781.8
```

## 速度分布の扱い

イオンは流体として解くので、モデルの中に速度分布はありません。Python の `SheathProfile.vdf(..., species="swi")` は、**冷たいイオン**（$`T_i = 0`$）に限って、局所の流速 $`u_i = u_{i\infty}/r`$ に置いたビームを幅の狭い Gauss 分布（幅は `ion_sigma_frac`）で表示用に描いたものを返します。温かいイオン（$`T_i > 0`$）では流体の式に対応する速度分布を定義していないので、イオンの VDF 生成は **`ValueError`** になります（`species="swe"` または `"phe"` を指定すれば電子の VDF は得られます）。

## API との対応

| 内容 | Python | Fortran |
| --- | --- | --- |
| 上流の密度、法線速度 | `ion_density_m3`、`ion_entry_speed_mps`（[`FixedEntryParams`](../../python-api.md#fixedentryparams)）。[`ZhaoParams`](../../python-api.md#zhaoparams) は `solar_wind_speed_mps` と `ion_drift_mode` から構成 | [`plasma_input`](../../fortran-api.md#物理入力) の同名の成分。[`zhao_equilibrium_input`](../../fortran-api.md#j0-の入力) は `solar_wind_speed_mps` と `ion_drift_mode` |
| 温度、圧力項の係数、質量 | `ion_temperature_ev`、`ion_pressure_factor`、`ion_mass_kg` | 同名の成分 |
| 密度比 $`r(\phi)`$ | [`ion_density_ratio(potential_v, entry_energy_ev, pressure_energy_ev=0.0)`](../../python-api.md#補助関数とコマンドライン)。届かない電位では `ValueError` | [`ion_density_ratio`](../../fortran-api.md#補助関数と定数)。届かない電位では `NaN` |
| 臨界電位 $`\phi_{\mathrm{crit}}`$ | `ion_critical_potential(entry_energy_ev, pressure_energy_ev=0.0)`。入口が音速以下なら `ValueError` | `ion_critical_potential`。入口が音速以下なら `NaN` |
| 局所の密度 $`n_i`$ | [`DensityResult.ion_m3`](../../python-api.md#結果) | [`sheath_density_result%ion_m3`](../../fortran-api.md#局所密度) |
| 流束 $`\Gamma_i`$ | `SheathProfile.fluxes(z)` の `-Gamma_swi_signed_m2s` | 結果型の `ion_inward_flux_m2_s` |

`entry_energy_ev` が $`K_i`$、`pressure_energy_ev` が $`\alpha_i`$ です。

## 関連する頁

- [Zhao モデルの概要](index.md#zhao-モデル)：3 つの集団と方程式の全体
- [閉じ方と未知数](closures.md#太陽風と照射角からの入力)：太陽風速度と太陽高度から法線速度を作る規則
- [物理解の判定条件](admissibility.md#物理解の判定)：イオンの到達と $`E^2 \ge 0`$ の判定
- [適用範囲と限界](../limits.md#適用範囲)：流体イオンの仮定が外れる場合
