# ドリフトのある A/C と上流の帯

<a id="ドリフトのある-ac-と上流の帯"></a>

背景電子に境界向きのドリフトがあると、Type A と Type C の根は、上流のすぐ内側に電場が実数にならない狭い電位幅（上流の帯）を持ちます。この頁では、帯の原因になる密度の対数項の導出、帯の幅と場の不足の定義、2 つの対処法、帯を受理した根が返す量、分離形との関係を書きます。

> [!WARNING]
> 内向きドリフト（$`u > 0`$）を持つ背景電子と完全反射を仮定した **Type A / C は、厳密な半無限の上流条件（$`\phi = 0`$、$`E = 0`$）に接続できません。**

対象は、背景電子の反射集団がある Type A（極小より上流側）と Type C です。Type B は反射集団を持たないので、ドリフトがあっても帯はできません。記号は [背景電子](background-electrons.md#背景電子) と同じで、$`u = v_d/v_{\mathrm{th}}`$、$`\psi = \phi/T_e`$、上流からの深さを $`h = -\psi > 0`$ と書きます。

## なぜ接続できないのか

上流の遅い電子では $`g'(0) = 2 N_e u e^{-u^2} / (\sqrt{\pi}\,v_{\mathrm{th}}) > 0`$ となり、反射による鏡像分布 $`f(v_z) = g(\lvert v_z \rvert)`$ が $`v_z = 0`$ に尖った極小を持ちます。その結果、上流近傍 $`h = -\psi \to 0^+`$ で電子密度差に

```math
n_e(-h) - n_e(0) = \frac{N_e\,u\,e^{-u^2}}{\sqrt{\pi}}\,h \ln\frac{1}{h} + O(h)
```

という対数項が現れ、イオンや放出電子の正則な $`O(h)`$ 項を上回って、上流に接する狭い電位幅（**上流の帯**）で $`E^2 < 0`$ となります。

この尖った上流分布は Penrose 判定の積分が対数発散するため、ドリフトの大きさによらず運動論的に不安定であり、現実のプラズマでは緩和や散乱で滑らかになると考えられます。

### 対数項の導出

上流での速さ $`a`$ を積分変数に取ると、深さ $`h`$ での背景電子の密度は、局所の速さ $`w = \sqrt{a^2 - h}`$ を使って

```math
\frac{n_e(-h)}{N_e} = \frac{1}{\sqrt{\pi}}\left[\int_b^{\infty} + 2\int_{\sqrt{h}}^{b}\right] e^{-(a - u)^2}\,\frac{a}{\sqrt{a^2 - h}}\,da
```

です。第 1 項が自由集団、第 2 項が反射集団で、深さ $`h`$ まで届くのは上流で $`a \ge \sqrt{h}`$ だった電子だけです。第 2 項で分布を $`a = 0`$ のまわりに展開し、$`e^{-(a-u)^2} = e^{-u^2}(1 + 2ua + \cdots)`$ とします。

- 定数の項は $`\int_{\sqrt{h}}^{b} a\,da/\sqrt{a^2 - h} = \sqrt{b^2 - h}`$ を与え、$`h`$ の 1 次で変わるだけです。
- $`a`$ に比例する項は $`\int_{\sqrt{h}}^{b} a^2\,da/\sqrt{a^2 - h} = \tfrac{1}{2} b\sqrt{b^2 - h} + \tfrac{1}{2} h \ln\!\left[(b + \sqrt{b^2 - h})/\sqrt{h}\right]`$ を与え、ここから $`\tfrac{1}{4} h \ln(1/h)`$ が出ます。

係数 $`(2/\sqrt{\pi}) \cdot 2u e^{-u^2}`$ を掛けると上の対数項になります。対数項は、上流で速さがほぼ 0 だった電子が、深さ $`h`$ でゆっくり折り返して密度に大きく寄与することから生じ、その大きさは分布の $`a = 0`$ での傾き $`g'(0)`$ に比例します。無ドリフト（$`u = 0`$）の Maxwell 分布は $`a = 0`$ で傾きが 0 なので、対数項はありません。

### 帯の幅と場の不足

対数項の係数を $`A = N_e u e^{-u^2}/\sqrt{\pi}`$、イオン・放出電子・背景電子の正則な 1 次の項をまとめた係数を $`c`$ と書くと、上流のすぐ内側の電荷密度は

```math
\frac{\rho(-h)}{e} = h\left[c - A \ln\frac{1}{h}\right] + \cdots
```

です。無ドリフトなら $`\rho/e = c\,h`$（$`c > 0`$、イオンが多い）で、$`E^2 \ge 0`$ です。ドリフトがあると、$`h < e^{-c/A}`$ で対数項が勝って電荷密度が負になります。Poisson の一次積分は

```math
E^2(-h) = \frac{2 e T_e}{\varepsilon_0}\int_0^{h} \frac{\rho(-h')}{e}\,dh' = \frac{e T_e}{\varepsilon_0}\,h^2\left[c - \frac{A}{2} - A \ln\frac{1}{h}\right]
```

なので、$`h < e^{1/2 - c/A}`$ で $`E^2 < 0`$ です。$`u > 0`$ である限り $`A > 0`$ なので、この範囲は必ず上流に接して存在します。極小（Type C では境界）から上流へ向かって積分してきたプロファイルは、上流の 0 V に届く前に $`E = 0`$ になり、その先へ進めません。

帯の大きさを表す量を 2 つ定義します。

| 量 | 定義 | 上の近似での値 |
| --- | --- | --- |
| **帯の幅** [V] | $`E^2 < 0`$ となる、上流からの深さ $`-\phi`$ の上限 | $`T_e\,e^{1/2 - c/A}`$ |
| **場の不足** [V/m] | 帯の中での $`\sqrt{-\min E^2}`$ | $`e^{-c/A}\sqrt{e T_e A/(2\varepsilon_0)}`$（$`\rho = 0`$ となる深さ $`T_e e^{-c/A}`$ での値） |

幅は $`c/A`$ に指数関数的によるので、ドリフトが小さくなると急に狭くなります。実装は近似式を使わず、根の $`E^2(\phi)`$ を上流側で直接評価して幅と不足を測ります（等間隔の 129 点と、上流へ向かって半分ずつ近づく 48 点。幅は二分法で絞ります）。

## 実務での 2 つの対処法

以下は既定の、軌道に沿った写像（`electron_distribution = "orbit"`）での話です。[分離形](background-electrons.md#分離形) の背景電子ではこの帯は現れません。

ライブラリは勝手にドリフトを書き換えません。用途に応じて明示的に選択してください。

1. **無ドリフトで解く**：`zhao_equilibrium_input` / `ZhaoParams` では `electron_drift_mode = 'zero'`、その他では `electron_drift_mps = 0` を指定します。
2. **上流の帯を条件付きで受理する**：$`J_z = 0`$ および $`E_H`$ 指定の探索設定（`search`、Python は $`J_z = 0`$ のみ）で次のいずれか、または両方を正に設定します。

| 設定 | 受理条件 | 意味と目安 |
| --- | --- | --- |
| `upstream_band_tolerance` | 帯の電位幅が、A では $`\lvert \phi_m \rvert`$、C では $`\lvert \phi_H \rvert`$ のこの割合以下（0 以上 1 未満） | 相対的な電位幅による制限 |
| `upstream_field_floor_v_m` | 帯の内側での場の不足 $`\sqrt{-\min E^2}`$ がこの値 [V/m] 以下 | 上流境界を $`E = 0`$ の無限遠ではなく外部電場レベルに置くことに相当。太陽風の運動電場 $`\lvert \mathbf{u} \times \mathbf{B} \rvert`$（400 km/s・5 nT で約 2 mV/m）が目安 |

- 両方 0（既定）のときは棄却します。両方に正値を指定すると**両方**を満たす根だけを受理します。
- 帯は上流に接する側だけの許容です。Type A は極小より境界側で、Type C は境界で $`E^2 \ge 0`$ を満たす必要があります。C の帯が境界まで届く根は、場の不足が小さくても境界の電場が実数にならないので、どちらの設定でも受理しません。B と C の接続点（$`\phi_H \approx 0`$）の近くには、準中性と零電流を満たし帯が分布全体を覆う浅い C の根があり、この条件で除かれて探索は同じ枝の別の根へ進みます（月面の既定の太陽高度 11° では、$`\phi_H = -0.04`$ V の浅い根が除かれ、−3.48 V の根が返ります）。
- 受理した根は帯の幅 `upstream_negative_band_v` [V] と場の不足 `upstream_field_deficit_v_m` [V/m] を返し、プロファイルは帯の手前で打ち切ります。根の方程式（準中性・零電流・A の接続）は変わらないため、境界側の電位や流束は判定の仕方によりません。
- 既定の設定のまま `branch = "auto"` で解くと、ドリフトのある Type A / C は除外され、Type B の根があればそれが返ります（月面の既定の太陽高度 60° では $`\phi_H = +4.059`$ V の Type B）。

> **独立検証の結果**：たとえば $`n = 5`$ cm⁻³、$`T_e = 10`$ eV、400 km/s 法線入射、4.5 µA/m²・2.2 eV 光電子の条件では、帯の幅は A で約 51 mV（$`\lvert \phi_m \rvert = 0.79`$ V の 6.5%）、光電子なしの C で約 3 mV でした。遅い入射電子（$`a \lesssim a_s`$）のドリフトだけを除いて $`g'(0) = 0`$ とし軌道整合のまま解き直すと、A は $`a_s \ge 0.07`$、C は $`a_s \ge 0.02`$ で帯が消え、境界側の量は帯を受理した根と数十 mV 以内で一致しました（[検証記録](../../../outputs/upstream_relaxation_20261009/REPORT.md)）。

## 受理した根が返す量

帯を受理した根は、無ドリフトの根と同じ結果型で返り、次の点が違います。

| 出力 | 内容 |
| --- | --- |
| `upstream_negative_band_v` | 帯の幅 [V]。帯がなければ 0 |
| `upstream_field_deficit_v_m` | 場の不足 [V/m]。帯がなければ 0 |
| プロファイル | 帯の手前で打ち切ります。最後の点の深さは、帯の幅に、残りの電位幅（A では $`\lvert \phi_m \rvert`$ − 帯の幅）の `upstream_band_margin`（既定 0.05）倍を足した値です。0 V までの延長は付け足しません |
| 境界側の量 | $`\phi_H`$、$`\phi_m`$、$`N_e`$、流束は根の方程式で決まり、受理の設定によりません |

月面の既定（太陽高度 60°）の Type A では、プロファイルは深さ 99.4 mV（42.0 mV ＋ 0.05 × 1147.7 mV）、高さ 73.1 m で終わり、そこでの電場は −3.2 mV/m です。同じ入力の無ドリフトの Type A は、深さ 2.2 mV、高さ 82.5 m まで続きます。

## 分離形との関係

背景電子を [分離形](background-electrons.md#分離形)（Zhao et al. 2021 の式 (5)）に替えると、密度は $`e^{\psi}\left[\tfrac{1}{2}\mathrm{erfc}(s - u) + \mathrm{erf}(s - u) + \mathrm{erf}(u)\right]`$（$`s = \sqrt{\psi - \psi_{\min}}`$）で、上流の近くで $`\psi`$ の解析的な関数です。対数項がないので帯はできず、ドリフトのある Type A / C も既定の判定のまま解けます。ただし分離形は、上流の分布をエネルギー保存で運んだ形ではなく、自由集団の流束が位置で変わります。帯が出ないのは別の物理を置いたからではなく、分布が軌道に沿った写像になっていないためです。根も違います（太陽高度 60° で、分離形は $`\phi_H = +2.971`$ V、$`\phi_m = -0.817`$ V、軌道に沿った写像は +2.654 V、−1.190 V）。

## 数値例と図

月面の既定の入力（ドリフトは法線成分）で、Type A の帯を `upstream_band_tolerance = 0.5` で受理した結果です。

| 太陽高度 | $`u`$ | $`\phi_H`$、$`\phi_m`$ [V] | 帯の幅 [mV]（$`\lvert \phi_m \rvert`$ に対する割合） | 近似式の幅 [mV] | 場の不足 [mV/m] | 境界の電場 $`E_H`$ [V/m] |
| ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| 90° | 0.228 | +3.222、−1.088 | 76.8（7.1%） | 71.5 | 1.22 | 1.795 |
| 75° | 0.220 | +3.083、−1.113 | 66.9（6.0%） | 62.8 | 1.05 | 1.748 |
| 60° | 0.197 | +2.654、−1.190 | 42.0（3.5%） | 40.2 | 0.63 | 1.602 |
| 45° | 0.161 | +1.894、−1.329 | 15.3（1.1%） | 15.0 | 0.21 | 1.348 |
| 30° | 0.114 | +0.686、−1.550 | 1.56（0.10%） | 1.56 | 0.018 | 0.953 |
| 20° | 0.078 | −0.544、−1.778 | 0.05（0.003%） | 0.05 | 0.0005 | 0.566 |

- 帯の幅は太陽高度が下がると急に狭くなります。20° より低い太陽高度では 0.05 mV 未満で、接続条件の数値的な残差と同じ程度になるので、値としては意味を持ちません（10° の Type C では 10⁻⁶ mV 程度）。20° の場の不足（0.0005 mV/m）も同じ理由で目安です。
- 場の不足は最大でも 1.2 mV/m で、境界の電場（0.6〜1.8 V/m）の 10⁻³ 以下です。太陽風の運動電場の目安 2 mV/m より小さく、表の 6 つの太陽高度はどれも `upstream_field_floor_v_m = 2e-3` で受理され、同じ根が返ります。
- 太陽高度 60° の根は、受理の設定を変えても同じです。`upstream_band_tolerance = 0.5`、`upstream_field_floor_v_m = 2e-3`、両方（0.05 と 2e-3）のどれでも $`\phi_H = +2.6544`$ V、$`\phi_m = -1.1897`$ V が返ります。`upstream_band_tolerance = 0.03`（帯は 3.5%）や `upstream_field_floor_v_m = 5e-4`（不足は 0.63 mV/m）では棄却されます。

![月面の既定の入力で太陽高度 60 度の Type A について、上流のすぐ内側の電荷密度と電場の 2 乗を示す。左は電荷密度を深さで割った量で、ドリフトのある軌道に沿った写像は深さの対数に比例して下がり、深さ 24.4 ミリボルトより浅い側で負になる。無ドリフトと分離形は一定値に近づく。右は上流から積分した電場の 2 乗で、ドリフトのある軌道に沿った写像は深さ 42.0 ミリボルトまで負である。](../../figures/model_zhao_upstream_band.png)

> 左：横軸は上流からの深さ $`h = -\phi/T_e`$（対数）、縦軸は $`\rho/(e h)`$ です。ドリフトのある軌道に沿った写像（赤）は、点線の $`c - A\ln(1/h)`$（$`A = 0.848`$ cm⁻³、$`c = 5.26`$ cm⁻³）に沿って下がり、深さ 24.4 mV で符号を変えます。無ドリフト（黒）と分離形（青の破線）は上流へ向かって一定値（約 4.5 cm⁻³）に近づき、対数項がありません。右：上流の 0 V から積分した $`E^2`$ で、赤は深さ 42.0 mV まで負（最小は −(0.63 mV/m)²）、黒と青は正のままです。3 本の線は別々の根（凡例の $`\phi_H`$、$`\phi_m`$）での値です。図の作り方は [図と計算例](../../examples.md#モデルの頁の図) にあります。

![月面の既定の入力でドリフトのある Type A について、太陽高度に対する上流の帯の幅と場の不足を示す。帯の幅は太陽高度 20 度の 0.05 ミリボルトから 90 度の 76.8 ミリボルトまで増え、近似式とよく合う。場の不足は 90 度で 1.2 ミリボルト毎メートルで、境界の電場より 3 桁小さい。](../../figures/model_zhao_band_elevation.png)

> 左：ソルバーが返す帯の幅（赤）と近似式 $`T_e\,e^{1/2 - c/A}`$（破線）です。$`c`$ は各根の $`\rho/(e h)`$ から対数項を引いて求めています。右：帯の中の場の不足（赤）と境界の電場 $`E_H`$（黒）で、単位は mV/m です。場の不足は 25° 以上だけを示しています（それより低い太陽高度では接続条件の残差と区別しにくくなります）。

```python
from sheath_model import SearchFailure, SearchOptions, SheathSolver, ZhaoParams

params = ZhaoParams()  # 太陽高度 60 度、ドリフトは法線成分
try:
    SheathSolver().solve_equilibrium(params, branch="A")
except SearchFailure as exc:
    print(exc)
# finite search found no admissible root: A: reflected drifting electrons have no neutral semi-infinite profile

for options in (SearchOptions(upstream_band_tolerance=0.5), SearchOptions(upstream_field_floor_v_m=2e-3)):
    solver = SheathSolver(search=options)
    profile = solver.solve_profile(params, branch="A")
    root = profile.equilibrium
    print(f"{root.surface_potential_v:+.4f} V, {root.minimum_potential_v:+.4f} V, "
          f"band {1e3 * root.upstream_negative_band_v:.1f} mV, "
          f"deficit {1e3 * root.upstream_field_deficit_v_m:.2f} mV/m, "
          f"profile ends at {1e3 * profile.potential_v[-1]:.1f} mV")
# +2.6544 V, -1.1897 V, band 42.0 mV, deficit 0.63 mV/m, profile ends at -99.4 mV
# +2.6544 V, -1.1897 V, band 42.0 mV, deficit 0.63 mV/m, profile ends at -99.4 mV
```

## API との対応

| 内容 | Python | Fortran |
| --- | --- | --- |
| 無ドリフトの指定 | [`ZhaoParams(electron_drift_mode="zero")`](../../python-api.md#zhaoparams)、[`FixedEntryParams(electron_drift_mps=0.0)`](../../python-api.md#fixedentryparams) | [`zhao_equilibrium_input%electron_drift_mode = 'zero'`](../../fortran-api.md#j0-の入力)、[`plasma_input%electron_drift_mps = 0`](../../fortran-api.md#物理入力) |
| 帯の受理 | [`SearchOptions`](../../python-api.md#sheathsolver) の `upstream_band_tolerance`、`upstream_field_floor_v_m`（$`J_z = 0`$） | [`sheath_search_options`](../../fortran-api.md#sheath_solver) の同名の成分（$`J_z = 0`$ と $`E_H`$ 指定） |
| 帯の幅、場の不足 | [`EquilibriumResult`](../../python-api.md#結果) の `upstream_negative_band_v`、`upstream_field_deficit_v_m` | [`sheath_equilibrium_result`](../../fortran-api.md#j0-の結果)、[`prescribed_field_result`](../../fortran-api.md#e_h-指定の結果) の同名の成分 |
| プロファイルの余白 | `ProfileOptions.upstream_band_margin` | `sheath_profile_options` の `upstream_band_margin` |
| 分離形 | `ZhaoParams(electron_distribution="separable")` | `zhao_equilibrium_input%electron_distribution = 'separable'` |

## 関連する頁

- [背景電子](background-electrons.md#背景電子)：反射集団の密度と、分離形との違い
- [物理解の判定条件](admissibility.md#物理解の判定)：$`E^2 \ge 0`$ の判定と、この条件の位置づけ
- [仮定と解釈](../../interpretation.md#zhao-の読み方)：ドリフトのある条件で 2 つのモデルを比べるときの注意
- [固定入射モデル](../fixed/index.md#fixed-reservoir)：ドリフトがあっても Type A を返すモデル
- [数値解法と検証](../../numerics.md#検証)：上流の帯の受理の検査と独立検証の記録
