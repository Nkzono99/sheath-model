# 図と計算例

このページでは、ドキュメント全体で使う模式図の一覧、物理モデルの各頁の図（横流れモデルを含む）、Zhao モデルの代表プロファイルと解の Type マップ、遠方固定モデル（外側領域付き）の枝ごとの電位と型マップ、横流れモデルの型マップ、放出電流と電子温度で型を比べる対話図の読み方・再生成手順、および Fortran / Python の全実行例をまとめます。

---

<a id="概念図"></a>
<a id="模式図"></a>

## 1. 模式図の一覧

| 図 | 内容・対応する解説 |
| --- | --- |
| [横流れモデルの構成](figures/steady_connection_schematic.png) | 横流れと磁力線の面で見た内層と外側（日照面の風上の端から扇形に広がる）と、磁力線に沿った Type A の電位、壁・谷・端の電位を決める条件 → [横流れモデル](model/steady/index.md#steady-connection) |
| [境界と粒子集団](figures/sheath_overview.png) | Type A の入射・反射・放出・脱出の軌道構成 → [物理モデル：Zhao モデル](model/zhao/index.md#zhao-モデル) |
| [遠方固定モデルの電位](figures/fixed_reservoir_schematic.png) | 有限箱、外側領域付きの A と `B_out` で電位の谷が現れる位置の比較 → [有限箱と外側領域](model/fixed/index.md#有限箱と外側領域) |
| [外側領域付きモデルの枝ごとの電位](figures/presheath_branches.png) | `solve_presheath` の 7 つの零電流解（`A` の 3 形、`B_out` の 2 種の端、`B_nw`、`C`）と、同じ条件を距離に比例する置換で解いた解 → [枝](model/fixed/branches.md#presheath-branches)、条件は [第 3 節](#presheath-maps) |
| [数を保存する置換](figures/presheath_conserving.png) | 遠方で電流を持たない 4 つの入力（`A`、`C`、fold 端の `B_out`、`B_nw`）の外側の電位、外側の電流、時間に比例する率の割合と置換先の倍率を、距離に比例する置換と比べた図 → [数を保存する置換](model/fixed/replacement.md#数を保存する置換)、条件は [第 3 節](#presheath-conserving) |
| [外側領域での電子の置き換え](figures/presheath_replacement.png)（[距離に比例する置換](figures/presheath_replacement_distance.png)） | 遠方固定モデル `A` の外側領域で、距離 $`\tau`$ ごとの法線速度分布と置換先の分布。滞在時間に比例する置換と距離に比例する置換の 2 枚 → [外側領域付きモデル](model/fixed/presheath.md#presheath-replacement) |
| [計算領域と外部シースの結合](figures/matching_plane_coupling.png) | matching plane を境にした領域分担と観測窓ごとの弱連成ループ → [シミュレータとの結合](coupling.md#構成) |
| [接合面の候補選択](figures/matching_selection_schematic.png) | 電場・電流残差による目標決定と、緩和・上限付きでの同 Type 候補選択 → [電場と電流を合わせる候補選択](coupling.md#combined-matching) |
| [二つのモデルの未知数](figures/interpretation_model_families.png) | Type A の電位で、背景電子の規格化と準中性域の電位のどちらを解くかを比較 → [仮定と解釈 第 3 節](interpretation.md#式と未知数) |
| [谷底の R と分岐](figures/interpretation_branch_ratio.png) | 仮の中性谷底で比べる分布値と、準中性域ができる側 → [仮定と解釈 第 6 節](interpretation.md#分岐の量) |
| [有限箱の三つの電位プロファイル](figures/interpretation_finite_column.png) | 壁のシース、平らな準中性域、上端付近の非中性層と谷の位置 → [仮定と解釈 第 7 節](interpretation.md#上の閉じ方) |
| [数を保存する置換の率と倍率](figures/interpretation_conserving_replacement.png) | 外側領域の一つの高さでの電子の出入りと、電位が負・正の準中性域の端での法線速度分布（置換先との差に 2 つの率がどう働くか） → [数を保存する置換](model/fixed/replacement.md#数を保存する置換) |
| [月の昼側につながった磁束管](figures/interpretation_lunar_connection.png) | 表面由来の電子がいる領域と、電位差を担う層の候補 → [仮定と解釈 第 9 節](interpretation.md#現実との対応) |

粒子集団と領域結合の 2 枚は本文の仕様と照合した概念図です。遠方固定モデルと候補選択の 2 枚は、Matplotlib を導入した環境で次を実行すると再生成できます（[examples/plot_schematics.py](../examples/plot_schematics.py)）。

```bash
python examples/plot_schematics.py
```

横流れモデルの構成の模式図は、Matplotlib と日本語フォントを使い、次のコマンドで再生成できます（[examples/plot_model_steady.py](../examples/plot_model_steady.py)）。

```bash
python examples/plot_model_steady.py --only schematic
```

「仮定と解釈」の四つの模式図と数を保存する置換の模式図は、Matplotlib と日本語フォント（BIZ UDPGothic、Noto Sans JP、Yu Gothic などのいずれか）を使い、次のコマンドで再生成できます（[examples/plot_interpretation.py](../examples/plot_interpretation.py)）。

```bash
python examples/plot_interpretation.py
```

外側領域での電子の置き換えの図と枝ごとの電位の図（[第 3 節](#presheath-maps)）は模式図ではなく、計算した解から描いています。置き換えの図は `solve_presheath` で解いた `A` 解（太陽高度 60°、$`n = 8.7`$ cm⁻³、$`T_e = 12`$ eV、電子ドリフト 1000 km/s、温かいイオン $`T_i = 12`$ eV・圧力係数 3、光電子 $`n_{\mathrm{pe,ref}}\sin\alpha = 64 \sin 60^\circ`$ cm⁻³・2.2 eV）を、滞在時間に比例する置換（`presheath_replacement.png`）と距離に比例する置換（`presheath_replacement_distance.png`）の両方で解いて描いています。谷が 0 V 以下なので、シースは両則で同じです。次を実行すると解き直して 2 枚の図と外側領域の電位データ（[presheath_replacement.json](figures/data/presheath_replacement.json)。`outer` の下に置換則ごとの `tau` と `potential_v`）を書き出します。`--reuse` を付けると保存済みの JSON から図だけを描き直します。図の文字には日本語フォント（BIZ UDPGothic、Noto Sans JP、Yu Gothic などのいずれか）が必要です。

```bash
python examples/plot_replacement.py
```

---

## 2. Zhao モデルの代表計算例

以下のプロファイル図と Type マップは、共通の太陽風・光電子パラメータで計算しています。

### 共通の計算条件

| 量 | 値・定義 |
| --- | --- |
| 上流イオン密度 $`n_{i\infty}`$ | 8.7 cm⁻³（8.7 × 10⁶ m⁻³） |
| 背景電子温度 $`T_e`$ | 12 eV |
| 光電子温度 $`T_{\mathrm{pe}}`$ | 2.2 eV |
| イオン種・温度 | 陽子、冷たいイオン（$`T_i = 0`$） |
| 全太陽風速 $`v_{\mathrm{sw}}`$ | 468 km/s |
| 法線イオン速度 $`u_{i\infty}`$ | $`v_{\mathrm{sw}}\sin\alpha`$（$`\alpha`$ は太陽高度） |
| 背景電子ドリフト $`v_d`$ | 0（無ドリフト：`electron_drift_mode = 'zero'`） |
| 光電子源規格化密度 $`N_{\mathrm{pe},0}`$ | $`n_{\mathrm{pe,ref}}\sin\alpha`$ |
| 座標・電位基準 | 上流 0 V、$`+z`$ は境界から上流向き、$`E_z = -d\phi/dz`$ |

> [!NOTE]
> 背景電子の規格化 $`N_e`$ は $`J_z = 0`$ と $`E_H`$ 指定の両方で未知数として解いています。また電子ドリフトを正にすると厳密な半無限境界で Type A / C が成立しなくなるため（[物理モデル](model/zhao/upstream-band.md#ドリフトのある-ac-と上流の帯)）、代表図では無ドリフトにしています。

---

<a id="profiles"></a>

### Type A / B / C のプロファイル

$`J_z = 0`$、$`n_{\mathrm{pe,ref}} = 64`$ cm⁻³ で太陽高度 $`\alpha`$ を変え、Type A / B / C をそれぞれ指定して解いた代表プロファイルです。

[![Type A は内部に電位の極小を持ち、Type B と C は表面から上流へ単調に変化する。上段が電位、下段が電場。](figures/sheath_profiles.png)](figures/sheath_profiles.pdf)

| Type | 太陽高度 $`\alpha`$ | 表面電位 $`\phi_H`$ | 最小電位 $`\phi_{\min}`$ | 極小高さ $`z_m`$ | 表面電場 $`E_H`$ |
| :---: | ---: | ---: | --- | ---: | ---: |
| **A** | 60° | 3.840 V | −0.332 V（内部） | 14.87 m | 1.624 V/m |
| **B** | 20° | 1.616 V | 0 V（上流） | — | 0.609 V/m |
| **C** | 10° | −4.238 V | −4.238 V（表面） | — | −0.328 V/m |

- Type A は負の表面電位 $`\phi_H < 0`$ も許しますが、上図は正の表面電位を持つ代表例です。
- 図は $`z = 0`$〜60 m を表示しています。計算自体は遠方打ち切り $`\lvert \phi \rvert \approx 2.2 \times 10^{-4}`$ V まで行っており、その先へ人工的な 0 V の線は付け足していません（全範囲は CSV で確認できます）。

| ファイル | 内容 |
| --- | --- |
| [PNG](figures/sheath_profiles.png) / [PDF](figures/sheath_profiles.pdf) | Type A / B / C の電位・電場比較図 |
| [profile_A.csv](figures/data/profile_A.csv) / [profile_B.csv](figures/data/profile_B.csv) / [profile_C.csv](figures/data/profile_C.csv) | 高さごとの電位・電場・電荷密度データ |
| [profile_metadata.csv](figures/data/profile_metadata.csv) | 各代表解の条件・極小点・電流・残差 |

---

<a id="maps"></a>

### 解の Type マップ

[![左は J=0、右は E_H 指定の Type マップ。単独の Type は A が青、B が橙、C が緑。複数 Type の共存も色で示す。](figures/sheath_type_maps.png)](figures/sheath_type_maps.pdf)

縦軸は光電子源の強さ $`r = n_{\mathrm{pe,ref}} / n_{i\infty}`$（対数軸）です。左右各パネルとも **257 × 129 点**（合計 66,306 点）を独立に探索した結果です。

| 項目 | 左パネル：J=0（零電流） | 右パネル：E_H 指定 |
| --- | --- | --- |
| 横軸 | 太陽高度 $`\alpha = 1^\circ`$〜89°（間隔 0.34375°） | 境界電場 $`E_H =`$ −2〜+2 V/m（間隔 0.015625 V/m） |
| 縦軸 | $`r = 0.5`$〜16（対数等間隔 129 点） | 同左 |
| 太陽高度 | 横軸で走査 | $`\alpha = 20^\circ`$ に固定 |
| 探索方法 | `solve_equilibrium` で A / B / C を個別指定 | `solve_prescribed_field_candidates` で全候補を取得 |
| 電流 $`J_z`$ | 0 を条件として課す | 応答として算出 |

#### 凡例と CSV の読み方

- **色の意味**：この有限探索で見つかった物理解の Type を示します。`A + B` などの複合色は複数 Type の共存を表し、動的安定性による選択は行っていません。左パネルの A / B / C マーカーは前節のプロファイル例の位置です。
- **薄灰色（`No root resolved`）**：採用解がなく、少なくとも 1 つの枝の数値探索が未解決だった点です（なお、試みた候補がすべて物理条件で棄却された点は濃灰色 `Candidates rejected` として描画する設計ですが、本データセットでは該当点が 0 点のため図の凡例には現れていません）。
- **色付きの点でも**：他の枝の探索が未解決のまま残っている場合があります。また、灰色領域を含め、有限個の初期値探索から解の不存在や全根網羅は結論できません。
- **独立探索と近隣解利用**：掲載マップは各格子点を独立に解いているため、低電場の浅い Type A や A / B 境界付近では初期値による検出差が残ります。連続掃引では [example/field_sweep.f90](../example/field_sweep.f90) のように前の解を `initial_guesses` に渡すと、独立探索で漏れる枝を回収できる場合があります。

| ファイル | 内容 |
| --- | --- |
| [equilibrium_map.csv](figures/data/equilibrium_map.csv) | $`J_z = 0`$ の格子データ |
| [field_map.csv](figures/data/field_map.csv) | $`E_H`$ 指定の格子データ |
| [summary.json](figures/data/summary.json) | 固定入力・代表解・カテゴリ別格子点数 |

CSV の `types_found`・`unresolved_types`・`rejected_types` はビット値 `A = 1, B = 2, C = 4` の和です（例：`types_found = 3` は `A + B`）。`candidate_count` は報告された候補数です。$`E_H`$ 側では採用候補がある格子点でも、枝ごとの `sheath_search_diagnostics` に基づく未解決・棄却ビットを保持しています。

---

<a id="図を再生成する"></a>

### 図とデータの再生成手順

リポジトリ直下で実行します（描画には `python -m pip install -e '.[plot]'` が必要です）。

#### 保存済み CSV から図だけを再描画する

```bash
python examples/plot_readme_figures.py
```

`docs/figures/` に PNG / PDF と `summary.json` を書き出します。出力先や入力 CSV の場所を変える場合は `--output build/readme-figures --data ...` を指定してください（[examples/plot_readme_figures.py](../examples/plot_readme_figures.py)）。

#### Fortran でデータから再計算して描画する

公開 API を呼ぶ [example/readme_data.f90](../example/readme_data.f90) を使います。以下は GNU Fortran + OpenMP（16 スレッド）で全 257 × 129 点を再計算する例です（共有計算ノードでは割り当てコア数と `OMP_NUM_THREADS` を揃えてください）。

```bash
mkdir -p docs/figures/data
OMP_NUM_THREADS=16 OMP_PROC_BIND=false \
  fpm run --example readme_data --compiler gfortran --profile release \
  --flag "-fopenmp" -- docs/figures/data 257 129
python examples/plot_readme_figures.py
```

引数の末尾に `equilibrium` または `field` を付けると、片方のマップだけを再計算できます（引数省略時の既定格子も `257 129` です）。

---

<a id="presheath-maps"></a>

## 3. 外側領域付きモデルの枝と型マップ

### 枝ごとの電位

[![外側領域付きモデルの 7 つの零電流解。左はシース、右は外側領域の電位。](figures/presheath_branches.png)](figures/presheath_branches.png)

| 例 | 条件 | 壁電位 | 準中性域の端 | 谷 | 距離に比例する置換（破線） |
| --- | --- | ---: | ---: | ---: | --- |
| `A`（谷も端も負） | 月面の既定・電子ドリフトあり・太陽高度 60° | +1.130 V | −1.912 V | −2.762 V | 壁・端・谷は同じ。外側は単調に 0 V へ |
| `A`（谷は負、端は正） | 月面の既定・ドリフトなし・30° | +1.596 V | +0.165 V | −0.790 V | 壁・端・谷は同じ。外側は単調に 0 V へ |
| `A`（谷も正） | 月面の既定・ドリフトなし・60° | +5.624 V | +2.275 V | +1.566 V | `A` は見つからず `B_nw`（壁 +5.113 V、端 +0.706 V） |
| fold 端の `B_out` | 一様な流れ・$`T_e`$ = 4 eV・36 µA/m² | +9.204 V | −0.143 V | −0.149 V | 壁は 0.1 µV 以内、端・谷は 0.1 mV 以内で同じ。外側は谷から単調に 0 V へ |
| 正則な端の `B_out` | 一様な流れ・$`T_e`$ = 2.75 eV・36 µA/m² | +9.857 V | +0.306 V | −0.014 V | `B_nw`（壁 +9.861 V、端 +0.330 V） |
| `B_nw` | 月面の既定・ドリフトなし・45°・$`T_e`$ = 3 eV | +6.768 V | +2.195 V | — | 壁 +6.943 V、端 +2.477 V |
| `C` | 一様な流れ・$`T_e`$ = 4 eV・0.3 µA/m² | −0.949 V | −0.338 V | 壁 | 壁・端は同じ。外側は単調に 0 V へ |

- **月面の既定**：`ZhaoParams` の既定値（イオン密度 8.7 cm⁻³、$`T_e`$ = 12 eV、冷たいイオン 468 km/s × $`\sin\alpha`$、光電子 64 cm⁻³ × $`\sin\alpha`$・2.2 eV）。ドリフトありは電子ドリフト = イオンの法線速度。
- **一様な流れ**：密度 20 cm⁻³、電子ドリフトとイオン速度 400 km/s、イオン温度 10 eV、2.2 eV の半 Maxwell 放出（[仮定と解釈](interpretation.md#確認条件) の境目確認用の条件）。
- **実線と破線**：実線は既定の滞在時間に比例する置換、破線は同じ入力を距離に比例する置換で解いた解です（[置換則](model/fixed/replacement.md#置換則)）。同じ枝が見つからない場合は、`branch` を省略して決まった順に試した最初の枝を描いています。

次を実行すると 7 例を 2 つの置換則で解き直し（7 並列で約 4 分。距離に比例する置換で谷が正の `A` を試して棄却する分が長い）、図と電位データ（[presheath_branches.json](figures/data/presheath_branches.json)。`distance` の下に距離に比例する置換の解）を書き出します。`--reuse` を付けると保存済みの JSON から図だけを描き直します。図の文字には日本語フォントが必要です。

```bash
python examples/plot_presheath_branches.py --workers 7
```

<a id="presheath-conserving"></a>

### 数を保存する置換

[![遠方で電流を持たない 4 つの入力を、距離に比例する置換と数を保存する置換で解いた外側領域。上段は電位、中段は電流、下段は時間に比例する率の割合と置換先の倍率。](figures/presheath_conserving.png)](figures/presheath_conserving.png)

4 例とも電子のドリフトをイオンの速度に等しく置いた、遠方で電流を持たない入力です（条件の名前は上の「月面の既定」「一様な流れ」）。`nodes`、`order`、`far_tau` は既定値です。

| 例 | 条件 | 距離に比例：外側の電流の最大 | 数を保存：外側の電流の最大 | 係数 $`\beta`$ [$`\mathrm{V}^{-1/2}`$] | 割合 $`a`$ の最大 | 倍率 $`\gamma`$ | $`\tau = 1`$ の電位（距離に比例 → 数を保存） |
| --- | --- | ---: | ---: | ---: | ---: | :---: | --- |
| `A`（谷も端も負） | 月面の既定・太陽高度 60° | 1.14% | 2 × 10⁻¹² | 0.0449 | 5.8% | 1.0000〜1.0009 | −0.677 V → −0.587 V |
| `C` | 一様な流れ・$`T_e`$ = 4 eV・0.3 µA/m² | 0.58% | 9 × 10⁻¹² | 0.1439 | 7.7% | 1.0000〜1.0007 | −0.174 V → −0.132 V |
| fold 端の `B_out` | 一様な流れ・$`T_e`$ = 4 eV・36 µA/m² | 0.21% | 1 × 10⁻¹¹ | 0.1439 | 5.3% | 0.9995〜1.0001 | −0.093 V → −0.075 V |
| `B_nw` | 一様な流れ・$`T_e`$ = 2.75 eV・36 µA/m² | 0.36% | 2 × 10⁻¹¹ | 0.2228 | 0 | 0.9687〜1.0000 | +0.083 V → +0.103 V |

電流はイオン電流との比です。`A` と `C` の壁・谷・端の電位は 2 つの置換則で同じで、fold 端の `B_out` は端と谷が 4 µV、`B_nw` は壁が 0.33 mV、端が 0.04 mV 違います。`B_nw` では外側の電位が正なので割合 $`a`$ は 0 で、係数 $`\beta`$ は使われません。

次を実行すると 4 例を 2 つの置換則で解き直し（2 並列で約 2 分）、図とデータ（[presheath_conserving.json](figures/data/presheath_conserving.json)）を書き出します。`--reuse` を付けると保存済みの JSON から図だけを描き直します。図の文字には日本語フォントが必要です。

```bash
python examples/plot_conserving_replacement.py --workers 2
```

### 型マップ

[![外側領域付きモデル（滞在時間に比例する置換）の型マップ。左列は電子ドリフトなし、右列はドリフトあり。上から太陽高度と放出の強さ、太陽高度と電子温度、放出の強さと電子温度の格子。](figures/presheath_type_maps.png)](figures/presheath_type_maps.png)

既定の滞在時間に比例する置換で解いた型マップです。月面の既定の入力を基準に、太陽高度 $`\alpha`$（10〜90°、17 点）、放出の強さ $`r = n_{\mathrm{pe,ref}}/n_i`$（0.5〜16、16 点）、電子温度 $`T_e`$（2〜32 eV、17 点）の 2 つずつを動かした 6 枚の地図です。各格子点で `classify_branch` と `C`・`A`・`B_out`・`B_nw` を、枝ごとに初期値なしで独立に解いています（合計 1666 点 × 5）。

- **色**：見つかった解の枝です。`A` は谷が 0 V 以下か正か、`B_out` は端が fold か正則かで色を分けています。複数の枝が解けた点は共存の色、どの枝も解けなかった点は灰色で、全枝が物理条件で棄却された点（濃い灰色）と収束しない枝が残った点（薄い灰色）を分けています。破線は分岐判定の $`R = 1`$ です。
- **ドリフトあり（右列）**：ほぼ全域が `C`・`A`・`B_out` のどれか 1 つで埋まり、`A` と fold 端の `B_out` の境は $`R = 1`$ の線と格子の精度で一致します。低温側は正則な端の `B_out` です。
- **ドリフトなし（左列）**：太陽高度が高い側の `A` は谷が正です。$`T_e \lesssim 5`$ eV では `B_nw` になり、放出が弱い側にはどの枝も見つからない広い範囲があります（[仮定と解釈 10.1 節](interpretation.md#未解決)）。
- 有限個の格子点を独立に解いた結果で、灰色の点で解が存在しないことは示していません。

同じ格子を距離に比例する置換で解くと、次のようになります（[置換則](model/fixed/replacement.md#置換則)）。

[![外側領域付きモデル（距離に比例する置換）の型マップ。並びは滞在時間に比例する置換の型マップと同じ。](figures/presheath_type_maps_distance.png)](figures/presheath_type_maps_distance.png)

- **ドリフトあり（右列）**：`C`・`A`・fold 端の `B_out` の範囲はほぼ同じで、正則な端の `B_out` の範囲（低温側）が `B_nw` になります。
- **ドリフトなし（左列）**：谷が正の `A` の範囲の大部分が `B_nw` になります。谷が正の `A` が見つかるのは $`T_e`$ = 3.4〜9.5 eV の 36 点だけで、どれも `B_nw` と共存します。滞在時間比例で収束しない枝が残った境目の点のうち 52 点は `B_nw` で埋まり、逆に谷が正の `A` だった 40 点は収束しない枝が残ります。谷が 0 V 以下で端が正の `A` のうち 10 点（外側の山が大きい点）は、外側の中性根が途中で消えて解がありません。
- 両方の地図で、どの枝も見つからない点は 246 点（滞在時間比例）と 235 点（距離比例）です。

| ファイル | 内容 |
| --- | --- |
| [presheath_type_maps.csv](figures/data/presheath_type_maps.csv)、[presheath_type_maps_distance.csv](figures/data/presheath_type_maps_distance.csv) | 滞在時間比例と距離比例の型マップのデータ。格子点ごとの地図の名前（`family`）・座標（`x`, `y`）、分岐判定の `outcome` と `ratio`、枝ごとの状態（`C`, `A`, `B_out`, `B_nw`：0 が解あり、2 が物理条件で棄却、3 が収束しない）、`A` の谷の電位 `a_minimum_v`、`B_out` が fold 端か（`b_out_fold`） |

再計算には Fortran の実行例 [presheath_point](../example/presheath_point.f90) を使います。[examples/presheath_type_maps.py](../examples/presheath_type_maps.py) が release ビルドで作り、格子点と枝ごとに並列に走らせて CSV と図を書き出します。計算ノードの 56 並列で約 33 分（滞在時間比例）と約 23 分（距離比例）かかりました（1 回の求解の上限は `--timeout` 秒、既定 400）。`--replacement distance` で距離比例の型マップ（`presheath_type_maps_distance.*`）を書き出します。`--reuse` を付けると保存済みの CSV から図だけを描き直します。

```bash
python examples/presheath_type_maps.py --workers 8
python examples/presheath_type_maps.py --workers 8 --replacement distance
```

1 点だけ解くときは、次のように実行例を直接呼びます（引数はイオン密度 [m⁻³]、$`T_e`$ [eV]、電子ドリフト [m/s]、イオン速度 [m/s]、$`T_i`$ [eV]、放出の密度 [m⁻³]、放出の温度 [eV]、枝または `R`、省略可能な置換則 `time`（既定）、`distance`、`conserving`）。`conserving` は電子ドリフトをイオン速度に等しく置いた、遠方で電流を持たない入力で解けます。

```bash
fpm run --example presheath_point --profile release -- 8.7e6 12 405300 405300 0 55.4e6 2.2 auto
fpm run --example presheath_point --profile release -- 8.7e6 12 405300 405300 0 55.4e6 2.2 auto distance
fpm run --example presheath_point --profile release -- 8.7e6 12 405300 405300 0 55.4e6 2.2 auto conserving
```

---

<a id="steady-maps"></a>

## 4. 横流れモデルの型マップ

[![横流れモデルの型マップ。左列は非線形の端の条件、右列は線形の端の条件。上から太陽高度と放出の強さ、太陽高度と電子温度、放出の強さと電子温度の格子。](figures/steady_type_maps.png)](figures/steady_type_maps.png)

横流れモデルの内層（`solve_crossflow_layer`）が返す形を、[外側領域付きモデルの型マップ](#presheath-maps) と同じ格子で調べた地図です。太陽高度 $`\alpha`$（10〜90°、17 点）、放出の強さ $`r`$（0.5〜16、16 点）、風の電子温度 $`T_e`$（2〜32 eV、17 点）の 2 つずつを動かし、残りは $`T_e = 12`$ eV、$`r = 7.36`$、$`\alpha = 45^\circ`$ に固定しています（合計 833 点）。入力は $`n_i = 8.7`$ cm⁻³、468 km/s の太陽風の法線成分 $`\sin\alpha`$ で入る冷たいイオン、2.2 eV の放出（密度 $`r\,n_i \sin\alpha`$）です。横流れモデルは遠方で電流を持たない風を要るので、電子の法線ドリフトはイオンと同じ速さにしています（外側領域付きモデルの型マップの右列と同じ入力）。

- **列**：左が非線形の端の条件（`solve_crossflow_layer` と結合の `'crossflow'` の既定）、右が線形の端の条件（`solve_crossflow_sphere` / `solve_crossflow_disk` の既定と `'crossflow_linear'`）です。
- **色**：返った解の形です。Type B のうち、境界の層を返した点（戻ってきた放出電子なし）は薄い色です。灰色は解が返らなかった点です。
- **×**：内層は返ったが、その上の非線形の外側（`solve_crossflow_exterior`）が返らなかった点です。

| | 非線形の条件 | 線形の条件 |
| --- | --- | --- |
| A | 489 | 492 |
| B（うち境界の層） | 106（18） | — |
| C | 201 | 197 |
| 解が返らない | 37 | 144 |

- **形の境**：A と C の境は 2 つの条件でほぼ同じです。B は非線形の条件だけにあり、線形の条件はその範囲の全体で解を返しません。境の読み方は [形の判定](model/steady/inner-layer.md#steady-type-map) にあります。
- **解が返らない範囲**（非線形）：$`T_e \le 2.4`$ eV で太陽高度が高い側（$`T_e = 2.4`$ eV で 60° 以上、2 eV で 40° 以上）と、下段の $`T_e = 2`$ eV の $`r \ge 0.8`$、C と B が接する $`r = 0.8`$〜1.3・$`T_e = 2.4`$〜3.4 eV の 5 点です。
- **非線形の外側が返らない点**：内層が返った 796 点のうち 37 点です。太陽高度 25° 以下の C、太陽高度 30° 以下で $`T_e \ge 27`$ eV の A、$`\alpha = 45^\circ`$ で $`T_e \ge 23`$ eV の A との境に接する C、$`T_e \le 2.8`$ eV・$`r \le 0.8`$ の C です。返った 759 点の準中性の残差は $`4.9 \times 10^{-3}`$ 以下です（受理の閾値は $`5 \times 10^{-3}`$）。
- **イオンの仮定**：イオン密度を一定とみなす仮定の指標 `ion_density_change` が 0.1 を超えるのは 21 点で、どれも太陽高度 20° 以下（イオンの法線速度が遅い側）です。最大は 0.28（$`\alpha = 10^\circ`$、$`T_e = 32`$ eV の C）です。
- **外側領域付きモデルとの比較**：同じ格子・同じ入力の外側領域付きモデル（滞在時間比例の置換、ドリフトあり）と比べると、両方に解のある 791 点のうち 785 点で形が同じです（横流れモデルの B と外側領域付きモデルの `B_out` を同じ形とみなした場合）。違う 6 点は形の境に接する点です。非線形の条件で解が返らない 37 点のうち 31 点では、外側領域付きモデルが `B_out` を返します。電位の値の違いは [外側領域付きモデルとの数値の差](model/steady/index.md#steady-vs-presheath) にあります。
- 有限個の格子点で、受理された最初の解を記録したものです。灰色の点で解が存在しないことは示していません。

| ファイル | 内容 |
| --- | --- |
| [steady_type_maps.csv](figures/data/steady_type_maps.csv) | 格子点ごとの地図の名前（`family`）・座標（`x`, `y`）。非線形の条件の形（`nonlinear`）、戻ってきた放出電子があるか（`returned`）、壁・最低・端の電位（`wall_v`, `minimum_v`, `edge_v`）、`ion_density_change`、解が返らないときのメッセージ（`nonlinear_error`）。非線形の外側が返ったか（`exterior`：1 が返った、0 が返らない）、その誤差の指標（`density_error`, `pressure_error_v`）と最低電位（`exterior_minimum_v`）、メッセージ（`exterior_error`）。線形の条件の形と電位（`linear`, `linear_wall_v`, `linear_minimum_v`, `linear_edge_v`）、メッセージ（`linear_error`） |

[examples/steady_type_maps.py](../examples/steady_type_maps.py) が Python API から Fortran の解法を呼び、格子点ごとの結果を CSV と図に書き出します。`--reuse` を付けると保存済みの CSV から図だけを描き直します。図の文字には日本語フォント（BIZ UDPGothic、Noto Sans JP などのいずれか）が必要です。

```bash
python examples/steady_type_maps.py --workers 8
python examples/steady_type_maps.py --reuse
```

---

<a id="type-explorer"></a>

## 5. 放出電流と電子温度で型を見る

放出電流 $`J`$ と背景電子の温度 $`T_e`$ を変えると、解の型と表面から遠方までの電位がどう変わるかを、遠方固定モデル（外側領域付き）と Zhao モデルで比べます。サイト版では地図のクリックかスライダーで点を選べます。

### 計算条件

| 量 | 値 |
| --- | --- |
| 上流の密度 | 20 cm⁻³（イオン・電子とも） |
| イオン | 陽子、法線入射 400 km/s、等温の圧力 $`T_i = 10`$ eV（圧力係数 1） |
| 背景電子 | 単一の Maxwell 分布、$`T_e = 1`$〜100 eV の 34 点。壁向きのドリフトは遠方固定モデルで 400 km/s、Zhao モデルで 0（正のドリフトでは A・C が成り立たないため。[物理モデル](model/zhao/upstream-band.md#ドリフトのある-ac-と上流の帯)） |
| 放出電子 | 半 Maxwell 源、2.2 eV、$`J = 0.1`$〜100 µA/m² |
| 高さの換算（遠方固定モデル） | 既定の滞在時間に比例する置換で解き、外側領域の距離 $`\tau`$ に置換長 $`\ell = v_{\mathrm{ref}} t_{\mathrm{conv}}`$ を掛ける。入れ替わる時間 $`t_{\mathrm{conv}}`$ は月半径 ÷ 400 km/s ≈ 4.3 s、$`v_{\mathrm{ref}} = \sqrt{2eT_e/m_e}`$ なので、$`\ell`$ は $`T_e`$ とともに伸びる（12 eV で約 8900 km）。外側の部分は図を並べるための目安で、高度の分布ではない（[置換則](model/fixed/replacement.md#置換則)） |

半 Maxwell 源では、どの密度も放出電流 $`J`$ と壁電位 $`W`$ の組み合わせ $`J e^{-W/T_{\mathrm{em}}}`$ だけで決まります。そのため A・B の解は $`J = 100`$ µA/m² で一度解けば、小さい電流の解は同じ電位曲線を、壁を $`T_{\mathrm{em}} \ln(100\,\mu\mathrm{A\,m^{-2}}/J)`$ だけ下げた位置で切ったものになります。壁が谷底（B では準中性域の端）まで下がると、その型は終わります。C の解は電流ごとに解いており、対話図は最も近い計算点の解を表示します。

### 遠方固定モデル（外側領域付き）

<div class="sm-widget" data-widget="type-explorer" data-model="fixed"></div>

- A と B の境は放出電流によらず、電子温度だけで決まります。計算点では 4.75 eV 以上が A、3.5〜4.5 eV が fold 端の `B_out`、1.5〜3.25 eV が正則な端の `B_out`（外側に 0 V の数〜数十 mV 下の浅い谷）で、A と `B_out` の境は谷底の位相空間密度比 $`R = 1`$ となる 4.64 eV です。$`R`$ が放出電流によらないこと（[物理モデル 3.1 節](model/fixed/index.md#fixed-reservoir)）と同じ理由です。
- A・B の中では、放出電流は月面の電位を動かすだけで、準中性域と谷は変わりません（灰色の線）。4.5 µA/m² では 14 eV 以上で月面が負になります。
- 電流を下げて壁が谷底（B では準中性域の端）まで下がると C に替わります。その電流は 1.5 eV の 0.43 µA/m² から 100 eV の 2.7 µA/m² へ上がります。
- 2.5〜3.25 eV では、C の解が見つかる電流と `B_out` の縁の間に、どちらの解も見つからない帯が残ります。この間の電流では、C の外側の電位が途中で下がって棄却されるか（ドリフトのある遠方分布では、負のまま下がる解と 0 V を越えた後に 0 V より下がる解を扱わないため。[受理の条件](model/fixed/branches.md#presheath-branches)）、負の電位の準中性域の端がなくなります。1.5〜2 eV では C が見つからず、1 eV ではどの型も見つかりませんでした。

### Zhao モデル

<div class="sm-widget" data-widget="type-explorer" data-model="zhao"></div>

- 8 eV 以上では、A と B が広い電流範囲で共存します。背景電子の規格化 $`N_e`$ を未知数にする Zhao モデルでは、同じ入力に複数の解が立ちます（[解の Type マップ](#maps) と同じ傾向）。遠方固定モデルが各点で一つの型を返すのと対照的です。
- C は小さい電流の側にあり、その上端は A の縁（壁が谷底まで下がる電流）に一致します。A の谷が壁に届く極限が C の $`E_H = 0`$ 端点になるためです。B の縁から A の縁までの間では、B と C が共存します。
- 7 eV 以下では A も B も見つからず、小さい電流の C だけが残ります（1〜1.5 eV では C も見つかりません）。

### データの再生成

```bash
python examples/branch_explorer_data.py --workers 8
```

[examples/branch_explorer_data.py](../examples/branch_explorer_data.py) が両モデルを解き、[explorer_fixed.json](figures/data/explorer_fixed.json) と [explorer_zhao.json](figures/data/explorer_zhao.json) を書き出します（遠方固定モデルは計算ノードの 56 並列で約 6 分、Zhao モデルは手元の PC の 5 並列で約 50 分）。`--model fixed` か `--model zhao` で片方だけ、`--temps 4,10` で一部の温度だけを解けます。

---

<a id="モデルの頁の図"></a>

## 6. 物理モデルの頁の図

[物理モデル](model/index.md) の各頁に置いた図です。模式図と断っていないものは、ライブラリで計算した値か、頁に書いた式から描いています。

<a id="steady-figures"></a>

希薄波モデルの構造と太陽高度の図は、月の太陽風（8.7 cm⁻³、12 eV、468 km/s、冷たいイオン）と 2.2 eV の光電子で計算したものです。

横流れモデルの図のうち、電位・軌道・端の分布・壁電流・密度の下限の計算では、太陽風 20 cm⁻³・400 km/s（イオン 10 eV）と 2.2 eV の放出を使います。内層と外側をつなぐ図と 3 つの形を比べる図は模式図です。内層の 3 つの形の図は、内層だけを `solve_crossflow_layer` で解いたものです（Type A・C は線形の端の条件、Type B は非線形の端の条件）。円板の重なりと磁力線の図では幾何だけを計算します。

| 図 | 内容 | 頁 | 作図 |
| --- | --- | --- | --- |
| [壁・端・遠方](figures/steady_overview.png) | Type A の電位と電子が端を横切る向きの模式図 | [物理モデル](model/index.md#steady-overview) | `plot_model_steady.py --only overview` |
| [横流れモデルの電位](figures/steady_structure.png) | 放出 36 µA/m²（Type A）と 0.4 µA/m²（Type C）の内層と、36 µA/m² の解を球（既定の天頂角 45° と 0°）と円板で壁から遠方まで描いた電位 | [横流れモデル](model/steady/index.md#steady-connection) | `plot_model_steady.py --only structure` |
| [内層の最低点](figures/steady_branches.png) | Type A・B・C の最低点と放出電子の折り返しの模式図 | [内層](model/steady/inner-layer.md#最低点と電子の折り返し) | `plot_model_steady.py --only branches` |
| [内層の 3 つの形](figures/steady_layer_types.png) | Type A（12 eV、36 µA/m²）、Type B（3 eV、36 µA/m²）、Type C（12 eV、0.4 µA/m²）の内層の電位と、電子（合計・風・放出）とイオンの密度。ホームの対話図（粒子の動きと、選んだ高さでの法線速度分布）はこの図と同じ解を使う。データは [steady_populations.json](figures/data/steady_populations.json) | [ホーム](../README.md) | `steady_populations_data.py`（数秒） |
| [内層の電子の軌道](figures/steady_orbits.png) | Type A の高さと法線速度の関係（風 12 eV、線形の端の条件） | [内層](model/steady/inner-layer.md#steady-edge) | `plot_model_steady.py --only orbits` |
| [端の電子分布](figures/steady_edge.png) | Type A の端での法線速度分布（壁へ向かう側、跳ね返った風、谷を越えた放出電子）と未擾乱の風 | [内層](model/steady/inner-layer.md#steady-edge) | `plot_model_steady.py --only edge` |
| [横流れに沿った電位](figures/steady_spread.png) | 風上の縁からの距離に経過時間を対応させた、面平均前の非線形の外側の電位（風 12 eV） | [外側](model/steady/exterior.md#steady-exterior-picture) | `plot_model_steady.py --only spread` |
| [円板の重なり](figures/steady_projection.png) | 横ずれが半径に等しいときの日照面と擾乱の重なり | [外側](model/steady/exterior.md#steady-projection) | `plot_model_steady.py --only projection` |
| [日照面の投影と外側の電位](figures/steady_exterior.png) | 1 つの前線（モード）が日照面の上に残る割合（球と円板）と、外側の電位が 0 V へ戻る様子 | [外側](model/steady/exterior.md#steady-projection) | `plot_model_steady.py --only exterior` |
| [非線形の外側の電位](figures/steady_similarity.png) | 端から風までの電位を高さ ÷ 経過時間の関数として、Type A・C の上（端から上がる）と Type B の上（いったん下がって戻る）で | [外側](model/steady/exterior.md#steady-nonlinear-exterior) | `plot_model_steady.py --only similarity` |
| [外側を固定したときの壁電流](figures/steady_wall.png) | 壁電位を変えたときの上端と谷の電位、壁の電流（風 12 eV、非線形の端の条件） | [壁電位を指定した解](model/steady/at-wall.md#steady-at-wall) | `plot_model_steady.py --only wall` |
| [遠方の電子密度の下限](figures/steady_bound.png) | 横流れのない定常平面での中性の検査 | [存在の検査と時間発展](model/steady/checks.md#steady-checks-family) | `plot_model_steady.py --only bound` |
| [磁力線と案内中心](figures/steady_geometry.png) | 同じ観測点から現在の磁力線と案内中心の軌道をたどった交点 | [斜め磁場と三次元の幾何](model/steady/geometry.md#磁力線と軌道) | `plot_model_steady.py --only geometry` |
| <a id="rarefaction-figures"></a>[希薄波モデルのシースと波](figures/rarefaction_structure.png) | 月の太陽風で、太陽高度 2°（光電子あり）と夜側 30°（放出なし）のシースの電位と、波の電位・密度・イオンの速さ | [希薄波モデル](model/rarefaction/index.md#rarefaction-picture) | `plot_model_rarefaction.py --only structure` |
| [夜側のシースと二次電子](figures/rarefaction_night.png) | Maxwell・κ 分布の壁と端の電位差、二次電子の放出数と脱出数 | [夜側の電子と空間電荷制限](model/rarefaction/night.md) |
| [太陽高度と壁電位](figures/rarefaction_elevation.png) | 夜側 60° から太陽高度 30° までの、希薄波モデルの単調解と横流れモデルの内層の壁電位。データは [rarefaction_elevation.csv](figures/data/rarefaction_elevation.csv) | [横流れモデルとの使い分け](model/rarefaction/index.md#rarefaction-day-night) | `plot_model_rarefaction.py --only elevation`（約 30 秒） |
| <a id="diurnal-figures"></a>[太陽高度ごとの電位と流束](figures/diurnal_elevation.png) | 月面の例で太陽高度を −90° から 90° まで変えたときの壁・谷・端の電位と、壁での流束。データは [diurnal_explorer.json](figures/data/diurnal_explorer.json)（`diurnal_explorer_data.py`、2 コアで約 3 分） | [太陽高度で変わるもの](model/diurnal.md#diurnal-elevation) | `plot_diurnal.py --only elevation` |
| [月の周りの電位の作り方](figures/diurnal_map.png) | 同じデータから、方向ごとの一次元の解を高さに直して月の周りに並べる 4 段階（16:9） | [月の周りの分布の作り方](model/diurnal.md#diurnal-map) | `plot_diurnal.py --only map` |
| [磁場の向きを固定した昼側](figures/diurnal_oblique.png) | 太陽風と 45° の IMF の下で、地点ごとの磁場の傾きが変える 2 つの量、壁の電位（平面の近似 2 通りと運動論）、外側を磁力線に沿って並べた地図（16:9）。データは [diurnal_oblique.json](figures/data/diurnal_oblique.json)（`diurnal_oblique_data.py`、2 コアで約 2 分）と [diurnal_oblique_kinetic.json](figures/data/diurnal_oblique_kinetic.json)（`diurnal_oblique_kinetic.py`、11 コアで約 40 分） | [磁場の向きを固定したときの昼側](model/diurnal.md#diurnal-oblique) | `plot_diurnal.py --only oblique` |
| <a id="field-line-figures"></a>[斜め IMF（45°）の月面周囲の環境](figures/field_line_oblique_45deg.png) | 太陽風と 45° の IMF の下で、磁力線移流モデル（`transition="poisson"`, `wall_coupled=True`）が解く幾何、全周 24 時の壁・谷・端の電位、2D 電位分布、非対称な後流イオン密度と運ばれる光電子雲（16:9） | [斜め IMF（45°）の月面周囲の環境](model/field-line.md#field-line-oblique) | `plot_field_line_oblique.py`（約 8 秒） |
| [粒子集団の密度](figures/model_zhao_populations.png) | 60°・無ドリフトの Type A の電位と、5 つの粒子集団の密度 | [Zhao モデル](model/zhao/index.md#zhao-モデル) | `plot_model_zhao.py --only populations` |
| [背景電子の法線速度分布](figures/model_zhao_electron_vdf.png) | ドリフトのある Type A の境界・極小・上流での分布（自由・反射、分離形） | [背景電子](model/zhao/background-electrons.md#背景電子) | `plot_model_zhao.py --only electron_vdf` |
| [背景電子の密度](figures/model_zhao_electron_density.png) | 電位に沿った自由・反射の密度（無ドリフトとドリフトあり、分離形） | [背景電子](model/zhao/background-electrons.md#背景電子) | `plot_model_zhao.py --only electron_density` |
| [イオンの密度比](figures/model_zhao_ions.png) | 密度比 $`r(\phi)`$（冷たい極限と温かい場合）、臨界電位、月面の既定での密度変化 | [イオン流体](model/zhao/ions.md#イオン) | `plot_model_zhao.py --only ions` |
| [放出電子の流束と密度](figures/model_zhao_emission.png) | $`g(K)`$ が障壁で戻りと脱出に分かれる様子、電位に沿った自由・捕捉の密度 | [放出電子](model/zhao/emission.md#放出電子) | `plot_model_zhao.py --only emission` |
| [電荷密度と $`E^2`$](figures/model_zhao_charge_field.png) | Type A（境界側・上流側）、B、C の電荷密度と $`E^2`$ を電位に対して | [電位の形](model/zhao/potential-types.md#電位の形type-abc) | `plot_model_zhao.py --only charge_field` |
| [閉じ方の式と根](figures/model_zhao_closures.png) | Type B / C の準中性の残差と根、Type A の 2 本の零線と根 | [閉じ方と未知数](model/zhao/closures.md#閉じ方と未知数) | `plot_model_zhao.py --only closures` |
| [受理する根と棄却する状態](figures/model_zhao_admissibility.png) | Type B の上流漸近、Type A の接続のずれ、ドリフトのある Type A の帯の $`E^2(\phi)`$ | [物理解の判定条件](model/zhao/admissibility.md#物理解の判定) | `plot_model_zhao.py --only admissibility` |
| [上流の帯](figures/model_zhao_upstream_band.png) | 上流のすぐ内側の電荷密度の対数項と $`E^2`$（帯 42.0 mV） | [ドリフトのある A/C と上流の帯](model/zhao/upstream-band.md#ドリフトのある-ac-と上流の帯) | `plot_model_zhao.py --only upstream_band` |
| [太陽高度と帯の幅](figures/model_zhao_band_elevation.png) | 太陽高度に対する帯の幅、場の不足、境界電場 | [ドリフトのある A/C と上流の帯](model/zhao/upstream-band.md#ドリフトのある-ac-と上流の帯) | `plot_model_zhao.py --only band_elevation` |
| [遠方の電子分布](figures/model_fixed_far_distributions.png) | 遠方の法線速度分布（Maxwell、ドリフト Maxwell、2 成分の和、$`\kappa`$）と壁向きの微分数流束 $`h(E)`$ | [入力と粒子集団](model/fixed/populations.md#fixed-populations) | `plot_model_fixed.py --only far_distributions` |
| [電子の分類](figures/model_fixed_orbit_classes.png) | 月面の既定・60°・高さ 60 m の有限箱の電位と、位相空間での電子の 4 集団 | [入力と粒子集団](model/fixed/populations.md#fixed-populations) | `plot_model_fixed.py --only orbit_classes` |
| [$`R`$ と中性谷底の深さ](figures/model_fixed_criterion_scan.png) | 一様な流れは $`T_e`$ に対して、月面の既定は太陽高度に対して、$`R`$ と $`d`$ | [局所的な分岐判定](model/fixed/branch-criterion.md#fixed-criterion) | `plot_model_fixed.py --only criterion_scan` |
| [折り返し点の電場の差](figures/model_fixed_turning_field.png) | `turning_field_difference` の値と、小さい電位オフセットでの極限 | [局所的な分岐判定](model/fixed/branch-criterion.md#turning-field-difference) | `plot_model_fixed.py --only turning_field` |
| [bin スペクトルの再構成](figures/model_fixed_binned_reconstruction.png) | 区分一定の $`g(K)`$ と再構成した $`g(K)`$、$`G(K)`$ | [bin スペクトルの連続再構成](model/fixed/binned-emission.md#fixed-binned-emission) | `plot_model_fixed.py --only binned_reconstruction` |
| [再構成の有無と $`R`$](figures/model_fixed_binned_ratio.png) | 再構成の有無による実効温度と $`R`$（放出電流 1〜30 µA/m²） | [bin スペクトルの連続再構成](model/fixed/binned-emission.md#fixed-binned-emission) | `plot_model_fixed.py --only binned_ratio`（約 5 分） |
| [箱の高さと電位](figures/model_fixed_column_profiles.png) | 箱の高さを変えた有限箱の電位（月面の既定・60° と一様な流れ・4 eV） | [有限箱](model/fixed/finite-column.md#finite-column) | `plot_model_fixed.py --only column_profiles` |
| [箱の高さと壁・谷の電位](figures/model_fixed_column_height.png) | 箱の高さに対する壁と谷の電位、谷の電位に対する高さの対数的な伸び | [有限箱](model/fixed/finite-column.md#finite-column) | `plot_model_fixed.py --only column_height` |
| [シースと外側領域](figures/model_outer_structure.png) | 太陽高度 60°・電子ドリフト 1000 km/s の `A` 解のシースの電位、外側領域の電位、外側領域の電子密度の内訳 | [外側領域付きモデル](model/fixed/presheath.md#presheath) | `plot_model_outer.py --only structure` |
| [置換されていない電子の割合](figures/model_outer_survival.png) | 3 つの置換則で、距離 $`\tau`$ だけ進んだ電子が元のまま残る割合と速さの関係（式から） | [置換則](model/fixed/replacement.md#置換則) | `plot_model_outer.py --only survival` |
| [壁電位を指定した解](figures/model_outer_wall_scan.png) | 月面の既定の `A` で、壁電位を 0.1〜2.5 V に指定したときの壁電流、壁の電場、谷と端の電位 | [壁電位を指定した解](model/fixed/at-wall.md#fixed-reservoir-at-wall) | `presheath_wall_scan`（Fortran）と `plot_model_outer.py --only wall_scan` |

再生成はリポジトリ直下で行います。

```bash
python examples/plot_model_steady.py           # 横流れモデルの 13 枚（構成の模式図を含む。非線形の外側の 1 枚に約 1 分）
python examples/steady_populations_data.py     # 内層の 3 つの形の図と、ホームの対話図のデータ（--reuse で図だけ）
python examples/plot_model_rarefaction.py      # 希薄波モデルの 3 枚（約 30 秒。--reuse で太陽高度の図を保存済みの CSV から描く）
python examples/plot_model_zhao.py             # Zhao モデルの 10 枚（約 30 秒）
python examples/plot_model_fixed.py            # 遠方固定モデルの 8 枚（約 7 分）
python examples/plot_model_fixed.py --only column_profiles column_height
python examples/plot_model_outer.py            # 外側領域の 3 枚。構造の図は解き直す（約 30 秒）
python examples/plot_model_outer.py --reuse    # 保存済みの JSON から描くだけ
```

壁電位を指定した解は Fortran だけにあるので、その図のデータは Fortran の例の出力から作ります。

```bash
fpm run --profile release --example presheath_wall_scan > build/wall_scan.txt
python examples/plot_model_outer.py --only wall_scan --wall-scan build/wall_scan.txt
```

データは [model_outer_structure.json](figures/data/model_outer_structure.json) と [model_outer_wall_scan.json](figures/data/model_outer_wall_scan.json) です。

---

<a id="実行例の一覧"></a>

## 7. 実行例の一覧

すべてリポジトリ直下から実行できます。

### Fortran（`fpm run --example <名前>`）

| 名前 | 内容 | 関連ドキュメント |
| --- | --- | --- |
| [steady_sphere](../example/steady_sphere.f90) | 既定の横流れモデルで月の昼側を解き、壁・谷・端の電位と、壁から遠方までの電位を出力 | [導入](getting-started.md#最初の計算を実行する) · [横流れモデル](fortran-api.md#steady-connection) |
| [wind_connection](../example/wind_connection.f90) | Wind 衛星の 1996-07-08 の電子分布・陽子・磁場（[examples/data](../examples/data)）を遠方の風にして、架空の昼側の地点を解く。引数 `uv` / `uv-tail` で放出スペクトル、`--sphere` / `--disk` で横流れモデル、`--oblique` で斜め磁場の時間依存の平面、`19960523` で別の日。release ビルド向け（`--profile release`）。前提は Python 版の docstring | [横流れモデル](fortran-api.md#steady-connection) · [時間発展](fortran-api.md#steady-tools) · [斜め磁場](fortran-api.md#steady-geometry) |
| [steady_spectrum](../example/steady_spectrum.f90) | 総流束の等しい半 Maxwell 源と 2 温度の bin 源を一括で解き、壁・端の電位と非線形の外側の誤差を比較 | [Fortran API](fortran-api.md#steady-connection) · [Python の同じ例](python-api.md#steady-spectrum) |
| [steady_cold_wind](../example/steady_cold_wind.f90) | 冷たい風（3.5 eV）の Type B：内層、端から風までの非線形の外側（`solve_crossflow_exterior`）とその誤差の指標、`exterior = 'nonlinear'` の球の上の電位を出力 | [非線形の外側](model/steady/exterior.md#steady-nonlinear-exterior) · [横流れモデル](fortran-api.md#steady-connection) |
| [steady_wall_scan](../example/steady_wall_scan.f90) | 横流れモデルの内層の零電流解（`solve_crossflow_layer`）を解き、その外側を固定して壁電位を零電流の壁の −2 V から +1.25 V まで指定した内層（最低電位、上端、上端の過剰、壁の電場、壁の電流）を出力。最後に同じ状態を結合の候補として集め、電場と電流で選ぶ | [壁電位を指定した解](model/steady/at-wall.md#steady-at-wall) · [Fortran API](fortran-api.md#steady-at-wall) · [方式 B](coupling.md#steady-combined) |
| [field_line](../example/field_line.f90) | 4 交点の浮遊解と未解の区別、部分履歴を使った後流のイオン密度 | [磁力線移流](fortran-api.md#field-line) |
| [diurnal_cycle](../example/diurnal_cycle.f90) | 真夜中から翌日の真夜中までの採用モデル・枝・電位・月面の電子密度と外側の点数 | [昼夜の切り替え](model/diurnal.md) |
| [rarefaction_wall](../example/rarefaction_wall.f90) | 希薄波モデルで、月の太陽高度 2°（光電子あり）・明暗境界・夜側 10° と 30° の壁電位、シースの端、イオンの流束、波の頭の速さを出力。続けて夜側の壁の上のシースと、壁電位を 20 V 上げて指定した解、真夜中の κ 電子と二次電子の制限解 | [希薄波モデル](model/rarefaction/index.md#rarefaction-example) · [Fortran API](fortran-api.md#rarefaction-model) |
| [apollo_side](../example/apollo_side.f90) | Apollo 14 SIDE のイオンのエネルギー帯を、谷の電子密度の上限と、横流れモデルの内層の零電流解（`solve_crossflow_layer`）の 2 通りに読む | [定常平面の必要条件](fortran-api.md#steady-tools) · [端の条件](model/steady/inner-layer.md#steady-edge-condition) |
| [exterior_charge](../example/exterior_charge.f90) | 中性の二重層の電荷を実球面調和ごとに置き、遠方までと層の両側の電圧を比べる（電荷を与えた Poisson の検査） | [電荷からの電位](model/steady/geometry.md#電荷からの電位) |
| [exterior_flight](../example/exterior_flight.f90) | 同じ法線エネルギーの電子を、測った風と、1 ms に与えた試しの電位の変化の中で飛ばす | [斜め磁場と三次元の幾何](fortran-api.md#steady-geometry) |
| [spherical_exterior](../example/spherical_exterior.f90) | 球の外側の線形応答に、端の 2 つの Gauss 形と熱的な放出源を与えて比べる（合成した入力） | [球の外側の線形応答](model/steady/geometry.md#球の外側の線形応答) |
| [fixed_entry](../example/fixed_entry.f90) | 固定入口・温かいイオンの $`J_z = 0`$ を解き、静的評価で境界電場を取得 | [導入](getting-started.md) · [J=0 の入力](fortran-api.md#j0-の入力) |
| [compare_closures](../example/compare_closures.f90) | 同一条件で $`J_z = 0`$ と $`E_H`$ 指定を比較 | [求解メソッド](fortran-api.md#求解メソッド) |
| [equilibrium_profile](../example/equilibrium_profile.f90) | $`J_z = 0`$ のプロファイル（高さ・電位・電場・電荷密度）を CSV 出力（標準の打ち切り設定を使用） | [プロファイル](fortran-api.md#プロファイル) |
| [field_sweep](../example/field_sweep.f90) | $`E_H`$ を掃引し、前ステップの候補を初期値に渡して全候補と診断を出力 | [探索の診断](fortran-api.md#探索の診断) |
| [potential_scan](../example/potential_scan.f90) | bin 放出源の Type B を電位走査し、符号付き $`E^2`$・電場・$`N_e`$・電流・判定を CSV 出力 | [静的評価](fortran-api.md#静的評価) |
| [solution_atlas](../example/solution_atlas.f90) | $`J_z = 0`$ 解マップの構築・保存・読込、問い合わせ、候補探索 | [解マップ](fortran-api.md#解マップと-continuation) |
| [field_atlas](../example/field_atlas.f90) | $`E_H`$ 指定解マップと `arclength` continuation | 同上 |
| [matching_plane](../example/matching_plane.f90) | 面上の条件、流出スペクトルからの放出源、外部解更新と checkpoint 往復 | [シミュレータとの結合](coupling.md) |
| [fixed_matching_plane](../example/fixed_matching_plane.f90) | 横流れモデル・遠方固定モデルを外部解にした `matching_plane` と同じ流れ。引数 `crossflow`（既定）、`crossflow_linear`、`presheath`、`finite_column` | [横流れモデル・希薄波モデル・遠方固定モデルを外部解にする](coupling.md#fixed-reservoir-coupling) |
| [rarefaction_matching_plane](../example/rarefaction_matching_plane.f90) | 希薄波モデルの閉じ方 `rarefaction` での結合：夜側の暗い面の条件、観測した流出での更新、太陽高度 2° の表面と、その 10 m 上の面（`initialize_from_wall`） | [希薄波モデルの面の条件](coupling.md#rarefaction-coupling) |
| [fixed_combined_matching](../example/fixed_combined_matching.f90) | 遠方固定モデルで面電位の格子上の候補を集め、電場と電流で選ぶ。引数 `finite_column`（既定）または `presheath` | [方式 B（壁電位を指定した候補）](coupling.md#fixed-combined) |
| [readme_data](../example/readme_data.f90) | 代表プロファイルと Type マップの CSV データを生成 | [図を再生成する](#図を再生成する) |
| [presheath_point](../example/presheath_point.f90) | 遠方固定モデル（外側領域付き）の 1 点を、分岐判定か指定した枝（`auto` も可）で解いて 1 行で出力 | [型マップ](#presheath-maps) |
| [presheath_wall_scan](../example/presheath_wall_scan.f90) | 遠方固定モデル（外側領域付き）の `A` を、壁電位を 0.1〜2.5 V に指定して解き、壁電流・壁の電場・端と谷の電位を出力 | [壁電位を指定した解](model/fixed/at-wall.md#fixed-reservoir-at-wall) · [物理モデルの頁の図](#モデルの頁の図) |

### Python（`python examples/<名前>.py`）

| 名前 | 内容 | 関連ドキュメント |
| --- | --- | --- |
| [wind_connection.py](../examples/wind_connection.py) | Fortran の `wind_connection` と同じ。`--emission uv` / `uv-tail`、`--sphere` / `--disk`（日付を付けられる）、`--oblique` | [横流れモデル](python-api.md#steady-connection) · [時間発展](python-api.md#steady-tools) · [斜め磁場](python-api.md#steady-geometry) |
| [field_line_surface.py](../examples/field_line_surface.py) | 1 つの昼の交点で、面の反射、二次電子、光電子の裾、影、非線形の外側、磁気ミラーを 1 つずつ加えた壁・最低点・端の電位（2 コアで 1〜2 分） | [面が電子を返すとき](model/surface.md) |
| [field_line.py](../examples/field_line.py) | 交点の一括求解と同じ履歴を使った明暗境界・後流の断面 | [磁力線移流](python-api.md#field-line) |
| [plot_field_line_oblique.py](../examples/plot_field_line_oblique.py) | 太陽風と 45° の IMF の下で磁力線移流モデル（`transition="poisson"`, `wall_coupled=True`）を解き、全周 24 時の電位と月面周囲の 2D 電位・後流密度・光電子雲の図（16:9 PNG）を生成 | [斜め IMF（45°）の月面周囲の環境](model/field-line.md#field-line-oblique) · [物理モデルの頁の図](#field-line-figures) |
| [kinetic_wake.py](../examples/kinetic_wake.py) | `solve_kinetic_line` による運動論的ウェイクと Boltzmann 電子応答の比較、および開いた断面を `evolve_arrival_wake` に引き継ぐ計算 | [後流の運動論と対向流](model/wake.md#kinetic-wake-line) · [Python API](python-api.md#wake-api) |
| [arrival_wake.py](../examples/arrival_wake.py) | 開いた磁力線での電子到達閉包（`solve_arrival_wake`）、電子軌道の逆追跡（`trace_wake_electrons`）、連続の式の面流束、冷イオン 2 流発展（`evolve_arrival_wake`）の比較 | [開いた磁力線の到達閉包](model/wake.md#arrival-wake) · [Python API](python-api.md#wake-api) |
| [wake_beams.py](../examples/wake_beams.py) | 後流中心（$`X = 4`$）での対向陽子ビームの線形成長率とビーム温度に対する安定化感度の計算 | [対向イオンビームと 1D Vlasov ズームイン](model/wake.md#wake-beam-vlasov) · [Python API](python-api.md#wake-api) |
| [diurnal_cycle.py](../examples/diurnal_cycle.py) | Fortran の `diurnal_cycle` と同じ | [昼夜の切り替え](model/diurnal.md) |
| [diurnal_explorer_data.py](../examples/diurnal_explorer_data.py) | 月面の例を太陽高度 401 点で解き、昼夜の切り替えの対話図と `plot_diurnal.py` が読むデータ（JSON）を生成 | [太陽高度で変わるもの](model/diurnal.md#diurnal-elevation) |
| [diurnal_oblique_data.py](../examples/diurnal_oblique_data.py) | 太陽風と 45° の IMF の下で、赤道の昼側の地点ごとに磁場の傾きを入れた平面の内層と外側を解き、`plot_diurnal.py` が読むデータ（JSON）を生成 | [磁場の向きを固定したときの昼側](model/diurnal.md#diurnal-oblique) |
| [diurnal_oblique_kinetic.py](../examples/diurnal_oblique_kinetic.py) | 同じ地点を `solve_magnetized_connection` で電子の旋回まで解き、平面の近似と比べる壁の電位（JSON）を生成 | [磁場の向きを固定したときの昼側](model/diurnal.md#diurnal-oblique) |
| [plot_diurnal.py](../examples/plot_diurnal.py) | 昼夜の切り替えの頁の図（太陽高度ごとの電位と流束、月の周りの電位の作り方、磁場の向きを固定した昼側）を生成 | [物理モデルの頁の図](#diurnal-figures) |
| [rarefaction_wall.py](../examples/rarefaction_wall.py) | Fortran の `rarefaction_wall` と同じ | [希薄波モデル](model/rarefaction/index.md#rarefaction-example) · [Python API](python-api.md#rarefaction-model) |
| [plot_model_rarefaction.py](../examples/plot_model_rarefaction.py) | 希薄波モデルの頁の図（シースと波の構造、太陽高度と壁電位、夜側の二次電子）と、太陽高度ごとの壁電位のデータ（CSV）を生成 | [物理モデルの頁の図](#rarefaction-figures) |
| [apollo_side.py](../examples/apollo_side.py) | Fortran の `apollo_side` と同じ。データの出典と前提は docstring | [定常平面の必要条件](python-api.md#steady-tools) · [端の条件](model/steady/inner-layer.md#steady-edge-condition) |
| [exterior_charge.py](../examples/exterior_charge.py) | Fortran の `exterior_charge` と同じ | [電荷からの電位](model/steady/geometry.md#電荷からの電位) |
| [exterior_flight.py](../examples/exterior_flight.py) | Fortran の `exterior_flight` と同じ | [斜め磁場と三次元の幾何](python-api.md#steady-geometry) |
| [spherical_exterior.py](../examples/spherical_exterior.py) | Fortran の `spherical_exterior` と同じ | [球の外側の線形応答](model/steady/geometry.md#球の外側の線形応答) |
| [tilted_field_site.py](../examples/tilted_field_site.py) | Parker 角の磁場の下で月の赤道の地点を朝から夕方へたどり、磁場と法線の傾き、風の電子の到達、放出電子の脱出の割合を表示 | [地点ごとの磁場の傾き](model/steady/geometry.md#steady-tilt) |
| [plot_model_steady.py](../examples/plot_model_steady.py) | 横流れモデルの模式図と各頁の計算例を生成 | [模式図の一覧](#模式図) · [物理モデルの頁の図](#steady-figures) |
| [steady_populations_data.py](../examples/steady_populations_data.py) | 横流れモデルの内層を Type A・B・C の 3 条件で解き、電位と密度の図（PNG）と、ホームの対話図が読むデータ（JSON：電位、電場、密度、端に入る電子の分布）を生成 | [物理モデルの頁の図](#steady-figures) |
| [steady_type_maps.py](../examples/steady_type_maps.py) | 横流れモデルの内層を 2 つの端の条件で、非線形の外側とあわせて格子点ごとに解き、型マップ（PNG）とデータ（CSV）を生成 | [横流れモデルの型マップ](#steady-maps) |
| [fixed_entry.py](../examples/fixed_entry.py) | Fortran の `fixed_entry` と同一条件を解き、境界の場と流束を表示 | [導入](getting-started.md#python-で始める) |
| [plot_profiles.py](../examples/plot_profiles.py) | `ZhaoParams` の Type A / B / C プロファイルを `profiles.png` に描画 | [Python API](python-api.md) |
| [solution_atlas.py](../examples/solution_atlas.py) | `EquilibriumAtlas` の構築・保存・読込と候補探索 | [解マップ](python-api.md#解マップ) |
| [plot_readme_figures.py](../examples/plot_readme_figures.py) | 保存済み CSV からプロファイル図と Type マップを描画 | [図を再生成する](#図を再生成する) |
| [plot_schematics.py](../examples/plot_schematics.py) | 遠方固定モデルと候補選択の模式図（PNG）を生成 | [模式図の一覧](#模式図) |
| [plot_interpretation.py](../examples/plot_interpretation.py) | 「仮定と解釈」の模式図（PNG）を生成 | [模式図の一覧](#模式図) |
| [plot_replacement.py](../examples/plot_replacement.py) | `solve_presheath` の `A` を 2 つの置換則で解き、外側領域での電子の置き換えの図（PNG 2 枚）と電位データ（JSON）を生成 | [模式図の一覧](#模式図) |
| [branch_explorer_data.py](../examples/branch_explorer_data.py) | 遠方固定モデルと Zhao モデルを放出電流と電子温度の格子で解き、型の対話図のデータ（JSON）を生成 | [放出電流と電子温度で型を見る](#type-explorer) |
| [plot_presheath_branches.py](../examples/plot_presheath_branches.py) | `solve_presheath` の 7 つの零電流解を 2 つの置換則で解き、枝ごとの電位の図（PNG）とデータ（JSON）を生成 | [枝ごとの電位](#presheath-maps) |
| [plot_conserving_replacement.py](../examples/plot_conserving_replacement.py) | `solve_presheath` の 4 つの枝を距離に比例する置換と数を保存する置換で解き、外側の電位・電流・割合と倍率の図（PNG）とデータ（JSON）を生成 | [数を保存する置換](#presheath-conserving) |
| [plot_model_zhao.py](../examples/plot_model_zhao.py) | Zhao モデルの頁の図（粒子集団、背景電子の分布と密度、イオン、放出電子、電荷密度と $`E^2`$、閉じ方、判定、上流の帯）を生成 | [物理モデルの頁の図](#モデルの頁の図) |
| [plot_model_fixed.py](../examples/plot_model_fixed.py) | 遠方固定モデルの頁の図（遠方の分布、電子の分類、$`R`$ の走査、bin の再構成、有限箱の高さへの依存）を生成 | [物理モデルの頁の図](#モデルの頁の図) |
| [plot_model_outer.py](../examples/plot_model_outer.py) | 外側領域付きモデルの頁の図（シースと外側領域の構造、置換されていない電子の割合、壁電位を指定した解）を生成 | [物理モデルの頁の図](#モデルの頁の図) |
| [presheath_type_maps.py](../examples/presheath_type_maps.py) | Fortran の `presheath_point` を格子点ごとに走らせ、外側領域付きモデルの型マップ（PNG）とデータ（CSV）を置換則ごとに生成 | [型マップ](#presheath-maps) |
