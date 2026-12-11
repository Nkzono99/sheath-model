# 物理解の判定条件

<a id="物理解の判定"></a>

[閉じ方](closures.md#閉じ方と未知数) の式を満たす根が、そのまま境界から上流まで続くプロファイルになるとは限りません。この頁では、代数的な根を物理解として採るための 4 つの条件について、式と意味、必要な理由、Type B の上流漸近条件の導出、棄却の種類と返るステータス、判定の限界を書きます。

代数方程式が収束しただけでは解として採用しません。3 つの閉じ方と静的評価は共通の判定処理を使い、次の **4 条件すべて** を満たす根だけを物理解として返します。

1. **イオンの到達**：経路上の最大電位がイオン臨界電位 $`\phi_{\mathrm{crit}}`$ 以下であること。
2. **全域で実数の電場**（$`E^2 \ge 0`$）：電位経路に沿った Poisson 一次積分が非負であること。Type A は上流端（$`\phi = 0`$）で $`E^2(0) = 0`$（接続条件）も必要です。
3. **Type B の上流漸近条件**：Type B の上流近傍（$`\phi \to 0^+`$）で $`E^2`$ が負にならないこと。解析的な係数 $`C \le 0`$ で検査します。
4. **正ドリフトの Type A / C**：[上流の帯](upstream-band.md#ドリフトのある-ac-と上流の帯) の条件付き受理を有効にしない限り、$`u > 0`$ の Type A と Type C は棄却します。

このほか、前提として $`N_e > 0`$ であることと、上流で電荷密度が 0 であること（上流の準中性）を確かめます。以下、条件ごとに説明します。

## 1. イオンの到達

流体イオンは、[臨界電位](ions.md#イオン) $`\phi_{\mathrm{crit}} = K_i - \alpha_i/2 - (\alpha_i/2)\ln(2K_i/\alpha_i)`$（冷たいイオンでは $`K_i`$）より高い電位へは届きません。プロファイル上の最大電位は、$`\phi_H > 0`$ の Type A と Type B では境界の $`\phi_H`$、それ以外では上流の 0 です。最大電位が $`\phi_{\mathrm{crit}}`$ を超える根では、イオンの密度が定義できない区間ができるので棄却します。

月面の既定では $`\phi_{\mathrm{crit}}`$ は太陽高度 60° で 857 V、10° でも 34 V あり、境界電位（数 V 以下）に対して余裕があります。この条件が効くのは、流入が遅いか、イオンが温かく、$`\phi_{\mathrm{crit}}`$ が正の境界電位と同じ程度になる場合です。

## 2. 全域で実数の電場

電場の 2 乗は、電荷密度を電位について積分して得ます（[電位の形](potential-types.md#電位の形type-abc)）。

```math
E^2(\phi) = \begin{cases}
-\dfrac{2}{\varepsilon_0}\displaystyle\int_{\phi_m}^{\phi} \rho(\phi')\,d\phi' & (\text{Type A: lower / upper}) \\[2ex]
\dfrac{2}{\varepsilon_0}\displaystyle\int_{\phi}^{0} \rho(\phi')\,d\phi' & (\text{Type B / C})
\end{cases}
```

根の方程式（準中性、零電流または境界電場、接続）は、上流と境界と極小での値だけを縛ります。途中の電位で $`E^2 < 0`$ になる根は、そこで電場が実数でなくなり、高さ $`z(\phi) = \int \lvert d\phi \rvert / \sqrt{E^2}`$ を作れないので、プロファイルとして存在しません。実装は、境界から上流までの電位の経路上に取った点で $`E^2`$ を評価し、負になる点があれば棄却します。

Type A では、極小から上流側へ積分した $`E^2`$ が上流でちょうど 0 になることも必要です（[Type A の接続条件](closures.md#type-a-の接続条件)）。零電流と境界電場指定では、これは根の方程式に含まれています。電位を与えて評価する静的評価では方程式に含まれないので、接続の残差が 0 でない状態は判定で不合格になります。

無ドリフトの Type A / C では、上流のすぐ内側で $`E^2 \simeq -\rho'(0)\,\phi^2/\varepsilon_0`$ なので、この条件は $`\rho'(0) \le 0`$ を含みます。これは、このモデルでの Bohm 条件に当たります（[イオン流体](ions.md#イオン)）。

<a id="type-b-の上流漸近条件"></a>

## 3. Type B の上流漸近条件

Type B の上流近傍（$`\phi \to 0^+`$）では $`\rho/e = C\sqrt{\phi} + \cdots`$ と展開され、$`C > 0`$ だと上流のごく近傍で $`E^2 < 0`$ になります。有限点の評価で見逃さないよう、解析係数 $`C \le 0`$ を検査します。

- **Maxwell 源**：

```math
C = \frac{N_e e^{-u^2}}{\sqrt{\pi T_e}} - \frac{N_{\mathrm{em}} e^{-\phi_H / T_{\mathrm{em}}}}{\sqrt{\pi T_{\mathrm{em}}}}
```

- **bin 源**：後半の放出電子項を $`2(2 g_{\mathrm{left}} - g_{\mathrm{right}}) / v_*`$ に置き換えます（$`g_{\mathrm{left}}`$、$`g_{\mathrm{right}}`$ はエネルギー $`K = \phi_H`$ のすぐ下とすぐ上の微分数流束、$`v_* = \sqrt{2e/m_e}`$。$`\phi_H`$ が bin 端に一致するときは左右の微分数流束を区別します）。

### 導出

Type B では最小電位が上流そのもの（$`\phi_{\min} = 0`$）なので、上流に近い電位 $`\phi`$ では、法線速度がほぼ 0 の電子が 2 種類います。上流で速さ 0 に近かった背景電子と、障壁 $`\phi_H`$ をかろうじて越えた、または越えられなかった放出電子です。これらの密度は $`\phi`$ の平方根に比例して変わります。

- **イオン**：$`n_i = n_{i\infty}\left[1 + \phi/(2K_i - \alpha_i) + \cdots\right]`$ で、$`\sqrt{\phi}`$ の項はありません。
- **背景電子**（自由集団だけ）：上流での速さ $`a`$ を変数にすると $`n_e = (N_e/\sqrt{\pi})\int_0^\infty e^{-(a-u)^2}\,a/\sqrt{a^2 + \psi}\;da`$ で、$`a \lesssim \sqrt{\psi}`$ の電子が加速されて薄くなる分から

```math
n_e(\phi) = n_e(0) - \frac{N_e e^{-u^2}}{\sqrt{\pi}}\sqrt{\frac{\phi}{T_e}} + O(\phi)
```

- **放出電子**（Maxwell 源）：自由集団は $`\tfrac{1}{2} N_{\mathrm{em}} e^{(\phi - \phi_H)/T_{\mathrm{em}}}\,\mathrm{erfc}\sqrt{\phi/T_{\mathrm{em}}}`$、捕捉集団は $`N_{\mathrm{em}} e^{(\phi - \phi_H)/T_{\mathrm{em}}}\,\mathrm{erf}\sqrt{\phi/T_{\mathrm{em}}}`$ です。自由集団は $`\sqrt{\phi}`$ に比例して減り、捕捉集団（往復で 2 倍）はその 2 倍の速さで増えるので、和は

```math
n_{\mathrm{em}}(\phi) = n_{\mathrm{em}}(0) + \frac{N_{\mathrm{em}} e^{-\phi_H/T_{\mathrm{em}}}}{\sqrt{\pi}}\sqrt{\frac{\phi}{T_{\mathrm{em}}}} + O(\phi)
```

上流の準中性で 0 次の項は消えるので、$`\rho/e = n_i - n_e - n_{\mathrm{em}} = C\sqrt{\phi} + O(\phi)`$ で、$`C`$ は上の式になります。これを Poisson の一次積分に入れると

```math
E^2(\phi) = \frac{2}{\varepsilon_0}\int_{\phi}^{0}\rho\,d\phi' = -\frac{4eC}{3\varepsilon_0}\,\phi^{3/2} + O(\phi^2)
```

です。$`C > 0`$ なら、上流にいくらでも近い所で $`E^2 < 0`$ になります。$`E^2`$ は上流から離れると高次の項で再び正になることがあり、有限個の点での評価や境界の値だけでは見つからないので、係数の符号を直接調べます。$`C = 0`$ は、Type A の極小が上流へ寄って Type B とつながる境です（[電位の形](potential-types.md#電位の形type-abc)）。

### 意味

$`C \le 0`$ は、上流での法線速度 0 の位相空間密度について、放出電子が背景電子以上であることを表します。

```math
\frac{N_e e^{-u^2}}{\sqrt{\pi}\,v_{\mathrm{th}}} \le \frac{N_{\mathrm{em}} e^{-\phi_H/T_{\mathrm{em}}}}{\sqrt{\pi}\,v_{\mathrm{em}}}
```

左辺は上流の背景電子の分布の $`v_z = 0`$ での値、右辺は障壁をちょうど越えた放出電子の分布の値です。電位が上流から少し上がると、背景電子は加速されて減り（正の空間電荷を作る向き）、放出電子は折り返しの分だけ増えます（負の空間電荷を作る向き）。Type B のように電位が上流から境界へ向かって上がるには、上流のすぐ内側の空間電荷が負でなければならず、後者が勝つ必要があります。固定入射モデルの [分岐判定](../fixed/branch-criterion.md#fixed-criterion) も、法線速度 0 に届く 2 つの電子集団の位相空間密度の比で書かれます。

## 4. ドリフトのある Type A / C

背景電子が境界向きのドリフト（$`u > 0`$）を持つと、反射集団のある Type A と Type C では、上流のすぐ内側の電子密度に $`h\ln(1/h)`$（$`h = -\phi/T_e`$）の項が現れ、上流に接する狭い電位幅で必ず $`E^2 < 0`$ になります。条件 2 を厳密に課すとこれらの根はすべて不合格なので、既定では探索の前に Type ごと除外します。帯の幅か場の不足に上限を設けて受理する設定と、その根拠は [ドリフトのある A/C と上流の帯](upstream-band.md#ドリフトのある-ac-と上流の帯) にあります。受理する場合も、帯の外では条件 1〜2 をそのまま課します。Type B は反射集団を持たないので、この条件の対象ではありません。

## 棄却の種類とステータス

| 起きたこと | 診断（`sheath_search_diagnostics` / `SearchDiagnostics`） | Fortran のステータス | Python |
| --- | --- | --- | --- |
| Type を解析的な条件で探索の前に除外（条件 4） | `excluded` | `SHEATH_NO_PHYSICAL_SOLUTION` | `SearchFailure` |
| 代数的な根は収束したが、条件 1〜3 で棄却 | `rejected` に数える | 探索した Type がすべて除外か棄却なら `SHEATH_NO_PHYSICAL_SOLUTION` | `SearchFailure` |
| 反復が収束しない、積分に失敗 | `unconverged`、`profile_failures` に数える | `SHEATH_NUMERICAL_FAILURE`（採用解がなく、棄却と未収束が混在する場合もこちら） | `SearchFailure` |
| 静的評価で、与えた電位が条件を満たさない | — | 評価できれば `SHEATH_OK`。合否は `admissible`、理由は `physical_status` と `physical_message` | — |

- 診断の配列は A / B / C の順です。Python では `SearchFailure` の `diagnostics` から同じ数を読めます。
- 採用解が見つかった場合は成功で、ほかの初期値での棄却や未収束の数は診断に残ります。
- 静的評価は、不合格の状態でも符号付きの境界 $`E^2`$（`boundary_field_squared_v2_m2`）と接続の残差を返します。外側の方程式を解く途中の状態を評価するための仕様です（[閉じ方と未知数](closures.md#閉じ方と未知数)）。

## 判定の限界

判定は有限個の経路点での数値評価と漸近式に基づいており、任意のパラメータに対する存在定理ではありません。物理条件で棄却された場合は `SHEATH_NO_PHYSICAL_SOLUTION`、数値探索や積分の失敗は `SHEATH_NUMERICAL_FAILURE` になります。

- **解がないことの証明ではありません**：`SHEATH_NO_PHYSICAL_SOLUTION` は、探索した範囲の根がすべて除外または棄却されたことを表します。探索の範囲と初期値の外に根がある可能性は残ります。
- **安定性は判定しません**：判定は定常のプロファイルが作れるかどうかだけを見ます。同じ入力に Type A と Type B がともに合格することがあり、どちらが実現するか、時間発展に対して安定かは、このモデルの外の問題です（[仮定と解釈](../../interpretation.md#zhao-の読み方)）。
- **評価する点と許容幅**：$`E^2`$ は、境界から上流まで（Type A は境界側と上流側のそれぞれ）を電位で等分した 129 点で評価します。[規格化](index.md#zhao-規格化) した値 $`E^2/E_s^2`$ が $`-10^{-8}`$（境界の値が 1 を超えるときはその $`10^{-8}`$ 倍）を下回る点があれば棄却し、それより小さい負の値は丸め誤差とみなします。Type A の接続は、規格化した残差の絶対値が $`10^{-7}`$ 以下で満たされたとみなします。点の間だけで $`E^2`$ がわずかに負になる構造は見つけられません。

## 数値例と図

月面の既定の入力（太陽高度 60°）での判定の例です。

| 状態 | 判定 |
| --- | --- |
| 無ドリフトの Type B の根（$`\phi_H = +4.279`$ V） | $`C = -1.47`$ $`\mathrm{cm^{-3}\,V^{-1/2}}`$ で合格 |
| ドリフトありの Type B の根（$`\phi_H = +4.059`$ V） | $`C = -2.22`$ $`\mathrm{cm^{-3}\,V^{-1/2}}`$ で合格 |
| 無ドリフトで $`T_e`$ を 5 eV に下げた Type B の代数的な根（$`\phi_H = +5.385`$ V、$`N_e/n_{i\infty} = 1.449`$） | $`C = +1.36`$ $`\mathrm{cm^{-3}\,V^{-1/2}}`$ で棄却。$`0 < \phi \le 0.50`$ V で $`E^2 < 0`$（最小は 0.28 V での −1.3 × 10⁻³ V²/m²）。境界では $`E^2 = 2.80`$ V²/m² で正 |
| ドリフトありの Type A（既定の設定） | 条件 4 で探索の前に除外 |
| ドリフトありの Type A（`upstream_band_tolerance = 0.5`） | 幅 42.0 mV の帯を受理して合格（$`\phi_H = +2.654`$ V、$`\phi_m = -1.190`$ V） |

$`T_e = 5`$ eV の例では、背景電子が冷たく、上流での法線速度 0 の位相空間密度が放出電子を上回ります。この入力では Type A と Type C の根も見つからず、探索は解なしで終わります。$`T_e`$ を上げていくと約 7.26 eV で $`C = 0`$ になり、そこから上で Type A と Type B の根が現れます。

![月面の既定の入力で太陽高度 60 度の場合の、受理する根と棄却する状態の電場の 2 乗。左は Type B の上流の近くで、背景電子温度 12 電子ボルトの根は電場の 2 乗が正のまま増え、5 電子ボルトの根は 0 から 0.5 ボルトの間で負になる。中央は Type A の上流側で、根では上流で 0 に戻り、境界電位を 0.02 ボルトずらすと上流で正または負の値が残る。右は Type A の上流のすぐ内側で、ドリフトがあると幅 42 ミリボルトの負の帯ができる。](../../figures/model_zhao_admissibility.png)

> 左：無ドリフトの Type B の $`E^2`$ を、上流（0 V）から 1.2 V まで示します。$`T_e = 12`$ eV の根（黒、$`C = -1.47`$）は合格、$`T_e = 5`$ eV の代数的な根（赤、$`C = +1.36`$）は 0.50 V まで $`E^2 < 0`$ で棄却です。中央：無ドリフトの Type A の上流側（極小 −0.33 V から上流 0 V）で、根（黒）は上流で $`E^2 = 0`$ に戻ります。$`\phi_m`$ を固定して $`\phi_H`$ を −0.02 V ずらし、$`N_e`$ を零電流から決め直すと（橙）上流に $`E^2/E_s^2 = 2.3 \times 10^{-4}`$ が残り、+0.02 V ずらすと（青）途中で負になって上流で $`-2.2 \times 10^{-4}`$ です（$`E_s = 1.596`$ V/m）。右：Type A の上流のすぐ内側で、無ドリフト（黒）は $`E^2 \ge 0`$、ドリフトあり（赤）は深さ 42.0 mV まで $`E^2 < 0`$ の帯があります。図の作り方は [図と計算例](../../examples.md#モデルの頁の図) にあります。

次のコードは、棄却と除外が診断にどう現れるかを示します。

```python
from sheath_model import SearchFailure, SheathSolver, ZhaoParams

solver = SheathSolver()
cases = (
    ("B", ZhaoParams(electron_temperature_ev=5.0, electron_drift_mode="zero")),
    ("A", ZhaoParams()),
)
for branch, params in cases:
    try:
        solver.solve_equilibrium(params, branch=branch)
    except SearchFailure as exc:
        d = exc.diagnostics
        print(branch, d.excluded, d.rejected, d.unconverged)
# B [False, False, False] [0, 13, 0] [0, 1, 0]
# A [True, False, False] [0, 0, 0] [0, 0, 0]
```

1 行目は Type B の探索で 13 個の初期値が代数的な根に収束し、すべて条件 3 で棄却されたこと（1 個は未収束）、2 行目はドリフトのある Type A が探索の前に除外されたことを表します。

## API との対応

| 内容 | Python | Fortran |
| --- | --- | --- |
| 探索の失敗 | 例外 `SearchFailure`（`exc.diagnostics`） | `status`（[ステータスコード](../../conventions.md#ステータスとエラー処理)）と `message` |
| 診断 | `SearchDiagnostics` の `searched`、`excluded`、`rejected`、`unconverged`、`profile_failures`、`roots_found` | [`sheath_search_diagnostics`](../../fortran-api.md#探索の診断) の同名の成分 |
| 帯の受理の設定 | [`SearchOptions`](../../python-api.md#sheathsolver) の `upstream_band_tolerance`、`upstream_field_floor_v_m` | [`sheath_search_options`](../../fortran-api.md#sheath_solver) の同名の成分 |
| 受理した帯の大きさ | [`EquilibriumResult`](../../python-api.md#結果) の `upstream_negative_band_v`、`upstream_field_deficit_v_m` | 結果型の同名の成分 |
| 与えた電位での合否 | 対応していません | [`evaluate_sheath_state`](../../fortran-api.md#静的評価) の `admissible`、`physical_status`、`physical_message`、`boundary_field_squared_v2_m2` |
| 臨界電位 | [`ion_critical_potential`](../../python-api.md#補助関数とコマンドライン) | [`ion_critical_potential`](../../fortran-api.md#補助関数と定数) |

## 関連する頁

- [閉じ方と未知数](closures.md#閉じ方と未知数)：判定の対象になる根の方程式
- [電位の形](potential-types.md#電位の形type-abc)：$`E^2(\phi)`$ と上流への近づき方
- [ドリフトのある A/C と上流の帯](upstream-band.md#ドリフトのある-ac-と上流の帯)：条件 4 の理由と受理の設定
- [数値解法と検証](../../numerics.md#根の探索)：探索の手順と診断の数え方
- [適用範囲と限界](../limits.md#適用範囲)
