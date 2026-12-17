# 後流の運動論と対向イオンビーム

<a id="wake-models"></a>

[磁力線移流](field-line.md)と同じ幾何（太陽風に垂直な一様磁場 $`\mathbf{B} \perp \mathbf{v}_{\rm sw}`$ と半径 $`R`$ の吸収円）で、磁力線が円の背後へ抜けた**後流（ウェイク、$`X \ge 1`$）**の電位、電子の到達分布、両側から流れ込むイオン流の運動、および対向イオンビームが駆動する静電不安定性を調べる**試験モデル群**です。

| 調べたい物理と空間スケール | 使う計算 | 解く方程式と特徴 |
| --- | --- | --- |
| 風上（$`X = -1`$）から後流（$`X > 1`$）までの磁力線全体の 1D-1V 運動論移流（月半径 $`R \sim 10^3`$ km スケール） | `solve_kinetic_line`、`trace_wake_electrons` | 移動する吸収円の外で風電子・光電子・イオンの速度分布と Poisson 電場を同時に時間発展させる（および得られた電場履歴の中で電子軌道を逆追跡する） |
| 開いた磁力線（$`X \ge 1`$）での電子の到達方向閉包と、共通電場中の冷イオン 2 流発展（$`0.01 R \sim R`$ スケール） | `wake_ion_fans`、`solve_wake_response`、`wake_continuity_flux`、`solve_arrival_wake`、`evolve_arrival_wake` | 円に遮られずに届く電子の方向別閉包で電位を求め、上下（$`\pm Y`$）から入る冷イオンのラグランジュ・シートを共通の電場で進める |
| 後流中心で出会う対向イオンビームの局所線形不安定性（波長 $`\sim 10^2`$ m〜数 km のデバイ長スケール） | `solve_wake_beam_modes` | 等密度・逆向きドリフト $`\pm V_b`$ の温かいイオン 2 ビームと運動論的 Maxwell 電子の縦波誘電関数 $`\varepsilon_L(k, \omega) = 0`$ の遅いビームモードを追跡する |
| 対向イオンビーム不安定性の成長・イオン捕捉・非線形飽和（**1D Vlasov ズームイン**、数百 m〜数 km の周期箱） | `solve_wake_beam_vlasov` | 巨視的ウェイク格子では分解できないサブ km の波長を局所周期箱に切り出し、1D-1V イオン Vlasov–Poisson 方程式（運動論的電子の Landau 共鳴応答付き）で非線形飽和まで時間積分する |

---

## なぜ巨視的ウェイク計算と 1D Vlasov ズームインを分けるのか

磁力線が円の後端（$`X = 1`$）を離れると、それまで円に遮られていた上側（$`+Y`$）と下側（$`-Y`$）のプラズマが磁力線に沿って中心軸（$`Y = 0`$）へ吹き込み、$`X > 1`$ で**超音速の対向イオン流**となってすれ違います。例えば月の標準太陽風（$`n_0 = 8.7\text{ cm}^{-3}`$、$`T_e = 12\text{ eV}`$、$`U = 468\text{ km/s}`$）では、$`X = 4`$（後流側へ $`3R`$）の軸上で上下の陽子ビームが約 $`\pm 146\text{ km/s}`$（イオン音速 $`c_s \simeq 33.9\text{ km/s}`$ の約 $`4.3`$ 倍）で対向し、全密度は上流の約 1.89 %（局所 Debye 長 $`\lambda_D \simeq 63.5\text{ m}`$）になります。

この対向イオン流が作る静電不安定波の最大成長波長は **約 $`8.6\,\lambda_D \simeq 547\text{ m}`$**（$`k\lambda_D \simeq 0.73`$）です。一方、磁力線全体（$`\pm 25 R \sim \pm 4\times 10^4\text{ km}`$）を追う巨視的ウェイク計算の格子幅は数十 km（軸付近を 10 倍細かく引き伸ばしても数 km）あり、波長 547 m の波とデバイ長スケールの位相空間渦をそのまま全領域で解像しようとすると格子数が $`10^5`$ を超えてしまいます。

そこで本ライブラリでは、**多段階（マルチスケール）の役割分担**を採っています。

1. **巨視的ウェイク（`prepare_field_line`、`solve_kinetic_line`、`solve_arrival_wake`、`evolve_arrival_wake`）** で、月半径スケールの電位構造、電子の到達・捕捉、および各位置 $`(X, Y)`$ での局所密度 $`n_{\rm loc}`$ と対向ビーム速度 $`\pm V_b`$ を求める。
2. **局所分散関係（`solve_wake_beam_modes`）** にその $`(n_{\rm loc}, V_b, T_i)`$ を渡し、どの波数 $`k\lambda_D`$ が不安定になるか（あるいはイオン温度 $`T_i`$ による Landau 減衰で安定化されるか）を判定する。
3. **1D Vlasov ズームイン（`solve_wake_beam_vlasov`）** で、不安定な波長に合わせた数百 m〜数 km の局所周期箱（顕微鏡）を置き、波の指数成長から陽子ビームの位相空間捕捉（渦形成）による非線形電位飽和までを直接解く。

---

<a id="kinetic-wake-line"></a>

## 1. 全磁力線の運動論的移流（`solve_kinetic_line`）と軌道逆追跡

[磁力線移流](field-line.md)の `prepare_field_line` が準中性の線形モードを運ぶ半解析モデルであるのに対し、`solve_kinetic_line` は $`X = -1`$（風上での接触開始）から任意の $`X > 1`$ まで、半直線 $`Y \ge Y_0(X)`$ 上の 1D-1V 分布関数（風の電子、表面から出た光電子、イオンの 3 集団）と電場を運動論的に時間発展させます。

- **空間格子と移動境界**　円に接している間（$`-1 < X < 1`$）は交点 $`Y_0(X) = \sqrt{1 - X^2}`$ の上に引き伸ばし格子（初項 `first_height_r`、公比 `growth`、上限刻み `max_height_step_r`、外端 `extent_r`）を張り、$`X \ge 1`$ では対称軸 $`Y = 0`$ を反射境界（反対側 $`-Y`$ から軸を越えて入る粒子を `opposite_*` として区別）とします。軸近傍の電位勾配を細かく見る場合は `first_height_r` と `max_height_step_r` を小さく取ります。
- **未分解シースの浮遊フィルタ**　デバイ長より粗い第一セルでも表面電流がつり合うよう、交点座標系での単調エネルギーフィルタとして浮遊壁電位 `surface_wall_potential_v` を推定します（電位の谷を持つ Type A シースの内部構造は分解しません。精密な内層には `solve_field_line_contacts` を使います）。
- **陰的電流補正と保存診断**　大きな時間刻みでもプラズマ振動が暴走しないよう、セル面積と局所遮蔽長の比に応じた重みで弾道電流を陰的に緩和して電場を更新します。粒子総数の保存誤差 `max_inventory_error`、Gauss の法則の残差 `max_gauss_error`、電流残差 `max_current_error` を解ごとに確認してください。
- **電子軌道の逆追跡（`trace_wake_electrons`）**　`solve_kinetic_line` などで得た電場履歴 $`E_\parallel(X, Y)`$ の中で、最終断面 $`X \ge 1`$ の指定位置・速度から電子の特性曲線を過去へたどり、円に遮られた軌道（`origin = 0`）と上流の $`\pm B`$ 側から届いた軌道（`origin = +1, -1`）およびその位相空間密度を独立に検算できます。

---

<a id="arrival-wake"></a>

## 2. 開いた磁力線の電子到達閉包と冷イオン 2 流発展

$`X \ge 1`$ で開いた磁力線の上では、円による遮蔽（幾何学的な接線条件）が電子の到達できる速度範囲を制限します。

- **独立な冷イオン膨張扇（`wake_ion_fans`）**　電場の相互作用を無視した先頭近似として、$`+B`$ 側と $`-B`$ 側の 2 つの単純波の密度と粒子流束を返します（磁場の傾き `tilt_rad` も指定可）。
- **固定イオン密度への静的電子応答（`solve_wake_response`）と連続の式の流束（`wake_continuity_flux`）**　与えられたイオン密度に対する静止電子（Boltzmann、1 次元周辺 κ 分布、または打ち切り Maxwell 分布）の Poisson 解と、連続する $`X`$ 断面の密度変化から粒子数保存が要求する磁力線方向の面流束を返します。
- **方向別の電子到達閉包（`solve_arrival_wake`）**　直線接線が定める到達下限速度と、減速電位による折り返しを組み合わせて $`Y \ge 0`$ 上の電位と方向別電子密度（軸へ向かう `inward`、手前で跳ね返った `reflected`、反対側 $`-B`$ から届いた `opposite`）を解きます。`potential_weighted=True` では、接線の移動速度を減速電位差で重み平均してランプ速度を見積もります。
- **共通電場中での冷イオン 2 流の時間発展（`evolve_arrival_wake`）**　$`X = 1`$ から下流へ向けて、上下両側から入る冷たいイオンをラグランジュ・シートとして同じ電場（各ステップで `solve_arrival_wake` が更新）の中で進めます。`front_debye_ratio` で初期の希薄先端（$`\lambda_D / L_n`$ が閾値を超える部分）を切ることも、`solve_kinetic_line` の $`X = 1`$ 断面（`opening_density_m3`, `opening_velocity_mps`）を引き継ぐこともできます。シートの折り返し（多価流）が起きる位置は `first_fold_x_r` に記録されます。

---

<a id="wake-beam-vlasov"></a>

## 3. 対向イオンビームの分散関係と 1D Vlasov ズームイン

### なぜ電子の Landau 共鳴が不安定性を起こすのか（`solve_wake_beam_modes`）

後流中心付近で密度 $`n_{\rm loc}/2`$ ずつ、速度 $`\pm V_b`$、平行温度 $`T_i`$ を持つ 2 本の対称なイオンビームが、温度 $`T_e`$ の Maxwell 電子の中で出会う局所一様系を考えます。縦波の線形誘電関数は

```math
\varepsilon_L(k, \omega) = 1 + \frac{1}{(k\lambda_D)^2}\left[
  A\!\left(\frac{\omega}{\sqrt{2}\,k v_{te}}\right)
  + \frac{T_e}{2T_i}\,A\!\left(\frac{\omega - k V_b}{\sqrt{2}\,k v_{ti}}\right)
  + \frac{T_e}{2T_i}\,A\!\left(\frac{\omega + k V_b}{\sqrt{2}\,k v_{ti}}\right)
\right] = 0
```

（$`A(\zeta) = 1 + \zeta Z(\zeta)`$、$`Z`$ はプラズマ分散関数、$`\lambda_D = \sqrt{\varepsilon_0 T_e / (e n_{\rm loc})}`$）です。

ここで重要な物理的性質があります。

- **断熱 Boltzmann 電子（$`A_e \to 1`$、Landau 共鳴なし）の場合**　ビーム速度が有効音速を上回る超音速対向流（$`V_b > c_s / \sqrt{2}`$、月後流の $`X = 4`$ では $`V_b \simeq 4.3\,c_s`$）では、4 つの根はすべて実数になり、**二流体（流体的な二流）不安定性は起きません**。
- **運動論的電子（Landau 共鳴あり）の場合**　右向きビーム（$`+V_b`$）に乗った遅い音波モードは、実験室系で見ると位相速度 $`\omega_r / k \approx V_b - c_s/\sqrt{2} > 0`$ を持つ**負エネルギー波**になります。この位相速度で運動する風の電子が Landau 共鳴（$`\mathrm{Im}\,A_e > 0`$）によって波からエネルギーを吸い取ると、負エネルギー波の振幅は逆に増大します（イオン・イオン二流の電子 Landau 駆動モード）。
- **イオン温度 $`T_i`$ による安定化**　各イオンビームに熱広がり $`T_i`$ があると、ビーム自身のイオン Landau 減衰が競合します。月の $`X = 4`$ 条件（$`n_{\rm loc} = 0.0189\,n_0`$、$`V_b = 146.22\text{ km/s}`$、$`T_e = 12\text{ eV}`$）では、冷たいビーム（$`T_i = 0`$）で $`k\lambda_D \simeq 0.73`$（波長 **546.6 m**）に最大成長率 $`\gamma \simeq +8.01\text{ s}^{-1}`$ を持ち、$`T_i = 0.25\text{ eV}`$ で $`+6.28\text{ s}^{-1}`$、$`T_i \simeq 0.44\text{ eV}`$ 付近で成長率が 0 を横切り、$`T_i = 0.50\text{ eV}`$ では減衰（$`-2.37\text{ s}^{-1}`$、安定）になります（[実行例 `examples/wake_beams.py`](../../examples/wake_beams.py)）。

### 1D Vlasov ズームイン（`solve_wake_beam_vlasov`）

線形分散関係は「波が成長するか減衰するか」と「波長・成長率」を教えますが、「成長した波が何ボルトで頭打ち（飽和）になり、イオンビームをどう加熱・捕捉するか」は非線形計算でなければ分かりません。`solve_wake_beam_vlasov` は、指定した波数 $`k\lambda_D`$ の波長 $`\lambda = 2\pi\lambda_D / (k\lambda_D)`$ の整数倍（`wavelengths` 個、既定 1 波長）を周期箱 $`y \in [0, L)`$ として切り出し、イオンの 1D-1V Vlasov–Poisson 系を時間積分します。

1. **半ラグランジュ法による高精度位相空間輸送**　空間（周期境界）と速度に 6 点（5 次精度）の保存型 Lagrange 補間を用い、Strang 分割（半ステップ空間移流 → 電場加速 → 半ステップ空間移流）で数値粘性を抑えて微細な位相空間フィラメントを追跡します。
2. **電子 Landau 共鳴を含むスペクトル Poisson 解法**　`kinetic_electrons=True`（既定）では、各空間 Fourier モード $`m`$ の電位を、イオン密度擾乱と因果的 2 極 Hammett–Perkins Padé 電子応答（線形極限で Maxwell 電子の位相速度 $`\omega / k`$ における Landau 散逸を再現）から解きます。対照実験として `kinetic_electrons=False` を指定すると断熱 Boltzmann 電子応答になり、同じ超音速ビームで波が成長せず中立振動にとどまることを直接確認できます。
3. **得られる診断量**　基本モード振幅の指数適合から求めた実測成長率 `fitted_growth_rate_per_s` と振動数 `fitted_frequency_rad_s`（線形解 `solve_wake_beam_modes` と直接照合可能）、時間ごとの電位振幅 `potential_span_v`（最大値 `max_potential_span_v`）と静電場エネルギー密度 `field_energy_j_m3`、粒子数保存誤差 `mass_error`、および最終時刻の空間電位・密度とイオン位相空間分布 `final_ion_vdf_s_m4(y, v)` を返します。

例えば上の $`X = 4`$・$`k\lambda_D = 0.73`$（1 波長 546.6 m、2 波長箱 1.093 km）・$`T_i = 0.10\text{ eV}`$ の不安定条件を `end_time_s = 1.6` 秒まで解くと、初期の微小擾乱が線形理論どおりの成長率（線形 $`\gamma = +7.62\text{ s}^{-1}`$、Vlasov 実測 $`+7.43\text{ s}^{-1}`$）で指数成長したのち、電位の山谷差が **7.44 V** に達し、遅いビームモードの位相速度のまわりに陽子捕捉渦（phase-space hole / vortex）を作って非線形飽和します。同じ条件で `kinetic_electrons=False`（断熱 Boltzmann 電子）にすると成長率は 0 となり、波は増幅しません。

```python
from sheath_model import FieldLineWind, solve_wake_beam_modes, solve_wake_beam_vlasov

wind = FieldLineWind(1737.4e3, 8.7e6, 12.0, 468.0e3)
n_loc = 0.0189 * wind.density_m3
v_beam = 146.22e3

linear = solve_wake_beam_modes(wind, n_loc, v_beam, 0.10, [0.73])
zoom = solve_wake_beam_vlasov(wind, n_loc, v_beam, 0.10, 0.73, end_time_s=1.6, wavelengths=2)
print(f"linear gamma = {linear.growth_rate_per_s[0]:+.2f} /s, Vlasov fit = {zoom.fitted_growth_rate_per_s:+.2f} /s")
print(f"wavelength = {zoom.wavelength_m:.1f} m, saturation delta_phi = {zoom.max_potential_span_v:.2f} V")
```

[Fortran API](../fortran-api.md#field-line) ／ [Python API](../python-api.md#field-line) ／ [実行例 `examples/wake_beams.py`](../../examples/wake_beams.py)・[`examples/kinetic_wake.py`](../../examples/kinetic_wake.py)・[`examples/arrival_wake.py`](../../examples/arrival_wake.py)
