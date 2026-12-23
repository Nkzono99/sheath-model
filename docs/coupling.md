# 粒子シミュレータとの結合

このページでは、PIC や BEM などの粒子シミュレータの計算領域の上端面（**matching plane**）を、その上に広がる平面・定常の外部 1 次元シースへ接続するための **Fortran API** と、利用側が担う責務を説明します。外部シースには横流れモデル（既定）、遠方固定モデル（どちらも [第 7 節](#fixed-reservoir-coupling)）、Zhao モデル（第 2〜6 節）を使えます。

本ライブラリはシミュレータ固有の概念（粒子種 ID・メッシュ幾何・面積・超粒子重み・MPI 通信など）を持ちません。BEACH で採用されているほか、EMSES など任意の粒子シミュレータから同じ手順で利用できます。

## 目次

1. [結合の仕組みと 2 つの更新方式](#構成)
2. [基本ワークフロー（6 ステップ）](#結合の流れ)
3. [面上の境界条件を取り出して適用する](#面上の条件を取り出す)
   - [粒子の注入・反射・除去](#粒子の注入反射除去)
   - [場の境界条件](#場の境界条件)
4. [流出スペクトルから放出源を作る](#流出スペクトルから放出源を作る)
5. [更新方式 A：零電流での反復と checkpoint](#外部解を更新する)
6. [更新方式 B：電場と電流を合わせる候補選択](#combined-matching)
7. [横流れモデル・希薄波モデル・遠方固定モデルを外部解にする](#fixed-reservoir-coupling)
   - [横流れモデルの面の条件](#steady-coupling)
   - [希薄波モデルの面の条件](#rarefaction-coupling)
   - [表面の解から始める](#fixed-init-from-wall)
   - [前の解から始める](#fixed-start)
   - [方式 B（壁電位を指定した候補）](#fixed-combined)
8. [MPI での運用と利用側の責務](#mpi-での使い方)

---

<a id="構成"></a>

## 1. 結合の仕組みと外部モデル・更新方式

![結合の概念図。物体表面の上にシミュレータの計算領域、その上端の matching plane（外部モデルの z=0）、さらに外部シースと上流がある。外部モデルから面の条件を渡し、シミュレータから流出電子のエネルギー別流束を返して窓ごとに更新する。](figures/matching_plane_coupling.png)

> 左が領域の分担、右が観測窓ごとの弱連成ループの概念図です。位置・粒子数・矢印は縮尺を持ちません。

### 押さえるべき物理的な前提

- **matching plane**（外部モデルの $`z = 0`$）：シミュレータ計算領域の上端面です。外部モデルはこの面を平面境界とみなし、上方を 1 次元シースとして解きます（横流れモデルの面の条件は内層だけで決まり、シースより上の回復を決める日照面の幾何は入りません。希薄波モデルの面の条件も経過時間に依りません）。面より下の横方向構造が外部から見て一様とみなせる高さに配置してください。
- **電位基準**：上流（$`z \to \infty`$）が 0 V、面の電位 $`\phi_H`$ が外部根の境界電位です。シミュレータの電位基準が異なる場合は利用側でオフセット換算します。
- **放出電子の定義（重要）**：外部モデルにとって、**面を外向き（$`+z`$ 向き）に通過する電子は由来を問わずすべて放出電子** です。表面由来の光電子・二次電子だけでなく、**計算領域内で反射して面を外へ抜けた上流電子も含めます**。面より内側で表面へ戻った電子は足し戻しません（[検証記録](../outputs/boundary_validation_20260923/REPORT.md)）。
- **零電流と粒子種への配分**：$`J_z = 0`$ の外部根では、面へ入る上流電子を外部モデル側で吸収として数え、反射して面を出る電子を放出源に含めます（障壁を越える分が `escape`）。両者を合わせると面の正味電流収支と整合します。外部モデルは電子の由来を区別しないため、`emitted_escape_flux_m2_s` / `emitted_return_flux_m2_s` を各粒子種へどう配分するかは利用側で決めます（追跡で決まる二次電子・反射電子に観測値を充て、残りを光電子に割り当てると窓内でも電荷収支が閉じます）。
- **弱連成**：一定の観測期間（窓）に計測した流出から定常の外部解を解き直し、次の窓に適用します。外部解は各窓での定常解であり、結合ループの収束や動的安定性は保証しません。

### 外部モデルの選び方

| 外部モデル | 上流の扱い | 使う型 |
| --- | --- | --- |
| **横流れモデル**（既定） | 遠方の風の分布を固定し、シースの端に入ってくる電子を、磁化された準中性の外側を通して遠方の風へつなぐ | 遠方固定モデルと同じ型で、`fixed_reservoir_solver%closure` が既定の `'crossflow'` か `'crossflow_linear'`（[第 7 節](#steady-coupling)） |
| **希薄波モデル** | イオンの法線速さが音速より遅い面・負の面（低い太陽、夜側）。面は負で、イオンの希薄波が未擾乱のプラズマとシースをつなぐ | 遠方固定モデルと同じ型で、`fixed_reservoir_solver%closure` が `'rarefaction'`（[第 7 節](#rarefaction-coupling)） |
| **Zhao モデル** | 半無限の準中性上流。背景電子の規格化 $`N_e`$ を未知数として解く | `plasma_input`、`sheath_solver`、`sheath_matching_conditions`、`sheath_matching_iteration` |
| **遠方固定モデル** | 遠方の電子分布と密度を固定し、面の上に 0 V の上端を置く有限箱、または電子置換のある準中性の外側領域で閉じる | `fixed_reservoir_input`、`fixed_reservoir_solver`、`fixed_reservoir_matching_conditions`、`fixed_reservoir_matching_iteration`（[第 7 節](#fixed-reservoir-coupling)） |

手順・総称名・純関数は共通で、以下の第 2〜6 節は Zhao モデルの型で説明します。横流れモデル・希薄波モデル・遠方固定モデルでの違いは第 7 節にまとめています。

### 2 つの更新方式の選び方

| 方式 | 使う API | 特徴・使いどころ |
| --- | --- | --- |
| **方式 A：零電流（J=0）での反復** | `sheath_matching_iteration` | 観測した流出スペクトルから $`J_z = 0`$ の外部根を更新する標準方式。状態管理と checkpoint 機能付き（[第 5 節](#外部解を更新する)） |
| **方式 B：電場と電流を合わせる候補選択** | `matching_states_at` + `select_combined_matching_conditions` | 面の直下で測定した内側電場 $`E(H^-)`$ も合わせ、電場残差と電流残差の重み付き距離が最小の外部候補へ緩和更新する方式（[第 6 節](#combined-matching)）。横流れモデルでは、零電流解の外側を固定した候補から選ぶ（[第 7 節](#fixed-combined)） |

なお、利用側から $`E_H`$ を厳密に指定したい場合は、窓ごとに `solver%solve_prescribed_field` を呼んで `evaluate_matching_conditions` で条件を作ることもできます。

---

<a id="結合の流れ"></a>

## 2. 基本ワークフロー（方式 A の 6 ステップ）

1. 上流条件を `plasma_input` に設定し、初回の放出源（表面放出の半 Maxwell 源など）を `plasma%emission` に入れる。
2. `outer%initialize(plasma, solver, status, message)` で最初の外部根を解き、`outer%conditions()` で面上の条件を得る。
3. 観測窓の間、上端面に場と粒子の境界条件を課し、面を外向きに通過した電子を法線運動エネルギー $`K`$ [eV] の bin ごとに物理粒子数で集計する（反射処理の前に数える）。
4. 窓の終わりに集計を MPI で合算し、面の面積 [m²] と窓の長さ [s] で割って数流束にし、`observed_outflow_source` で bin 放出源を作る。
5. `outer%update(source, status, message)` で外部根を解き直す。成功時は新しい条件、失敗時は前の条件のまま 3 へ戻る。
6. checkpoint 時は `outer%write_state`、再開時は `outer%read_state` を呼ぶ。

横流れモデル・遠方固定モデルで面を表面から離して置く場合は、手順 2 で `initialize` の代わりに `initialize_from_wall` を使います（[表面の解から始める](#fixed-init-from-wall)）。

初期化から流出集計・更新・checkpoint 往復までを通しで実行できるサンプルが [example/matching_plane.f90](../example/matching_plane.f90) にあります。

```bash
fpm run --example matching_plane
```

---

<a id="面上の条件を取り出す"></a>

## 3. 面上の境界条件を取り出して適用する

`sheath_matching_conditions` は外部根が matching plane に課す条件一式を保持する型です。`outer%conditions()` で得るほか、任意の $`J_z = 0`$ 解または $`E_H`$ 指定解から直接生成できます。

```fortran
call evaluate_matching_conditions(input, root, plane, status, message)
```

`input` と `root` の組は、`sheath_equilibrium_input` + `sheath_equilibrium_result` または `prescribed_field_input` + `prescribed_field_result` のどちらにも対応します。探索は行わず、根の電位と $`N_e`$ を入力で再評価します（無効な根は `SHEATH_INVALID_ARGUMENT`、非有限・不正符号の流束は `SHEATH_NUMERICAL_FAILURE` で `valid = .false.`）。

### `sheath_matching_conditions` の成分

| 成分 | 単位・意味 |
| --- | --- |
| `valid`, `branch` | 有効な条件か、外部根の Type（`'A'` / `'B'` / `'C'`） |
| `plane_potential_v` | 面の電位 $`\phi_H`$ [V] |
| `plane_field_v_m` | 面のすぐ上の電場 $`E(H^+) = -d\phi/dz`$ [V/m]（A / B は正、C は負） |
| `electron_path_minimum_v` | 面と上流の間で面電位とは別に電子が越える電位 [V]（A は $`\phi_m`$、B / C は `0`） |
| `ion_path_maximum_v` | 同じくイオンが越える電位 [V]（常に `0`） |
| `electron_reservoir_density_m3`, `electron_temperature_ev`, `electron_drift_mps` | 上流電子 Maxwell 分布の規格化 $`N_e`$（全密度ではない）・温度・内向きドリフト |
| `ion_reservoir_density_m3`, `ion_entry_speed_mps`, `ion_temperature_ev` | 上流イオンの密度・内向き入口速度・温度 |
| `electron_inward_flux_m2_s`, `ion_inward_flux_m2_s` | 外部モデルで面へ入る電子・イオンの数流束 [m⁻² s⁻¹] |
| `emitted_outward_flux_m2_s`, `emitted_escape_flux_m2_s`, `emitted_return_flux_m2_s` | 放出源の外向き・脱出・戻りの数流束 [m⁻² s⁻¹] |
| `net_current_a_m2` | $`+z`$ 向きの通常電流 [A/m²]（$`J_z = 0`$ 根ではほぼ 0） |
| `upstream_negative_band_v`, `upstream_field_deficit_v_m` | 正ドリフト A / C で受理した上流帯 [V] と場の不足 [V/m]（それ以外は `0`） |

<a id="粒子の注入反射除去"></a>

### 粒子の注入・反射・除去

経路電位は、利用側が持つ面上の**局所電位** $`\phi_{\mathrm{loc}}`$ [V] と組み合わせて使います（外部プロファイル全体の最小・最大電位は `min(phi_loc, electron_path_minimum_v, 0)` と `max(phi_loc, ion_path_maximum_v, 0)` です）。以下では $`\phi_{e,\mathrm{path}} =`$ `electron_path_minimum_v`、$`\phi_{i,\mathrm{path}} =`$ `ion_path_maximum_v`、$`K`$ を法線運動エネルギー [eV] とします。

| 判定対象 | 到達・脱出の条件 | 面での法線エネルギー / 満たさないとき |
| --- | --- | --- |
| 上流の電子が面に届く | $`K_\infty \ge K_{\mathrm{acc},e} = -\min(\phi_{\mathrm{loc}}, \phi_{e,\mathrm{path}}, 0)`$ | 面でのエネルギー $`K = K_\infty + \phi_{\mathrm{loc}}`$ |
| 上流のイオンが面に届く | $`K_\infty \ge K_{\mathrm{acc},i} = \max(\phi_{\mathrm{loc}}, \phi_{i,\mathrm{path}}, 0)`$ | 面でのエネルギー $`K = K_\infty - \phi_{\mathrm{loc}}`$ |
| 面を外へ出た電子が上流へ抜ける | $`K \ge K_{\mathrm{esc},e} = \phi_{\mathrm{loc}} - \min(\phi_{\mathrm{loc}}, \phi_{e,\mathrm{path}})`$ | 満たさなければ同じ $`K`$ で面へ戻す（反射） |
| 面を外へ出たイオンが上流へ抜ける | $`K \ge K_{\mathrm{esc},i} = \max(\phi_{\mathrm{loc}}, \phi_{i,\mathrm{path}}) - \phi_{\mathrm{loc}}`$ | 満たさなければ面へ戻す |

これらのしきい値と局所電位に応じた上流電子数流束は、次の **純関数（`pure`）** で直接取得できます。

| 純関数 | 戻り値 |
| --- | --- |
| `plane_electron_access_energy_ev(conditions, phi_loc_v)` | 上流電子の到達下限エネルギー $`K_{\mathrm{acc},e}`$ [eV] |
| `plane_ion_access_energy_ev(conditions, phi_loc_v)` | 上流イオンの到達下限エネルギー $`K_{\mathrm{acc},i}`$ [eV] |
| `plane_electron_escape_threshold_ev(conditions, phi_loc_v)` | 流出電子の脱出しきい値 $`K_{\mathrm{esc},e}`$ [eV] |
| `plane_ion_escape_threshold_ev(conditions, phi_loc_v)` | 流出イオンの脱出しきい値 $`K_{\mathrm{esc},i}`$ [eV] |
| `plane_electron_inward_flux_m2_s(conditions, phi_loc_v, electron_mass_kg)` | 到達条件で制限した上流電子の数流束 [m⁻² s⁻¹]（温度または質量が 0 以下なら `NaN`） |

```fortran
! 面の局所電位 phi_loc_v での注入数流束と、流出電子の脱出／反射判定の例
k_acc_e = plane_electron_access_energy_ev(plane, phi_loc_v)
gamma_e_loc = plane_electron_inward_flux_m2_s(plane, phi_loc_v, plasma%electron_mass_kg)
k_esc_e = plane_electron_escape_threshold_ev(plane, phi_loc_v)

if (electron_normal_energy_ev >= k_esc_e) then
  ! 上流へ脱出（計算領域から除去）
else
  ! 外部シースで折り返して同じ法線エネルギーで面へ戻す
end if
```

- **上流電子の注入サンプリング**：内向きドリフト Maxwell 分布 $`g(a) \propto e^{-(a - u)^2}`$ を $`K_\infty \ge K_{\mathrm{acc},e}`$ の範囲に制限し、流束重み付けして法線速度を標本化します。その数流束が `plane_electron_inward_flux_m2_s` であり、$`\phi_{\mathrm{loc}} = \phi_H`$ では `plane%electron_inward_flux_m2_s` に一致します。
- **接線速度・イオン**：外部モデルは法線方向のみを定めるため、接線速度分布は利用側で与えます。温かいイオンは流体モデルで速度分布を持たず、冷たいイオンは入口速度ビームです。また外部モデルは外向きイオンを含まないため、面を外へ出るイオンが無視できない状況は適用外です。

<a id="場の境界条件"></a>

### 場の境界条件

面の平均電位を `plane_potential_v` に固定する **Dirichlet 条件** と、法線電場を `plane_field_v_m` に合わせる **Neumann 条件** の 2 通りがあります（面に面電荷がなければ $`E(H^-) = E(H^+)`$）。どちらを課し、残る量や流束を整合診断に使うかは利用側で設計します。

---

<a id="流出スペクトルから放出源を作る"></a>

## 4. 流出スペクトルから放出源を作る

面を外向きに通過した電子の法線運動エネルギー $`K`$ [eV] をヒストグラム集計し、bin 放出源（`emission_source`）へ変換する補助 API です。平均エネルギーだけの半 Maxwell 分布へ縮約しないため、計算領域内の加速や電位極小で変形したスペクトル形状がそのまま外部シースへ伝わります。

| 手続き・定数 | 意味 |
| --- | --- |
| `LOG_ENERGY_DEFAULT_LOWEST_EV`, `LOG_ENERGY_DEFAULT_DECADES`, `LOG_ENERGY_DEFAULT_BINS_PER_DECADE`, `LOG_ENERGY_DEFAULT_BINS` | 既定対数格子の定数：下端 `1e-3` eV（1 meV）、`6` decade（1 keV まで）、`24` bin/decade、計 `145` bin。固定長配列の宣言に利用可能 |
| `log_energy_edges([lowest_edge_ev, decades, bins_per_decade])` | 先頭 bin `[0, lowest)` と対数 bin の境界配列 [eV] を返す。不正引数では空配列 |
| `log_energy_bin_count([decades, bins_per_decade])` | `log_energy_edges` が作る bin 数（`decades * bins_per_decade + 1`）。不正引数では `0` |
| `log_energy_bin(energy_ev [, lowest_edge_ev, decades, bins_per_decade])` | 境界配列を作らず $`O(1)`$ で bin 番号を返す（`energy_bin(log_energy_edges(...), energy_ev)` と厳密一致）。粒子通過ごとの集計向き |
| `energy_bin(edges_ev, energy_ev)` | 任意の昇順境界配列に対する bin 番号。範囲外・`NaN` は端の bin、bin なしは `0` |
| `call observed_outflow_source(edges_ev, flux_m2_s, source, status, message)` | bin ごとの外向き数流束 [m⁻² s⁻¹] から `emission_source` を構築。両端の空 bin は自動で除き、内部の空 bin は残す |

`flux_m2_s` は有限・非負かつ合計が正である必要があります（満たさない場合は `SHEATH_INVALID_ARGUMENT`）。bin の定義は任意で、`log_energy_*` を使わずに独自のエネルギー格子を渡すこともできます。

```fortran
! 既定の対数格子（145 bin）で粒子通過を O(1) 集計し、放出源を作る例
real(dp) :: weight(LOG_ENERGY_DEFAULT_BINS)
real(dp), allocatable :: edges(:)
type(emission_source) :: source

weight = 0.0_dp
! --- 観測窓内の通過ループ ---
! b = log_energy_bin(energy_ev)
! weight(b) = weight(b) + particle_weight

! --- 窓の終わり（MPI なら weight を全ランクで合算後）---
edges = log_energy_edges()
call observed_outflow_source(edges, weight / (area_m2 * duration_s), source, status, message)
```

---

<a id="外部解を更新する"></a>

## 5. 更新方式 A：零電流での反復と checkpoint（`sheath_matching_iteration`）

`sheath_matching_iteration` は、現在受理している $`J_z = 0`$ 外部根と放出源を保持し、観測窓ごとに更新するオブジェクトです。上流の `plasma` と `solver` 設定は利用側の設定とみなし、状態には保存せず `initialize` と `read_state` で毎回渡します。

| 型束縛手続き | 意味 |
| --- | --- |
| `outer%initialize(plasma, solver, status, message [, branch, initial_order])` | `plasma%emission` を初回源として最初の外部根を解く。`branch` は `'auto'`（既定）/`'A'`/`'B'`/`'C'`、`initial_order` は `auto` 初回順（`'ABC'` の並べ替え、既定 `'ABC'`） |
| `outer%update(source, status, message)` | 新しい放出源で解き直す。**失敗した場合は直前の放出源・根・条件をそのまま保持**し、`status`/`message` に理由を返す |
| `outer%conditions()` | 受理済みの `sheath_matching_conditions`（初期化前は `valid = .false.`） |
| `outer%source()` | 受理済みの `emission_source` |
| `outer%accepted_solves()` | 初回を含む受理済み求解回数（`integer(i32)`） |
| `outer%relative_change()` | 最後に受理した更新での「外向き数流束の相対変化」と「平均法線エネルギーの相対変化」の大きい方 |
| `outer%write_state(unit, status, message)` | 状態を `unformatted` の `unit` へ書き出す |
| `outer%read_state(unit, plasma, solver, status, message)` | `write_state` で書いた状態を、渡した `plasma` と `solver` で復元する |

- **Type の試行順**：`branch` を明示するとその Type のみ試します。`'auto'` では初回に `initial_order` 順（例：低太陽高度で C から始めたい場合は `initial_order = 'CAB'`）、更新では「現在の Type を先頭、残りを A, B, C 順」に現在の根を初期値として試します。この継続順は数値的な選択であり、動的安定性の選択ではありません。
- **上流帯の設定**：正ドリフト A / C を許容する場合は、`solver%search` に `upstream_band_tolerance` または `upstream_field_floor_v_m` を設定して渡します。
- **`message` 長**：試行した各 Type の失敗理由を連結するため、512 文字程度を推奨します。
- **収束判定と失敗時対応**：`relative_change()` のしきい値、更新間隔、`update` 失敗時に前条件で継続するか停止するかは利用側が決めます。

### checkpoint（`write_state` / `read_state`）

- `write_state` は版番号・`branch` 方針・根の Type／電位／$`N_e`$・受理回数・相対変化・放出源を書き出します（`plasma` と `solver` は書きません）。`unit` のアクセス方式は `stream` / `sequential` のどちらも可で、開閉・位置管理は利用側が行います。
- `read_state` は保存した放出源と渡した `plasma` を用いて、**保存した Type だけ**を保存した根を初期値に解き直します。別の Type への自動フォールバックは行わず、再現できない場合や版不一致はエラーになります。再開時は checkpoint 作成時と同じ `plasma`・`solver` を渡してください。

---

<a id="combined-matching"></a>

## 6. 更新方式 B：電場と電流を合わせる候補選択

接合面に面電荷を置かない場合、面の直下で観測した内側電場 $`E(H^-)`$ と外部解の電場 $`E(H^+)`$ が一致し、かつ正味電流 $`J_z = 0`$ となる状態が目標です。

![接合候補の選択の模式図。左で規格化した電場残差と電流残差が原点に最も近い候補を目標にする。右で前の電位から提案電位を作り、目標と同じ Type の候補を採用する。](figures/matching_selection_schematic.png)

> 左が各候補の規格化残差、右が同じ候補を面電位 $`\phi_H`$ 軸上に並べた図です。目標（Target）が Type B のため、前の電位から緩和・上限適用した提案電位（Proposal）に最も近い Type B 候補を採用（Selected）します。

### 手順と目的関数

1. **候補の列挙（`matching_states_at`）**：前の面電位を含む電位格子を用意し、各電位 $`\phi_H`$ で最新の放出源を持つ `plasma_input` から接続可能な外部候補（$`\phi_H`$ の符号に応じた B または C、および上流接続を満たす A）を列挙します。
2. **目標の決定と緩和選択（`select_combined_matching_conditions`）**：全電位の候補を 1 つの配列にまとめて渡し、規格化残差

```math
S_i = \sqrt{\left(\frac{E_i(H^+) - E(H^-)}{\sigma_E}\right)^2 + \left(\frac{J_i / (e\Gamma_{i,\mathrm{in}})}{\sigma_J}\right)^2}
```

   が最小となる候補を `target_index` とします。次に、前の面電位 $`\phi_{\mathrm{prev}}`$ から目標電位までの差に緩和係数 `relaxation` を掛け、上限 `max_step_v` を適用した提案電位 $`\phi_{\mathrm{prop}}`$ を作ります。目標と**同じ Type** の候補のうち

```math
\lvert \phi_{H,i} - \phi_{\mathrm{prop}} \rvert + 10^{-3}\,\lvert \phi_{e,\mathrm{path},i} - \phi_{e,\mathrm{path},\mathrm{target}} \rvert
```

   が最小の候補を `selected_index` として返します（同点は配列先頭側を優先。上限は提案電位に適用するため、採用電位には離散格子への丸めが入ります）。
3. **採用**：`status == SHEATH_OK` を確認し、`candidates(selected_index)` を次の窓の条件に使います。

### 手続きと引数一覧

#### `matching_states_at`

```fortran
call matching_states_at(input, plane_potential_v, candidates, status, message &
    [, minimum_gaps_v, search])
```

| 引数 | 制約・意味 |
| --- | --- |
| `input` | 最新の放出源を含む `plasma_input` |
| `plane_potential_v` | 試行する面電位 $`\phi_H`$ [V]（有限値） |
| `candidates(:)` | `type(sheath_matching_conditions), allocatable, intent(out)`。候補なしは長さ 0・`SHEATH_NO_PHYSICAL_SOLUTION` |
| `minimum_gaps_v(:)` | （省略可）Type A の極小を走査する $`\min(\phi_H, 0) - \phi_m`$ [V] の正・厳密増加・2 点以上の配列。既定は 0.1 mV〜$`\sqrt{10}`$ V の対数 33 点 |
| `search` | （省略可）`sheath_search_options`。正ドリフト A / C の上流帯許容値などを指定（既定は厳密判定） |

#### `select_combined_matching_conditions`

```fortran
call select_combined_matching_conditions(candidates, previous, inner_field_v_m, &
    sigma_field_v_m, sigma_current, relaxation, max_step_v, &
    selected_index, target_index, status, message)
```

| 引数 | 制約・意味 |
| --- | --- |
| `candidates(:)` | 全電位から集めた `sheath_matching_conditions` の配列 |
| `previous` | 前の窓の有効な `sheath_matching_conditions`（`previous%valid` 必須） |
| `inner_field_v_m` | 面の直下で測定した内側電場 $`E(H^-)`$ [V/m] |
| `sigma_field_v_m` | 電場不確かさの尺度 $`\sigma_E`$ [V/m]（正） |
| `sigma_current` | 無次元電流 $`J / (e\Gamma_{i,\mathrm{in}})`$ の尺度 $`\sigma_J`$（正） |
| `relaxation` | 緩和係数（`0 < relaxation <= 1`） |
| `max_step_v` | 1 回の提案電位変化量の上限 [V]（非負。`0` で上限無効化） |
| `selected_index`, `target_index` | 採用候補・目標候補の 1 始まり添字（見つからない場合は `0`） |

### 呼び出し例

```fortran
program combined_matching_example
  use sheath_model
  implicit none
  type(plasma_input) :: plasma
  type(sheath_matching_conditions) :: previous
  type(sheath_matching_conditions), allocatable :: at_phi(:), all_candidates(:)
  integer(i32) :: status
  integer :: k, sel, tgt
  real(dp) :: phi
  character(len=256) :: message

  plasma%electron_drift_mps = 0.0_dp
  plasma%emission = maxwellian_emission(55.42562584220407e6_dp, 2.2_dp)

  allocate (all_candidates(0))
  do k = 0, 20
    phi = 2.0_dp + 0.2_dp*real(k, dp)
    call matching_states_at(plasma, phi, at_phi, status, message)
    if (status == SHEATH_OK) all_candidates = [all_candidates, at_phi]
  end do

  ! ここでは例として先頭候補を前状態とし、観測内側電場 1.62 V/m に向かって選択する
  previous = all_candidates(1)
  call select_combined_matching_conditions( &
      candidates=all_candidates, previous=previous, &
      inner_field_v_m=1.62_dp, sigma_field_v_m=0.05_dp, sigma_current=0.05_dp, &
      relaxation=0.5_dp, max_step_v=0.5_dp, &
      selected_index=sel, target_index=tgt, status=status, message=message)
  if (status /= SHEATH_OK) stop 1
  print '(a,a,2f10.4)', 'Selected Type ', all_candidates(sel)%branch, &
      all_candidates(sel)%plane_potential_v, all_candidates(tgt)%plane_potential_v
end program combined_matching_example
```

電位格子の分担・収集、内側電場と不確かさの推定、更新間隔、選択状態の保存は利用側で管理します。検証テストは [test/test_matching.f90](../test/test_matching.f90) にあります。

> **実測の目安**：この閉じ方を用いた EMSES の準 1 次元柱（4 × 4 セル）では、matching plane を極小の 2.5 m 下からシースの外（約 10 $`\lambda_D`$）まで動かしても、面電位は単体解と 0.01〜0.05 V で一致しました。シース外では $`E(H^+)`$ が小さくなるため、差は $`E(H^-)`$ の窓平均雑音に敏感になります。

---

<a id="fixed-reservoir-coupling"></a>

## 7. 横流れモデル・希薄波モデル・遠方固定モデルを外部解にする

[横流れモデル](model/steady/index.md#steady-connection) と [遠方固定モデル](model/fixed/index.md#fixed-reservoir) は、遠方の電子分布と密度を固定したまま外部シースを解きます。Zhao モデルのように $`N_e`$ を調整しないため、上流の電子分布を観測値などで決めたい場合に使います。[希薄波モデル](model/rarefaction/index.md#rarefaction-model) は、同じ遠方の風で、イオンの法線速さが音速より遅い面と負の面を受け持ちます。どれも `fixed_reservoir_*` の型を使い、閉じ方を `fixed_reservoir_solver%closure` で選びます。

| `closure` | 外部モデル | 枝 |
| --- | --- | --- |
| `'crossflow'`（既定） | 横流れモデルの内層。端に入ってくる電子の軌道を未擾乱の風までたどる（`solve_crossflow_layer` の `exterior = 'nonlinear'`。[端の条件](model/steady/inner-layer.md#steady-edge-condition)） | `A` / `B` / `C` |
| `'crossflow_linear'` | 同じ内層で、端の条件を外側の定常な線形応答にしたもの（`exterior = 'linear'`。`solve_crossflow_sphere` / `solve_crossflow_disk` の内層と同じ） | `A` / `C` |
| `'rarefaction'` | 希薄波モデル。イオンの希薄波の下のシースに面を置く（`solve_rarefaction_sheath`。[希薄波モデルの面の条件](#rarefaction-coupling)） | `A` / `C` |
| `'presheath'` | 無衝突シースの外に電子置換のある準中性の外側領域。置換則は `presheath_replacement`（[置換則](model/fixed/replacement.md#置換則)）。数を保存する置換（`'conserving'`）は零電流の面の解だけを持ち、方式 B の候補の列挙（`matching_states_at`）では `SHEATH_INVALID_ARGUMENT` | `A` / `B_out` / `B_nw` / `C` |
| `'finite_column'` | 面から高さ `height_m` に 0 V の上端を置く有限箱 | `A` / `B` / `C` |

版 0.6 までの名前 `'steady'`・`'steady_linear'` も `'crossflow'`・`'crossflow_linear'` として受け付けますが、非推奨で、将来の版で削除します。結果の `closure` には新しい名前が入ります。

基本ワークフロー（[第 2 節](#結合の流れ)）と放出源の作り方（[第 4 節](#流出スペクトルから放出源を作る)）は同じです。初期化から更新・checkpoint 往復までのサンプルが [example/fixed_matching_plane.f90](../example/fixed_matching_plane.f90) にあります（引数で閉じ方を選びます。既定は `crossflow`）。

```bash
fpm run --example fixed_matching_plane
fpm run --example fixed_matching_plane -- presheath
```

既定の閉じ方では、最初の面の解は Type A（面電位 3.912 V、$`E(H^+) = 8.07`$ V/m、経路の最低電位 −4.324 V）で、流束を 9 割・温度を 2.0 eV にした流出で更新すると面電位は 2.855 V になります。`crossflow_linear` を渡すと最初の面電位は 3.787 V です。希薄波モデルの閉じ方の例は別の実行例 [example/rarefaction_matching_plane.f90](../example/rarefaction_matching_plane.f90) にあります（[希薄波モデルの面の条件](#rarefaction-coupling)）。

### Zhao モデルとの対応

| 役割 | Zhao モデル | 横流れモデル・希薄波モデル・遠方固定モデル |
| --- | --- | --- |
| 上流と放出源 | `plasma_input` | `fixed_reservoir_input`（[Fortran API](fortran-api.md#fixed-reservoir-input)） |
| 数値設定 | `sheath_solver` | `fixed_reservoir_solver`（`closure` で閉じ方を選ぶ） |
| 面上の条件 | `sheath_matching_conditions` | `fixed_reservoir_matching_conditions` |
| 条件の生成 | `evaluate_matching_conditions(input, root, ...)` | 同じ総称名。`root` は `inner_layer`（`solve_crossflow_layer` の結果。閉じ方の名前は `exterior` が `'nonlinear'` なら `'crossflow'`、`'linear'` なら `'crossflow_linear'`）、`finite_column_result`、`presheath_result` のどれか。希薄波モデルでは `input` が `rarefaction_input`、`root` が `rarefaction_sheath` |
| 方式 A | `sheath_matching_iteration` | `fixed_reservoir_matching_iteration`（型束縛手続きは同じ） |
| 方式 B | `matching_states_at(input, phi, ...)` | `matching_states_at(reservoir, solver, phi, ...)`。選択は同じ総称名。横流れモデルの閉じ方では、外側を固定する零電流の条件を `frozen` に渡す |
| 到達・脱出の判定 | `plane_*` の純関数 | 同じ総称名。追加で `plane_electron_reflection_threshold_ev` |

### 条件型の違い（`fixed_reservoir_matching_conditions`）

面電位・面電場・経路電位・流束・電流の成分は [第 3 節](#面上の条件を取り出す) と同じ名前・単位です。違うのは次の成分です。

| 成分 | 単位・意味 |
| --- | --- |
| `closure`, `branch` | 閉じ方（`'crossflow'` / `'crossflow_linear'` / `'rarefaction'` / `'presheath'` / `'finite_column'`、16 文字）と枝（5 文字） |
| `electron_path_minimum_v` | 面と遠方の間で電子が越える最低電位 [V]。外側領域付きでは 0 V、外側領域の最低電位、`A`・`B_out` の谷のうち最も低いもの（谷が正の `A` では 0 V）。有限箱では `A` の谷、他は 0 V。横流れモデルでは面と端の間の最低電位（`A` の谷、`B` では端、`C` では面）で、0 V で切らない。希薄波モデルでは `A` で谷の電位、`C` で 0 V（面が最低で、面より上に電子の障壁はない） |
| `electrons(:)`, `electron_mass_kg` | 遠方の電子成分と電子質量（Zhao モデルの $`N_e`$・温度・ドリフトの代わり）。希薄波モデルでは、ドリフトを 0 にし、密度に倍率（`electron_normalization`）を掛けた成分 |
| `ion_entry_potential_v` | イオンの流体が入口の密度 `ion_reservoir_density_m3` と速さ `ion_entry_speed_mps` を持つ場所の電位 [V]。希薄波モデルでは波の下端（シースの端）の電位で、密度と速さもその端の値。ほかの閉じ方では 0（遠方） |
| `electron_reflection_potential_v` | 面を出た電子のうち、そのまま戻る電子の最も低い折り返し電位 [V]（外側領域付きの `A` は谷、`B_out`・`B_nw` は準中性域の端、他は経路の最低電位） |
| `emitted_reflected_flux_m2_s` | 戻る放出電子 `emitted_return_flux_m2_s` のうち、変化せずに戻る分 [m⁻² s⁻¹] |
| `exterior_inward_energy_edges_ev(:)`, `exterior_inward_flux_m2_s(:)` | 横流れモデルで、端から壁へ向かう電子の全分布を、遠方の風を 0 V とする全エネルギー $`E = K - \phi`$（$`K`$ はその位置の法線運動エネルギー）の bin 境界 [eV] と bin ごとの数流束 [m⁻² s⁻¹] で表した表。先頭の境界は端の $`-\phi_d`$。`matching_states_at` の候補は、外側を固定した零電流解の表をそのまま持つ。ほかの閉じ方では空（[横流れモデルの面の条件](#steady-coupling)） |
| `replaced_return_energy_edges_ev(:)`, `replaced_return_flux_m2_s(:)` | 外側領域で置換されて面へ戻る電子の遠方エネルギー $`E`$ の bin 境界 [eV] と bin ごとの数流束 [m⁻² s⁻¹]。境界は解の `replaced_return_energy_ev`、流束は `replaced_return_bin_flux_m2_s` そのもの。面での法線エネルギーは $`K = E + \phi_{\mathrm{loc}}`$。置換がなければ空 |

上流の帯の成分（`upstream_negative_band_v` など）はありません。`plane_electron_inward_flux_m2_s(conditions, phi_loc_v, electron_mass_kg)` は、遠方固定モデルでは電子成分ごとの到達流束の和で、`electron_mass_kg` が 0 以下なら条件に保存した質量を使います。注入では各成分の壁向き半分を $`K_\infty \ge K_{\mathrm{acc},e}`$ に制限して標本化します。横流れモデルでは端の分布の表を使います（次節）。

<a id="steady-coupling"></a>

### 横流れモデルの面の条件

横流れモデルの閉じ方では、面の条件は内層（壁から準中性域の端まで）だけで決まります。`initialize` は面を表面（内層の壁）とみなした零電流解を `solve_crossflow_layer` と同じ計算で解き（`'crossflow'` は端の条件 `'nonlinear'`、`'crossflow_linear'` は `'linear'`）、面電位・面電場・経路の最低電位・流束を内層の壁と谷から取ります。内層は天体の大きさにも横流れの速さにも依らないので、ソルバーに幾何の設定はありません。球や円板の幾何が決めるのは面よりずっと上（月半径の程度の高さ）の回復で、面の条件には入りません。

接合面の流出を測定した場合は、法線運動エネルギーの区間ごとに数えた流束を `observed_outflow_source` で放出源に変換し、`update` に渡します。端から風までの電位も必要なら、同じ放出源を `input%emission` として [非線形の外側](fortran-api.md#steady-connection) を別に解けます。この追加計算には外側の準中性と圧力の残差の検査があり、面の条件が得られても外側のプロファイルが得られない場合があります。

- **入ってくる電子**：外側の電場を受けて変わった端の分布から入ります。遠方の Maxwell 分布の半分ではありません。条件の `exterior_inward_energy_edges_ev` と `exterior_inward_flux_m2_s` がその表で、障壁（谷）の速さが bin の境界になっています。位置 $`\phi_{\mathrm{loc}}`$ に届くのは $`E \ge K_{\mathrm{acc},e} = -\min(\phi_{\mathrm{loc}}, \phi_{\mathrm{path}})`$ の電子で（`plane_electron_access_energy_ev`。横流れモデルでは 0 V で切らない）、到達流束 `plane_electron_inward_flux_m2_s` は表のうちこのエネルギー以上の和です（境界をまたぐ bin は $`E`$ について一様として按分）。注入では、この範囲の bin を流束に比例して選び、bin の中で $`E`$ を一様に取り、法線エネルギー $`K = E + \phi_{\mathrm{loc}}`$ で入れます。
- **出ていく電子**：置換がないので、[第 3 節](#粒子の注入反射除去) と同じ 2 区分です（`plane_electron_reflection_threshold_ev` は `plane_electron_escape_threshold_ev` に等しい）。
- **枝**：1 つの放出源に返す零電流の根は 1 つ（受理された最初の根）です。`'crossflow'` では `A`、`B`、`C` のどれか、`'crossflow_linear'` では `A` か `C` です。`branch` は `'auto'`（既定）とこれらの枝名を受け付け、枝を明示して根が違う枝なら `SHEATH_NO_PHYSICAL_SOLUTION` です。閉じ方にない枝名は `SHEATH_INVALID_ARGUMENT` です。
- **Type B の根**：風が冷たいと、面が最高電位で端へ単調に下がる `B` になります（[Type B](model/steady/inner-layer.md#steady-type-b)）。経路の最低電位は端の電位で、面電場は正です。面を出た放出電子のうち、面と端の電位差を越えたものは抜けた電子として除去します。その一部は外側で向きを変えて戻ってきますが、戻ってきた電子は入ってくる電子の表の最も低い bin に入っているので、注入・反射・除去の手順は `A`・`C` と同じです。零電流は、表の全流束（風の電子と戻ってきた放出電子）と、抜けた放出電子・イオンの流束でつり合います。`A` と `B` の境のすぐ近くでは、戻る電子のない `B`（表は風の電子だけ。[形の判定](model/steady/inner-layer.md#steady-branch-decision)）が根になります。根を最初から 1 回解く時間は、条件によって 0.1〜2 s です（release・1 コア）。上流条件が少しずつ変わる計算では、[前の解から始める](#fixed-start) と短くなります。
- **解けない入力**：`'crossflow'` の Type B は、風が冷たい側に解ける下限があり（[Type B の制約](model/steady/inner-layer.md#steady-type-b)）、`'crossflow_linear'` には Type B がありません。そこでは `SHEATH_NO_PHYSICAL_SOLUTION` か `SHEATH_NUMERICAL_FAILURE` です。遠方の風は中性・電流 0 の Maxwell 成分の和である必要があります（[適用範囲](model/steady/index.md#steady-limits)）。
- **面電位を指定した候補**：零電流の根は面電位を 1 つに決めます。面電位を指定した候補が要る方式 B では、`matching_states_at` が、零電流解の外側を固定したまま内層だけを指定した電位で解いた状態を返します（[方式 B](#fixed-combined)）。Type B の根の外側は固定できないので、根が `B` になる条件では方式 A（零電流の根への反復）を使います。

<a id="rarefaction-coupling"></a>

### 希薄波モデルの面の条件

[昼夜の自動切り替え](model/diurnal.md)が扱うのは単独の浮遊解です。`diurnal` という閉じ方はありません。補間した境界量は入射分布や反射条件を与えないため、結合には以下の面の条件を使います。

閉じ方 `'rarefaction'` は、面を希薄波モデルの壁とみなして解きます（[希薄波モデル](model/rarefaction/index.md#rarefaction-model)）。太陽が低い面や夜側の面で、面の上に来るイオンの法線速さが音速より遅いか負のときに使います。零電流の解では、単調な `C` と、面の外側に電位の谷がある `A` を区別します。`auto` は半 Maxwell 放出でも観測した bin 放出源（`observed_outflow_source`）でも、単調解がなければ[空間電荷制限解](model/rarefaction/night.md)を試します。単独の夜側計算で使える κ 成分と、入射流束から求める二次電子放出はこの閉じ方に含みません。

- **入力**：横流れモデルと同じ `fixed_reservoir_input` です。電子は Maxwell 成分に限り、密度の和がイオンの密度に等しいこと（相対 $`10^{-12}`$ 以内）が必要です。`ion_entry_speed_mps` は符号つきの法線速さで、0 でも負でもかまいません。電子成分の法線ドリフトは受け取りますが使いません（横流れモデルの入力をそのまま渡して、閉じ方の名前だけで切り替えられます）。放出源は、流束が 0 でもかまいません（暗い面）。
- **入ってくる電子**　`electrons(:)` は法線ドリフトを除き密度を規格化した Maxwell 成分です。面に届くには、遠方の法線エネルギー [eV] が経路の最低電位 [V] の符号を反転した値以上である必要があります。`A` では谷から面までの電位上昇分を面での法線エネルギーに加えます。
- **出ていく電子**　`C` では面が最低電位なので全て抜けます。`A` では面と谷の電位差に相当する法線エネルギーに満たない電子が戻ります。反射と脱出のしきい値は同じです。流出を集計するときは反射前の全通過を数え、電流の計算には脱出流束を使います。
- **イオン**：イオンは遠方からではなく、波の下端（シースの端）から来る流体です。条件の `ion_reservoir_density_m3` と `ion_entry_speed_mps` は端の密度と速さ、`ion_entry_potential_v` は端の電位で、流束は `ion_inward_flux_m2_s` です。局所電位 $`\phi_{\mathrm{loc}}`$ の位置でのイオンの法線エネルギーは $`m_i u^2/(2e) + \phi_{\mathrm{entry}} - \phi_{\mathrm{loc}}`$ [eV]（$`u`$ は端の速さ）です。法線速さが負の面でも、面に入るイオンは壁向きです。
- **面電位を指定した候補**：`matching_states_at` は、指定した面電位での単調解（[壁電位を指定した解](model/rarefaction/sheath.md#rarefaction-at-wall)）を 1 つ返します。端と波は面電位に追従するので、`seed` と `frozen` は受け付けません（`SHEATH_INVALID_ARGUMENT`）。0 V 以上の面電位と、イオンが面の上で音速に達しない面電位には候補がありません。
- **制約**　`C` 指定時と方式 B（`matching_states_at`）は単調解に限ります。`C` 指定で谷が必要な条件、または `A` 指定で単調解になる条件では `SHEATH_NO_PHYSICAL_SOLUTION` が返ります。`B` の指定、κ 成分、中性でない風は `SHEATH_INVALID_ARGUMENT` です。
- **横流れモデルとの切り替え**：切り替えの目安は法線マッハ数 1 です（[使い分け](model/rarefaction/index.md#rarefaction-day-night)）。閉じ方が違う状態は checkpoint から読めず、方式 B は前の状態と閉じ方が違う候補を使わないので、切り替えるときは新しい閉じ方で `initialize`（または `initialize_from_wall`）からやり直します。切り替えの点で 2 つのモデルの面電位は一致しません（月の既定の太陽風で約 1 V）。

実行例 [example/rarefaction_matching_plane.f90](../example/rarefaction_matching_plane.f90) は、月の太陽風（8.7 cm⁻³、12 eV、468 km/s）で、夜側 10° の暗い面の条件、観測した流出での更新、太陽高度 2° の表面とその 10 m 上の面を順に出力します。

```bash
fpm run --example rarefaction_matching_plane
```

| 場面 | 面電位 [V] | $`E(H^+)`$ [V/m] | イオンの入口の電位 [V] | 面に入るイオン [m⁻² s⁻¹] | 抜ける放出電子 [m⁻² s⁻¹] |
| --- | --- | --- | --- | --- | --- |
| 夜側 10°、暗い面 | −74.88 | −0.291 | −40.66 | 9.83 × 10⁹ | 0 |
| 同じ面、流出 2 × 10¹⁰ m⁻² s⁻¹（12 eV）を観測して更新 | −61.57 | −0.197 | −40.63 | 9.82 × 10⁹ | 2.00 × 10¹⁰ |
| 太陽高度 2°、表面（光電子あり） | −23.23 | −0.659 | −6.19 | 1.76 × 10¹¹ | 5.54 × 10¹¹ |
| 同じ表面の 10 m 上の面（`initialize_from_wall`） | −17.70 | −0.453 | −6.19 | 1.76 × 10¹¹ | 9.82 × 10¹¹ |

最後の行では、面の放出源が、表面の光電子に、面を下向きに通って面と表面の間で跳ね返った風の電子を加えたものになるので、抜ける電子が表面より多くなります。

<a id="fixed-reflection"></a>

### 流出電子の 3 区分

面を外へ出た電子は、法線エネルギー $`K`$ で 3 つに分けます。$`K_{\mathrm{refl}} =`$ `plane_electron_reflection_threshold_ev(plane, phi_loc_v)`、$`K_{\mathrm{esc}} =`$ `plane_electron_escape_threshold_ev(plane, phi_loc_v)` です。

| 法線エネルギー | 扱い |
| --- | --- |
| $`K \le K_{\mathrm{refl}}`$ | 無衝突シース内で折り返す。同じ $`K`$ で面へ戻す（反射） |
| $`K_{\mathrm{refl}} < K < K_{\mathrm{esc}}`$ | 外側領域で折り返して置換される。計算領域から除き（外部モデルが吸収）、代わりに `replaced_return_*` の表のスペクトルで注入する |
| $`K \ge K_{\mathrm{esc}}`$ | 遠方へ脱出する。計算領域から除く |

置換が起きるのは外側領域付きの谷が正の `A`、`B_out`、`B_nw` だけです。他の枝、横流れモデル、希薄波モデルでは $`K_{\mathrm{refl}} = K_{\mathrm{esc}}`$ となり、[第 3 節](#粒子の注入反射除去) の 2 区分と同じです。流出の集計（[第 4 節](#流出スペクトルから放出源を作る)）では、除く電子も含めてすべての外向き通過を反射処理の前に数えます。

```fortran
k_refl = plane_electron_reflection_threshold_ev(plane, phi_loc_v)
k_esc = plane_electron_escape_threshold_ev(plane, phi_loc_v)
if (electron_normal_energy_ev <= k_refl) then
  ! 同じ法線エネルギーで面へ戻す
else
  ! 計算領域から除く（k_esc 未満なら置換分として表のスペクトルで注入する）
end if
```

### 方式 A（`fixed_reservoir_matching_iteration`）

型束縛手続きと失敗時の扱いは [第 5 節](#外部解を更新する) と同じです（`initialize(reservoir, solver, ...)`、`read_state(unit, reservoir, solver, ...)`）。

- **`start`**：上流条件を少しずつ変えて初期化し直すときに、前の反復を渡せます（[前の解から始める](#fixed-start)）。
- **`branch`**：`'auto'`（既定）または閉じ方の枝の 1 つ。明示した枝だけを試します。横流れモデルと希薄波モデルは放出源ごとに 1 回解き、根の枝を確かめます。
- **初回の試行順（`auto`）**：`initial_order` に枝名を空白区切りで渡せます（例：`'B_out B_nw A C'`）。省略時は、有限箱では `solve_finite_column` の既定の探索（0 V で全放出が脱出するなら `C`、そうでなければ `B` の単調解を試し、箱の高さに届かなければ谷のある `A`）、外側領域では `solve_presheath` の `'auto'` と同じ順（[試す順](model/fixed/branches.md#presheath-branches)）です。
- **更新**：現在の枝を先頭に、それと連続につながる枝を次に試し、残りを続けます。負の面では `A`（谷が面の上）と `C`（面が最低点）は $`E(H^+) = 0`$ でつながる 1 つの零電流の族なので、負の面の `A` は `C` を、`C` は `A`（外側領域では次に `B_nw`）を 2 番目に試します。fold 端の `B_out` は前回の解の `seed` から解き始め、それで収束しなければ初期値なしで解き直します。
- **零電流の反復と面の電場**：方式 A は面の電場を使いません。観測窓の放出源が数 % 変わるだけで面の解は `A` と `C` の間を移ります（例では 4 % で面電位が約 0.19 V 動く）。計算領域が緩和する前の窓で更新すると、面の電場が内側と食い違ったまま（例：`C` で $`E(H^+) \approx -0.14`$ V/m に対し $`E(H^-) \approx +0.09`$ V/m）でも、その状態の放出が同じ根を返して反復が留まることがあります。最初の更新は内側の電場が落ち着いてから行うか、電場も合わせる [方式 B](#fixed-combined) を使ってください。
- **checkpoint**：`read_state` は保存した放出源で保存した枝だけを解き直します（fold 端の `B_out` は保存した `seed` から）。`closure` と、外側領域では `presheath_replacement` が、渡した `solver` と一致する必要があります。閉じ方の名前が違う状態は、`'crossflow'` と `'crossflow_linear'` の間でも `SHEATH_INVALID_ARGUMENT` で読みません。状態ファイルの版は 5 で、ほかの版のファイルは読みません（閉じ方の名前を 16 文字にしたため、版 0.6 までに保存した版 4 の状態は読めません）。

<a id="fixed-init-from-wall"></a>

### 表面の解から始める（`initialize_from_wall`）

面を表面から高さ $`H`$ の位置に置く場合、表面の放出源をそのまま `initialize` に渡すと、面を表面とみなした解（面電位が壁電位と同じ正の値）から反復が始まります。この初期状態のあいだに箱の中に電子が閉じ込められ、零電流の反復が誤った状態に留まることがあります。`initialize_from_wall` は表面から解いた外部解を面で評価し、その状態から反復を始めます。

```fortran
call outer%initialize_from_wall(reservoir, solver, plane_height_m, status, message &
    [, initial_order, potential_tolerance_v, start])
```

| 引数 | 意味 |
| --- | --- |
| `reservoir` | 遠方の条件と **表面** の放出源（`reservoir%emission`） |
| `solver` | 面の外部モデルの設定。有限箱の `height_m` は **面より上** の箱の高さで、表面からの解は高さ `plane_height_m + height_m` で解く |
| `plane_height_m` | 表面から面までの高さ [m]（正）。外側領域付きモデルでは表面の解の無衝突シースの中（`sheath_z_m` の範囲内）、横流れモデルでは内層の中（`layer%z_m` の範囲内）、希薄波モデルでは表面のシースの標本（壁と端の電位差の $`10^{-4}`$ 倍まで端に近づく高さ）の中にある必要がある |
| `initial_order` | 表面からの解の試行順（`initialize` と同じ） |
| `potential_tolerance_v` | 面の零電流根と表面の解の面電位の許容差 [V]（既定 `1e-3`） |
| `start` | 近い上流条件で初期化した反復（[前の解から始める](#fixed-start)） |

1. 表面の放出源で、表面から零電流解を解く。
2. その解の面での電位 $`\phi_H`$・電場と、表面から面までの最低電位を求める。
3. 面を上向きに横切る電子から面の放出源を作る（下表）。
4. 面の放出源で面の零電流根を、面が見る枝だけで解く。面電位が $`\phi_H`$ と許容差以内で一致しなければ `SHEATH_NUMERICAL_FAILURE` を返す。

| 表面から面までの電位 | 面が見る枝 | 面の放出源 |
| --- | --- | --- |
| 面へ単調に下がる（`A` で谷が面より上、`B`、`B_out`、`B_nw`） | 表面の解と同じ枝（`A` は同じ谷） | 降下 $`W - \phi_H`$ を越えた表面の放出電子。Maxwell 源は同じ温度で流束が $`\exp(-(W-\phi_H)/T)`$ 倍、bin 化した源はエネルギーをずらしたもの |
| 面より低い点を通る（`A` で谷が面より下、`C`） | `C` | 最低点を越えた表面の放出電子と、面を下向きに通過して面より下で折り返した遠方の電子（横流れモデルでは端の分布の表から）。bin 化した源として作る |

- 成功すると枝の方針は `auto` になり、保持する放出源・根・条件は面の問題のものです。以後の `update`・`write_state`・`read_state` は `initialize` の後と同じに使えます（checkpoint の形式も同じ）。
- 外側領域と置換されて戻る電子の表（`replaced_return_*`。谷が正の `A`、`B_out`、`B_nw`）は、表面の解と同じものになります。置換された電子は面を下向きに通って表面へ吸収され、面を再び上向きには横切りません。
- 失敗した場合（表面の解・面の解が得られない、面がシースの外、根が一致しない）は初期化されません（`conditions()%valid` が偽）。
- 計算時間の目安（release・1 コア）：有限箱（`column_points = 2049`、遠方 10 eV・面 8.5 m の例）で約 0.9 s です。外側領域は表面と面の零電流解を 1 回ずつ解くので、その 2 回分かかります（枝ごとの時間は [ソルバーの目安](fortran-api.md#fixed-reservoir-solver)）。どの枝も解を持たない窓では、全枝の失敗を待つ分だけ長くなります。

<a id="fixed-start"></a>

### 前の解から始める（`start`）

太陽の高度が少しずつ変わる計算のように、上流条件を変えながら `initialize` か `initialize_from_wall` を繰り返すときは、直前の反復を `start` に渡せます。横流れモデルの閉じ方では、その根から反復を始めるので、決まった初期値から探すより短い時間で解けます。

```fortran
type(fixed_reservoir_matching_iteration) :: outer, next
! outer は前の上流条件で初期化した反復。reservoir を新しい条件に替えてから
call next%initialize(reservoir, solver, status, message, start=outer)
if (status == SHEATH_OK) outer = next
```

- **受理の条件は同じ**：`start` は反復の初期値だけを決めます。求積の次数の一致やプロファイルの検査は、`start` がないときと同じです。前の根から始めて受理されなければ、`start` がないときと同じ探索をします。遠い条件の解を渡しても、その試行の分だけ時間が延びるだけです。
- **使われる条件**：前の根が Type A か C で、閉じ方の端の条件が同じときです。`initialize_from_wall` では、表面の根と面の根の両方が前の解から始まります（表面の根は、`start` も `initialize_from_wall` で初期化したものであるとき）。希薄波モデルと遠方固定モデルでは使いません。
- **結果の違い**：根は許容差の範囲で一致しますが、`start` の有無で bit 単位には一致しません。複数の根がある条件では、前の根に続く根が返ることがあります。
- **同じ変数は渡せません**：`start` と初期化する反復には別の変数を使います。
- **`update` と `read_state`**：`start` を取りません。放出源だけの更新と checkpoint からの復元は、いつも決まった初期値から解きます。
- 計算時間の例（太陽高度 30〜31° を 0.01° ずつ、release・1 コア）：`initialize` は 66 ms が 11 ms、`initialize_from_wall` は 126 ms が 22 ms になります。

<a id="fixed-combined"></a>

### 方式 B（壁電位を指定した候補）

遠方固定モデル（`'finite_column'` と `'presheath'`）、横流れモデル（`'crossflow'` と `'crossflow_linear'`）、希薄波モデル（`'rarefaction'`）でも、各面電位で零電流の条件を外して解いた候補から、[第 6 節](#combined-matching) と同じ目的関数で選びます。候補は、遠方固定モデルでは [壁電位を指定した解](model/fixed/at-wall.md#fixed-reservoir-at-wall)、横流れモデルでは零電流解の外側を固定した内層（[壁電位を指定した解](model/steady/at-wall.md#steady-at-wall)）、希薄波モデルでは面電位を指定した解（[壁電位を指定した解](model/rarefaction/sheath.md#rarefaction-at-wall)）です。

```fortran
call matching_states_at(reservoir, solver, plane_potential_v, candidates, status, message [, seed, frozen])
call select_combined_matching_conditions(candidates, previous, inner_field_v_m, &
    sigma_field_v_m, sigma_current, relaxation, max_step_v, &
    selected_index, target_index, status, message)
```

| 閉じ方 | 1 つの面電位で返す候補 |
| --- | --- |
| `finite_column` | 面電位が正なら `B`、負なら `C` と、谷の深さの走査で見つかった `A` の全根 |
| `presheath` | 負なら `C` と `A`、0 V 以上なら `A`・`B_out`（`A` が見つからないときだけ）・`B_nw` |
| `crossflow`、`crossflow_linear` | 外側を固定した内層：谷の深さの走査で見つかった `A` の全根と、面電位が固定した端の電位より低いときの `C` |
| `rarefaction` | 面電位が負で、イオンが面の上で音速に達するときの `C` を 1 つ |

- `reservoir` は最新の放出源を `emission` に持つ入力、`solver%closure` が閉じ方を決めます。`seed`（`outer_well_seed`）は外側領域の fold 端の `B_out` を近い谷から継続するときに渡します（ほかの閉じ方では指定不可）。`frozen` は横流れモデルの閉じ方だけで使います（[横流れモデルの候補](#steady-combined)）。
- 候補がなければ長さ 0 の配列と、`SHEATH_NO_PHYSICAL_SOLUTION` または `SHEATH_NUMERICAL_FAILURE` を返します。有限の走査のため、格子より狭い有効な深さの窓や近接した 2 根は見落とすことがあります（[ソルバーの注意](fortran-api.md#fixed-reservoir-solver)）。
- `select_combined_matching_conditions` は `previous` と `closure` が異なる候補を使いません。
- 1 電位あたりの計算時間（release・1 コア）は、有限箱（`column_points = 1025`）で 0.3〜0.5 s、外側領域で枝により 1 s 未満〜約 40 s です（大半は解けない枝の失敗を待つ時間です。[ソルバーの目安](fortran-api.md#fixed-reservoir-solver)）。

前の状態のまわりの電位格子で候補を集めて選ぶ例が [example/fixed_combined_matching.f90](../example/fixed_combined_matching.f90) にあります（引数 `finite_column`（既定）または `presheath`）。

```bash
fpm run --example fixed_combined_matching -- presheath
```

<a id="steady-combined"></a>

#### 横流れモデルの候補（`frozen`）

横流れモデルの閉じ方では、候補は零電流解の外側（端に入ってくる電子の表と端の電位）を固定し、内層だけを指定した面電位で解いた状態です（`solve_crossflow_at_wall` と同じ計算。[Fortran API](fortran-api.md#steady-at-wall)）。

- **`frozen`**：外側を固定する零電流の条件（`fixed_reservoir_matching_conditions`）です。方式 A の `outer%conditions()` か、`solve_crossflow_layer` の根から `evaluate_matching_conditions` で作った条件を渡します。有効で、`solver%closure` と同じ閉じ方の、枝が `A` か `C` の条件でなければ `SHEATH_INVALID_ARGUMENT` です（横流れモデル以外の閉じ方に渡した場合も同じ）。Type B の根は、端での電荷の電位に対する傾きが 0 で、外側を固定した内層の上端を決める条件が働かないので受け付けません。省略すると、呼ぶたびに `reservoir` の放出源で零電流解を解いてから固定します。電位の格子を走査するときは、放出源を更新するたびに零電流解を 1 回解き、その条件を格子の全電位で渡します。
- **候補の中身**：内層の放出源は `reservoir%emission`、入ってくる電子は固定した零電流解の表です。候補は `exterior_inward_*` にその表をそのまま持つので、粒子の注入・反射・除去は零電流の条件と同じ手順です（[横流れモデルの面の条件](#steady-coupling)）。
- **成り立つ時間**：候補は、外側が面の変化に応答する前の状態です。外側の応答時間は天体の半径 ÷ 横流れの速さ（月と太陽風で約 5 s）で、観測窓と更新の間隔がそれより十分短いときに使えます。電流が 0 でない候補は、横流れモデルの定常解ではありません。
- **零電流の根より上の範囲**：面電位を零電流の根より上げると谷が端へ近づき、谷が端に溶ける電位より上には候補がありません（長さ 0 の配列と `SHEATH_NO_PHYSICAL_SOLUTION`）。太陽風 12 eV・放出 36 µA/m² の根（面電位 3.912 V）では、根の 1.1〜1.2 V 上までです。風が冷たいほど、零電流解での谷と端の差が小さく、この範囲は狭くなります。電位の格子は零電流の根のまわりに取ってください。
- **上端に残る電荷**：根より上の候補は、内層の上端にイオンの過剰を残します（外側を固定する近似の粗さの目安）。この量は条件に載らないので、確かめるときは同じ電位で `solve_crossflow_at_wall` を呼び、`top_charge_excess` を見ます。

[example/steady_wall_scan.f90](../example/steady_wall_scan.f90) は、太陽風 12 eV・放出 36 µA/m² の零電流の根の条件を `frozen` に渡し、根のまわり ±0.2 V を 0.05 V 刻みにした 9 つの面電位で候補を集め、根より 2 mV/m 大きい内側電場へ向けて選びます（目標 4.062 V、緩和と上限を適用した採用電位 4.012 V）。

```bash
fpm run --example steady_wall_scan
```

---

<a id="mpi-での使い方"></a>

## 8. MPI での運用と利用側の責務

### MPI での推奨分担

本ライブラリ自身は MPI 通信を行いません。並列シミュレータでは次の運用を推奨します。

- **流出の集計**：各ランクで物理粒子重みを bin 集計し、窓の終わりに全ランクで `allreduce` 合算する。
- **方式 A の更新**：全ランクが同じ放出源で `outer%update` を呼ぶ（同じバイナリ・入力なら全ランクで同じ根が得られる。念のため `status` を照合すると不一致を検出できる）。
- **checkpoint**：代表 1 ランクが `write_state` で書き、再開時は全ランクが同じファイルを `read_state` で読む。
- **方式 B の候補列挙**：電位格子をランク間に分割して `matching_states_at` を並列実行し、候補配列を一定順序で集約してから `select_combined_matching_conditions` を呼ぶ。遠方固定モデルでは 1 電位あたり 0.3〜1.2 s 程度かかるため（[第 7 節](#fixed-combined)）、分割の効果が大きい。横流れモデルでは、全ランクが同じ零電流の条件を `frozen` に渡す。

### 利用側が担う責務チェックリスト

| 責務 | 実装・確認すべき事項 |
| --- | --- |
| **幾何と単位換算** | 面の位置・法線・面積を定義し、シミュレータ規格化単位と SI / eV を相互換算する |
| **入射と反射** | 粒子種を上流電子・イオン・放出電子に対応づけ、接線方向を含めた注入・反射・除去を実装し、入射数流束を `electron_inward_flux_m2_s`・`ion_inward_flux_m2_s` と照合する。遠方固定モデルの谷が正の `A`、`B_out`、`B_nw` では置換されて戻る電子も注入する（[流出電子の 3 区分](#fixed-reflection)）。横流れモデルでは入射電子を遠方の成分ではなく端の分布の表 `exterior_inward_*` から作る（[面の条件](#steady-coupling)） |
| **電位・電場** | $`\phi_H`$ の Dirichlet か $`E(H^+)`$ の Neumann かを選び、符号と基準を `plane_potential_v`・`plane_field_v_m` と揃える |
| **流出の集計** | 由来を問わず外向き通過電子を**反射処理の前**に数え（Type A で上から戻る遅い電子も放出源に含まれる）、`emitted_*_flux_m2_s` と照合する |
| **更新の制御** | 時間積分・更新間隔・失敗時の扱い・`relative_change()` による収束判断を管理する |
| **checkpoint** | ファイル unit の開閉を管理し、保存前と再開直後の条件が一致することを確認する（[example/matching_plane.f90](../example/matching_plane.f90)） |

> 参考：BEACH での結合実装は、BEACH リポジトリの `src/runtime/sheath/bem_surface_current_model.f90`（条件の写像）と `src/runtime/sheath/bem_zhao_outflow_refresh.f90`（窓集計・更新・checkpoint）にあります。
