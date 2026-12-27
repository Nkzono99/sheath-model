# Fortran API リファレンス

Fortran ライブラリの公開窓口は **`use sheath_model` のみ** です。`src/internal/` 内のモジュールや、このページおよび [粒子シミュレータとの結合](coupling.md) に記載のない型束縛手続きは内部実装であり、予告なく変更されます。

既定のモデルは横流れモデル（[第 9 節](#steady-connection)）です。Zhao モデルは第 1〜7 節、遠方固定モデルは第 8 節、定常の仮定の検査と幾何の補助計算は第 10・11 節、希薄波モデルは [第 12 節](#rarefaction-model) にあります。

- 単位・座標・符号・`status` 定数 → [共通の規約](conventions.md)
- 方程式・Type A/B/C・物理解判定 → [物理モデル](model/index.md)
- 粒子シミュレータとの結合 API → [粒子シミュレータとの結合](coupling.md)

## 目次

1. [公開名の一覧](#公開名の一覧)（[非推奨の名前](#deprecated-names)）
2. [物理入力と放出源](#物理入力)
3. [ソルバーと数値設定（`sheath_solver`）](#sheath_solver)
4. [求解メソッド](#求解メソッド)
5. [結果型と局所密度](#結果)
6. [静的評価（`evaluate_sheath_state`）](#静的評価)
7. [解マップと continuation](#解マップと-continuation)
8. [探索の診断（`sheath_search_diagnostics`）](#探索の診断)
9. [遠方固定モデル（`fixed_reservoir_solver`）](#fixed-reservoir)
10. [横流れモデル（`solve_crossflow_layer` / `solve_crossflow_exterior` / `solve_crossflow_sphere` / `solve_crossflow_disk`）](#steady-connection)
11. [定常の仮定の検査と時間発展](#steady-tools)
12. [斜め磁場と三次元の幾何](#steady-geometry)
13. [希薄波モデル（`solve_rarefaction_sheath` / `solve_rarefaction_at_wall`）](#rarefaction-model)
    - [昼夜の切り替え](#diurnal)
    - [磁力線移流](#field-line)
14. [補助関数と定数](#補助関数と定数)

---

## 公開名の一覧

| 役割 | 公開シンボル |
| --- | --- |
| **物理入力** | [`plasma_input`](#plasma_input)、[`fixed_entry_equilibrium_input`](#j0-の入力)、[`zhao_equilibrium_input`](#j0-の入力)、[`prescribed_field_input`](#e_h-指定の入力)、抽象型 `sheath_equilibrium_input` |
| **放出源** | [`emission_source`](#放出源)、`maxwellian_emission`、`binned_emission`、`lambertian_emission`、`emitted_fluxes` |
| **ソルバー・設定** | [`sheath_solver`](#sheath_solver)、`sheath_search_options`、`sheath_continuation_options`、`sheath_profile_options` |
| **結果・密度・診断** | [`sheath_equilibrium_result`](#j0-の結果)、[`prescribed_field_result`](#e_h-指定の結果)、[`sheath_profile_result`](#プロファイル)、[`sheath_density_result`](#局所密度)、`evaluate_density`、[`sheath_search_diagnostics`](#探索の診断) |
| **静的評価** | [`evaluate_sheath_state`](#静的評価)、`sheath_state_result` |
| **解マップ** | [`sheath_equilibrium_atlas`](#解マップと-continuation)、`sheath_field_atlas`、`sheath_atlas_options`、`sheath_atlas_point` |
| **遠方固定モデル** | [`fixed_reservoir_input`](#fixed-reservoir-input)、`reservoir_electrons`、`maxwellian_electrons`、`kappa_electrons`、[`fixed_reservoir_solver`](#fixed-reservoir-solver)、[`fixed_branch_criterion`](#fixed-reservoir-results)、`finite_column_result`、`presheath_result`、`outer_well_seed` |
| **横流れモデル** | [`solve_crossflow_layer`、`solve_crossflow_exterior`、`solve_crossflow_exteriors`、`solve_crossflow_sphere`、`solve_crossflow_disk`](#steady-connection)、`inner_layer`、`crossflow_secondaries`、`crossflow_reflection`、`crossflow_exterior`、`crossflow_sheath`、`crossflow_profile`、`exterior_plane`、[`solve_crossflow_at_wall`](#steady-at-wall)、`crossflow_wall_state`、`edge_inward_table`、`disk_projection_weights`、`sphere_projection_weights`、`projection_weights`、`CROSSFLOW_DEFAULT_RADIUS_M`、`CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS`、`CROSSFLOW_DEFAULT_SOLAR_COSINE` |
| **希薄波モデル** | [`solve_rarefaction_sheath`、`solve_rarefaction_at_wall`](#rarefaction-model)、`rarefaction_sheath_profile`、`rarefaction_input`、`rarefaction_secondaries`、`rarefaction_sheath`、`rarefaction_profile` |
| **磁力線移流と後流** | [`solve_field_line_contact`、`solve_field_line_contacts`、`prepare_field_line`、`sample_field_line`](#field-line)、`field_line_input`、`magnetic_mirror`、`field_line_contact`、`field_line_profile`、`field_line_fan`、`field_line_history`、`field_line_slice`、`solve_kinetic_line`、`kinetic_line_options`、`kinetic_line_result`、`kinetic_line_wall`、`wake_ion_fans`、`wake_ion_fan_result`、`solve_wake_response`、`wake_continuity_flux`、`solve_arrival_wake`、`arrival_wake_result`、`evolve_arrival_wake`、`arrival_evolution`、`trace_wake_electrons`、`wake_trace_result`、`solve_wake_beam_modes`、`wake_beam_modes`、`solve_wake_beam_vlasov`、`wake_beam_vlasov` |
| **昼夜の切り替え** | [`solve_diurnal_sheath`、`solve_diurnal_cycle`](#diurnal)、`diurnal_input`、`diurnal_boundary`、`diurnal_sheath` |
| **定常の仮定の検査・時間依存の平面** | [`steady_outflow_above`](#steady-tools)、`steady_outflow`、`steady_inflow_balance`、`inflow_balance`、`steady_density_lower_bound`、`steady_ion_reflection_bound`、`ion_reflection_bound`、`valley_density_upper_bound`、`similarity_drop_lower_bound`、`solve_connection`、`kinetic_wind_input`、`connection_options`、`connection_result`、`energy_barriers`、`kinetic_energy_budget` |
| **斜め磁場と三次元の幾何** | [`solve_magnetized_connection`](#steady-geometry)、`gyrotropic_wind`、`gyrotropic_electrons`、`lambertian_spectrum`、`magnetized_options`、`magnetized_result`、`return_response`、`reconstruct_column_voltage`、`column_voltage`、`trace_magnetic_connection`、`magnetic_connection`、`ballistic_source`、`electron_projection`、`trace_electron_orbit`、`electron_crossing`、`sheath_transit`、`planar_exterior`、`exterior_flight`、`maxwellian_gyro_escape`、`gyro_escape`、`linear_spherical_response`、`spherical_response`、`planar_charge_mode`、`spherical_charge_mode`、`mode_field` |
| **シミュレータ結合** | `sheath_matching_conditions`、`fixed_reservoir_matching_conditions`、`evaluate_matching_conditions`、`sheath_matching_iteration`、`fixed_reservoir_matching_iteration`、`matching_states_at`、`select_combined_matching_conditions`、`plane_electron_access_energy_ev`、`plane_ion_access_energy_ev`、`plane_electron_escape_threshold_ev`、`plane_ion_escape_threshold_ev`、`plane_electron_reflection_threshold_ev`、`plane_electron_inward_flux_m2_s`、`log_energy_edges`、`log_energy_bin_count`、`log_energy_bin`、`energy_bin`、`observed_outflow_source`、`LOG_ENERGY_DEFAULT_*`（詳細は [結合 API](coupling.md)）。結合の総称名は Zhao モデルと遠方固定モデル（横流れモデルの閉じ方を含む）の両方の型を受け付ける |
| **補助関数・定数** | [`ion_density_ratio`、`ion_critical_potential`](#補助関数と定数)、`dp`、`i32`、`SHEATH_OK` ほか（[ステータス](conventions.md#ステータスとエラー処理)） |


<a id="deprecated-names"></a>

### 非推奨の名前

版 0.6 までの横流れモデル（当時の名前は定常接続モデル）の名前は、今も `use sheath_model` で使えます。新しい名前の別名で、同じ型・手続き・定数を指します（Fortran には非推奨の警告を出す標準の仕組みがないので、コンパイル時にも実行時にも警告は出ません）。結合の閉じ方の名前も、古い名前を新しい名前として受け付け、結果の `closure` には新しい名前が入ります。将来の版で削除するので、新しい名前に置き換えてください。

| 非推奨の名前 | 新しい名前 |
| --- | --- |
| `solve_steady_layer` | `solve_crossflow_layer` |
| `solve_steady_exterior` | `solve_crossflow_exterior` |
| `solve_steady_sphere` | `solve_crossflow_sphere` |
| `solve_steady_disk` | `solve_crossflow_disk` |
| `solve_steady_at_wall` | `solve_crossflow_at_wall` |
| `steady_exterior` | `crossflow_exterior` |
| `steady_sheath` | `crossflow_sheath` |
| `steady_profile` | `crossflow_profile` |
| `steady_wall_state` | `crossflow_wall_state` |
| `STEADY_DEFAULT_RADIUS_M` | `CROSSFLOW_DEFAULT_RADIUS_M` |
| `STEADY_DEFAULT_TRANSVERSE_SPEED_MPS` | `CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS` |
| `STEADY_DEFAULT_SOLAR_COSINE` | `CROSSFLOW_DEFAULT_SOLAR_COSINE` |
| `fixed_reservoir_solver%closure` の `'steady'` | `'crossflow'` |
| `fixed_reservoir_solver%closure` の `'steady_linear'` | `'crossflow_linear'` |

---

<a id="物理入力"></a>

## 1. 物理入力と放出源

### `plasma_input`

上流プラズマの状態と境界の放出源をまとめる基本型です。$`E_H`$ 指定と静的評価にはこの型（または派生型）を、固定入口の $`J_z = 0`$ には `fixed_entry_equilibrium_input%plasma` として渡します。

| 成分 | 既定値 | 制約・意味 |
| --- | --- | --- |
| `ion_density_m3` | `8.7e6` | 正。上流イオン密度 $`n_{i\infty}`$ |
| `ion_entry_speed_mps` | `405299.88897111727` | 正。上流での内向き法線速度 $`u_{i\infty}`$（既定値は 468 km/s × sin 60° に相当） |
| `ion_temperature_ev` | `0.0` | 非負。`0` で冷たいイオン |
| `ion_pressure_factor` | `1.0` | 正。温かいイオン圧力項の係数（[イオン](model/zhao/ions.md#イオン)） |
| `electron_temperature_ev` | `12.0` | 正。背景電子温度 $`T_e`$ |
| `electron_drift_mps` | `0.0` | 背景電子の内向き法線ドリフト $`v_d`$。正にすると A / C は既定で棄却される（[詳細](model/zhao/upstream-band.md#ドリフトのある-ac-と上流の帯)） |
| `ion_mass_kg`, `electron_mass_kg` | 陽子・電子質量 | 正 |
| `emission` | 密度 0・温度 2.2 eV の Maxwell 源 | 境界からの放出源（[`emission_source`](#放出源)） |

すべての実数成分は有限値である必要があります。また入口でイオン熱音速を超える条件 $`m_i u_{i\infty}^2 / e >`$ `ion_pressure_factor` $`\times T_i`$ を満たさない場合、求解・評価時に `SHEATH_INVALID_ARGUMENT` を返します。

---

<a id="放出源"></a>

### 放出源（`emission_source`）

`emission_source` は境界から $`+z`$ 向きに出る電子の分布を表す不透明型（成分は `private`）です。コンストラクタ関数で作ります。

```fortran
! 半 Maxwell 源: 規格化密度 N_em [m^-3] と温度 T_em [eV]
plasma%emission = maxwellian_emission(density_m3=2.0e7_dp, temperature_ev=2.2_dp)

! bin 源: 昇順の法線エネルギー境界 [eV] と各 bin の積分数流束 [m^-2 s^-1]
plasma%emission = binned_emission( &
    energy_edges_ev=[0.0_dp, 1.0_dp, 3.0_dp, 8.0_dp], &
    bin_flux_m2_s=[2.0e12_dp, 5.0e11_dp, 1.0e11_dp])
```

| 引数 | 制約 |
| --- | --- |
| `density_m3` | 有限・非負（`0` は放出なし） |
| `temperature_ev` | 有限・正（放出なしでも内部の電位尺度に使うため必須） |
| `energy_edges_ev(N+1)` | 有限・非負・厳密に昇順、$`N \ge 1`$（先頭は 0 より大きくても可） |
| `bin_flux_m2_s(N)` | 有限・非負（すべて `0` も可） |

Zhao モデルの bin 源では各 bin 内で $`g(K) =`$ `bin_flux` $`/ (K_{\mathrm{high}} - K_{\mathrm{low}})`$ が一定、範囲外は 0 です（[放出電子](model/zhao/emission.md#放出電子)）。遠方固定モデルは同じ源を連続なスペクトルに再構成して使います（[bin スペクトルの再構成](model/fixed/binned-emission.md#fixed-binned-emission)）。配列はコピーされて所有されます。不正な源は求解・評価時に `SHEATH_INVALID_ARGUMENT` になります。

**型束縛手続きと流束評価**：

| 手続き | 戻り値・動作 |
| --- | --- |
| `lambertian_emission(total_energy_edges_ev, bin_flux_m2_s)` | 全運動エネルギーの境界 [eV] と各 bin の半球の数流束 [m⁻² s⁻¹] を、法線エネルギーの bin 源へ写したもの（各殻の中で位相空間密度一定・余弦則。下端が正なら 0 を補う）。Python の `lambertian_emission` と同じ |
| `source%is_binned()` | bin 源なら `.true.` |
| `source%mean_normal_energy()` | 流束重み付き平均法線運動エネルギー [eV]。Maxwell 源は $`T_{\mathrm{em}}`$、bin 源は bin 中点の加重平均、空の bin 源は `0` |
| `source%potential_scale(t_e_ev)` | 内部の電位尺度 $`V_s`$ [V]。Maxwell 源は $`T_{\mathrm{em}}`$、bin 源は $`T_e`$ 以下で最大の 2 の冪。[静的評価の接続残差換算](#静的評価)に使用 |
| `source%with_outward_flux(total_flux_m2_s, mass_kg)` | 分布の形状を保ったまま総外向き数流束を `total_flux_m2_s` にスケールした新しい `emission_source` |
| `call emitted_fluxes(source, mass_kg, barrier_v, outward, escape, returning)` | 検証済み源に対し、障壁 `barrier_v` [V]（非負）での外向き合計・脱出・戻りの各数流束 [m⁻² s⁻¹] を返す `pure subroutine` |

---

<a id="j0-の入力"></a>

### J=0 の入力

どちらも抽象型 `sheath_equilibrium_input`（共通成分：`character(len=9) :: branch = 'auto'`）の派生型です。

#### `fixed_entry_equilibrium_input`

法線入口条件を直接指定する型です。bin 放出源にも対応します。成分は `branch` と `plasma`（型 `plasma_input`、既定値は `plasma_input` と同じ）です。

#### `zhao_equilibrium_input`

太陽高度と全太陽風速から法線条件と半 Maxwell 光電子源を自動構成する型です（変換規則は [物理モデル](model/zhao/closures.md#太陽風と照射角からの入力)）。

| 成分 | 既定値 | 制約・意味 |
| --- | --- | --- |
| `branch` | `'auto'` | `'A'`、`'B'`、`'C'`、`'auto'`（大小文字不問） |
| `sun_elevation_deg` | `60.0` | 太陽高度 $`\alpha`$（`0`〜`90`） |
| `ion_density_m3` | `8.7e6` | 正。上流イオン密度 |
| `photoelectron_reference_density_m3` | `64.0e6` | 正。垂直入射時の光電子規格化密度 $`n_{\mathrm{pe,ref}}`$ |
| `electron_temperature_ev`, `ion_temperature_ev`, `ion_pressure_factor` | `12.0`, `0.0`, `1.0` | `plasma_input` と同じ |
| `photoelectron_temperature_ev` | `2.2` | 正。光電子温度 $`T_{\mathrm{pe}}`$ |
| `solar_wind_speed_mps` | `468.0e3` | 正。全太陽風速 $`v_{\mathrm{sw}}`$ |
| `ion_mass_kg`, `electron_mass_kg` | 陽子・電子質量 | 正 |
| `electron_drift_mode` | `'normal'` | `'normal'`、`'full'`、`'zero'`（**小文字**） |
| `ion_drift_mode` | `'normal'` | `'normal'`、`'full'`（**小文字**） |
| `electron_distribution` | `'orbit'` | 背景電子の分布（9 文字、**小文字**）。`'orbit'`（上流の分布をエネルギー保存で運ぶ）または `'separable'`（Zhao et al. 2021 の式 (5)。[分離形](model/zhao/background-electrons.md#分離形)）。`'separable'` は解マップと接合条件では `SHEATH_INVALID_ARGUMENT` |

---

<a id="e_h-指定の入力"></a>

### E_H 指定の入力（`prescribed_field_input`）

`prescribed_field_input` は `plasma_input` を継承し、次の 2 成分を追加します。

| 追加成分 | 既定値 | 意味 |
| --- | --- | --- |
| `branch` | `'auto'` | `'A'`、`'B'`、`'C'`、`'auto'`（大小文字不問） |
| `electric_field_v_m` | `0.0` | 指定する境界電場 $`E_H = -d\phi/dz`$（$`z = 0^+`$ の値）[V/m] |

共通部分は `input%plasma_input = plasma` でまとめて代入するか、`input%electron_temperature_ev = 10.0_dp` のように直接設定します。

---

<a id="sheath_solver"></a>

## 2. ソルバーと数値設定（`sheath_solver`）

`sheath_solver` は数値設定と（任意の）解マップを束ねる設定オブジェクトです。**求解メソッドはすべて `intent(in)` であり、ソルバー自身を変更せず、前回の解も保持しません。**

| 成分 | 型 | 内容 |
| --- | --- | --- |
| `search` | `sheath_search_options` | 非線形探索と上流帯の許容設定 |
| `continuation` | `sheath_continuation_options` | 解マップからの continuation 設定 |
| `profile` | `sheath_profile_options` | プロファイル格子の標本化設定 |
| `equilibrium_atlas`, `field_atlas` | `allocatable` 解マップ | `solver%equilibrium_atlas = atlas` のようにスナップショットを添付。外すときは `deallocate` |

### 探索設定（`sheath_search_options`）

| 成分 | 既定値 | 制約・意味 |
| --- | --- | --- |
| `method` | `'auto'` | `'auto'`、`'newton'`、`'lm'`、`'bracket'`（`'bracket'` は Type B / C を明示したときのみ有効） |
| `residual_tolerance` | `1e-10` | 正。規格化した元の方程式の最大絶対残差上限 |
| `max_iterations` | `100` | 0 以上。非線形反復の上限 |
| `max_backtracks` | `24` | 正。直線探索／減衰ステップの上限 |
| `max_starts` | `32` | 正。多点出発の初期値数上限 |
| `use_default_guesses` | `.true.` | 標準初期値を使うか |
| `bracket_points` | `96` | 2 以上。スカラー探索の初期格子点数 |
| `potential_extent` | `200.0` | 正。探索電位の無次元上限（電位尺度 $`V_s`$ の倍数） |
| `scalar_max_depth` | `8` | 1〜16。$`E_H`$ 指定 B / C の適応細分化深さ |
| `upstream_band_tolerance` | `0.0` | 0 以上 1 未満。正ドリフト A / C の上流帯許容幅（割合） |
| `upstream_field_floor_v_m` | `0.0` | 非負。正ドリフト A / C の上流帯における場の不足上限 [V/m] |

上流帯の 2 設定は $`J_z = 0`$・$`E_H`$ 指定の探索および `build_profile` に適用されます（[物理モデル](model/zhao/upstream-band.md#ドリフトのある-ac-と上流の帯)、探索法の詳細は [数値解法](numerics.md#根の探索)）。

### continuation 設定（`sheath_continuation_options`）

| 成分 | 既定値 | 制約・意味 |
| --- | --- | --- |
| `method` | `'parameter'` | `'parameter'`（入力経路を順に追跡）または `'arclength'`（単純な折り返しを越える擬似弧長法） |
| `initial_step`, `min_step`, `max_step` | `0.25`, `1e-4`, `0.5` | 経路パラメータ（0 → 1）の刻み。`0 < min_step <= initial_step <= max_step` |
| `max_steps` | `128` | 正。ステップ数の上限 |
| `max_root_distance` | `0.75` | 正。1 ステップで許容する解の移動距離（無次元対数座標）。超えると刻みを縮めて再試行 |

### プロファイル設定（`sheath_profile_options`）

| 成分 | 既定値 | 制約・意味 |
| --- | --- | --- |
| `points_per_segment` | `4000` | 32 以上。単調区間あたりの電位点数（Type A は境界側と上流側の 2 区間） |
| `max_distance_m` | `100.0` | 正。出力する高さの上限 [m] |
| `potential_cutoff_v` | `2.2e-3` | 正。上流側の打ち切り電位 $`\lvert \phi \rvert`$ [V]（境界電位・極小深さの半分が上限） |
| `upstream_band_margin` | `0.05` | 0 より大きく 1 未満。受理した上流の帯がある根で、帯の手前に残す余白（帯端〜極小／境界の深さに対する割合） |

---

<a id="求解メソッド"></a>

## 3. 求解メソッド

すべて `sheath_solver` の型束縛手続きです。

| メソッド | 入出力 | 動作 |
| --- | --- | --- |
| `solver%solve_equilibrium(input, root, status, message [, diagnostics, initial_guesses])` | $`J_z = 0`$ 入力 → `sheath_equilibrium_result` | 指定 Type、または `auto` の試行順で最初に見つかった物理解を返す |
| `solver%solve_equilibrium_candidates(input, roots, status, message [, diagnostics, initial_guesses, deflation, max_roots])` | $`J_z = 0`$ 入力 → `allocatable` 配列 | 見つかった異なる物理解をすべて返す |
| `solver%solve_prescribed_field(input, root, status, message [, diagnostics, initial_guesses, deflation, max_roots])` | `prescribed_field_input` → `prescribed_field_result` | 物理解が**ちょうど 1 つ**のとき成功。複数見つかると `SHEATH_AMBIGUOUS_SOLUTION` |
| `solver%solve_prescribed_field_candidates(input, roots, status, message [, diagnostics, initial_guesses, deflation, max_roots])` | `prescribed_field_input` → `allocatable` 配列 | 見つかった候補を選ばずにすべて返す（配列順は順位を意味しない） |
| `solver%solve_profile(input, profile, status, message [, diagnostics, initial_guesses])` | $`J_z = 0`$ 入力 → `sheath_profile_result` | `solve_equilibrium` に続けて `build_profile` を実行 |
| `solver%build_profile(input, root, profile, status, message)` | $`J_z = 0`$ 入力 + 既存解 → `sheath_profile_result` | 探索を行わず、元の方程式と物理解判定を再検査してからプロファイルを再構成 |

**省略可能な引数**：

| 引数 | 意味・既定値 |
| --- | --- |
| `diagnostics` | `sheath_search_diagnostics`（呼び出しごとに初期化される） |
| `initial_guesses(:)` | 同じ閉じ方の結果型配列。標準初期値に追加して探索する（**出力変数と同じ変数を渡さないこと**） |
| `deflation` | 既知根を退ける deflation を使うか。既定は $`J_z = 0`$ 候補探索で `.true.`、$`E_H`$ 指定で `.false.` |
| `max_roots` | Type ごとの候補数上限。既定 `16`、正の整数 |

**`branch = 'auto'` の試行順**：

| 閉じ方・入力型 | 試行順 |
| --- | --- |
| $`J_z = 0`$・`zhao_equilibrium_input` | $`\alpha < 20^\circ`$ で `C → A → B`、それ以外は `A → B → C` |
| $`J_z = 0`$・`fixed_entry_equilibrium_input` | `A → B → C` |
| $`E_H`$ 指定 | $`E_H \ge 0`$ で `A → B → C`、$`E_H < 0`$ で `C → A → B`（候補探索は全 Type を探索） |

**失敗時の出力と対応範囲**：

- 失敗時は結果型の `valid = .false.`、プロファイル結果の配列成分は未確保です。
- 候補配列は、$`J_z = 0`$ では**長さ 0 で確保済み**、$`E_H`$ 指定では**未確保**になります。
- プロファイルと局所密度 API は $`J_z = 0`$ 解専用です。$`E_H`$ 指定の根の境界量は、結果型本体・[静的評価](#静的評価)・[`evaluate_matching_conditions`](coupling.md#面上の条件を取り出す) から取得できます。

**使用例（$`E_H`$ 指定で全候補を取得）**：

```fortran
program field_candidates_example
  use sheath_model
  implicit none
  type(sheath_solver) :: solver
  type(prescribed_field_input) :: input
  type(prescribed_field_result), allocatable :: candidates(:)
  integer(i32) :: status
  integer :: i
  character(len=256) :: message

  input%electron_drift_mps = 0.0_dp
  input%electric_field_v_m = 1.62_dp
  input%emission = maxwellian_emission(55.42562584220407e6_dp, 2.2_dp)

  call solver%solve_prescribed_field_candidates(input, candidates, status, message)
  if (status /= SHEATH_OK) then
    print '(a)', trim(message)
    stop 1
  end if

  do i = 1, size(candidates)
    print '(a,1x,a,2(1x,es14.6))', 'Type', candidates(i)%branch, &
        candidates(i)%boundary_potential_v, candidates(i)%net_current_a_m2
  end do
end program field_candidates_example
```

---

<a id="結果"></a>

## 4. 結果型と局所密度

<a id="j0-の結果"></a>

### J=0 の結果（`sheath_equilibrium_result`）

| 成分 | 単位・意味 |
| --- | --- |
| `valid`, `branch` | 有効な解か、Type（`'A'` / `'B'` / `'C'`） |
| `surface_potential_v`, `minimum_potential_v` | $`\phi_H`$、$`\phi_{\min}`$ [V]（B は $`\phi_{\min} = 0`$、C は $`\phi_{\min} = \phi_H`$） |
| `ambient_electron_density_m3` | 背景電子の規格化 $`N_e`$ [m⁻³]（上流の全電子密度ではない） |
| `debye_length_m` | 内部の長さ尺度 $`\sqrt{\varepsilon_0 V_s / (e n_s)}`$ [m]（[規格化](numerics.md#規格化)） |
| `residual_norm` | 規格化残差の最大絶対値（無次元） |
| `electron_inward_flux_m2_s`, `ion_inward_flux_m2_s` | 境界へ入る電子・イオンの数流束 [m⁻² s⁻¹] |
| `emitted_escape_flux_m2_s` | 上流へ脱出する放出電子の数流束 [m⁻² s⁻¹] |
| `net_current_a_m2` | $`+z`$ 向きの通常電流 [A/m²]（$`J_z = 0`$ 解のためほぼ 0） |
| `upstream_negative_band_v`, `upstream_field_deficit_v_m` | 受理した上流帯の幅 [V] と場の不足 [V/m]（正ドリフト A / C 受理時のみ正） |

境界電場 $`E_H`$ は [静的評価](#静的評価) または [`evaluate_matching_conditions`](coupling.md#面上の条件を取り出す) で取得します。

<a id="e_h-指定の結果"></a>

### E_H 指定の結果（`prescribed_field_result`）

| 成分 | 単位・意味 |
| --- | --- |
| `valid`, `branch` | 有効な解か、Type |
| `boundary_potential_v`, `minimum_potential_v` | $`\phi_H`$、$`\phi_{\min}`$ [V] |
| `ambient_electron_density_m3` | 背景電子の規格化 $`N_e`$ [m⁻³] |
| `electron_inward_flux_m2_s`, `ion_inward_flux_m2_s` | 境界へ入る電子・イオンの数流束 [m⁻² s⁻¹] |
| `emitted_outward_flux_m2_s`, `emitted_escape_flux_m2_s`, `emitted_return_flux_m2_s` | 放出電子の外向き・脱出・戻りの数流束 [m⁻² s⁻¹] |
| `net_current_a_m2` | $`+z`$ 向きの通常電流 [A/m²]（閉じ方として固定しない応答） |
| `residual_norm`, `minimum_field_squared_hat` | 規格化残差、経路上の無次元 $`E^2`$ 最小値 |
| `nonlinear_iterations` | 非線形反復の回数（`integer(i32)`） |
| `upstream_negative_band_v`, `upstream_field_deficit_v_m` | 受理した上流帯の幅 [V] と場の不足 [V/m] |

<a id="プロファイル"></a>

### プロファイル（`sheath_profile_result`）

| 成分 | 内容 |
| --- | --- |
| `equilibrium` | 再構成に用いた `sheath_equilibrium_result` |
| `z_m(:)`, `potential_v(:)`, `electric_field_v_m(:)` | 境界（$`z = 0`$）から上流へ向かう高さ [m]・電位 [V]・電場 [V/m]（非一様格子） |
| `density(:)` | 各格子点の `sheath_density_result` |
| `turning_height_m` | Type A の極小高さ [m]（Type B / C は `-1.0`） |

プロファイルは `potential_cutoff_v` または `max_distance_m` で停止し、その先へ人工的な 0 V 区間を付け足しません。受理した上流帯がある根では、帯の端から `upstream_band_margin` の割合だけ手前で停止します（帯が狭い根で遠方電位まで欲しい場合は `upstream_band_margin` を小さくしてください）。

<a id="局所密度"></a>

### 局所密度（`evaluate_density` / `sheath_density_result`）

```fortran
call evaluate_density(input, root, potential_v, density, status, message, side)
```

$`J_z = 0`$ の解 `root` とそれを解いた `input` を渡し、指定電位 `potential_v` [V] での局所密度を評価します。Type A では `side = 'lower'`（境界〜極小）または `'upper'`（極小〜上流）が必須で、B / C では省略できます。電位は選択区間の内側である必要があります。

`sheath_density_result` の成分：

- `ion_m3`：イオン密度 [m⁻³]
- `electron_free_m3`：境界へ到達する背景電子密度 [m⁻³]
- `electron_reflected_m3`：反射する背景電子密度 [m⁻³]
- `emitted_free_m3`：上流へ脱出する放出電子密度 [m⁻³]
- `emitted_captured_m3`：境界へ戻る放出電子密度（往復の合計） [m⁻³]
- `charge_c_m3`：正味電荷密度 [C/m³]

---

<a id="静的評価"></a>

## 5. 静的評価（`evaluate_sheath_state`）

$`J_z = 0`$ や $`E_H`$ 指定などの閉じ方を課さず、**与えた試行電位での状態（符号付き $`E^2`$、接続残差、電流、流束）を直接評価する** 無状態 API です。`sheath_solver` は不要で、時間発展する外側の方程式や利用側独自の境界条件へ組み込む用途に使います。

```fortran
call evaluate_sheath_state(plasma, branch, boundary_potential_v, state, status, message &
    [, minimum_potential_v, electron_normalization_m3])
```

| `branch` | 必要な電位引数 [V] | 条件（`'auto'` は不可） |
| :---: | --- | --- |
| `'B'` | `boundary_potential_v`（$`\phi_H \ge 0`$） | $`\phi_{\min} = 0`$。平坦端点 $`\phi_H = 0`$ も評価可能。`minimum_potential_v` は指定不可 |
| `'C'` | `boundary_potential_v`（$`\phi_H < 0`$） | $`\phi_{\min} = \phi_H`$。`minimum_potential_v` は指定不可 |
| `'A'` | `boundary_potential_v`（$`\phi_H`$）と `minimum_potential_v`（$`\phi_m`$） | $`\phi_m < \min(\phi_H, 0)`$。`minimum_potential_v` は**必須** |

$`N_e`$ は与えた電位での上流準中性から自動で求めます。

| `sheath_state_result` の成分 | 単位・意味 |
| --- | --- |
| `evaluated` | 有限値としての評価に成功したか |
| `admissible`, `physical_status`, `physical_message` | 物理解の判定（Type A は上流接続も含む）に合格したか、そのステータスと理由 |
| `branch`, `boundary_potential_v`, `minimum_potential_v` | 評価した Type と電位 [V] |
| `ambient_electron_density_m3` | 背景電子の規格化 $`N_e`$ [m⁻³] |
| `neutrality_residual_m3` | 上流での電荷密度差 $`n_i - n_e - n_{\mathrm{em}}`$ [m⁻³] |
| `boundary_field_squared_v2_m2` | **符号を保持した**境界の $`E^2`$ [V²/m²]（負でも 0 に丸めない） |
| `electric_field_v_m` | Type の符号を持つ境界電場 [V/m]（$`E^2 < 0`$ のときは `NaN`） |
| `connection_residual_v2_m2` | Type A の $`-(2/\varepsilon_0)\int_{\phi_m}^{0} \rho_{\mathrm{upper}}\,d\phi`$ [V²/m²]（B / C は `0`） |
| `connection_residual_normalized` | 同じ接続残差の無次元量 $`R_A`$（下式、B / C は `0`） |
| `electron_inward_flux_m2_s`, `ion_inward_flux_m2_s` | 境界へ入る電子・イオンの数流束 [m⁻² s⁻¹] |
| `emitted_outward_flux_m2_s`, `emitted_escape_flux_m2_s`, `emitted_return_flux_m2_s` | 放出電子の外向き・脱出・戻りの数流束 [m⁻² s⁻¹] |
| `net_current_a_m2` | $`+z`$ 向きの通常電流 [A/m²] |

> [!WARNING]
> **`status == SHEATH_OK` は「試行状態を有限値として評価できた」ことを意味し、物理的な完成解であることは意味しません。**
> - `admissible = .false.` でも、符号付き `boundary_field_squared_v2_m2` や残差は外側の方程式を解くのに利用できます。
> - `electric_field_v_m` を使う前に、必ず `state%admissible` または `state%boundary_field_squared_v2_m2 >= 0.0_dp` を確認してください。

**Type A の規格化接続残差**：電位尺度 $`V_s =`$ `plasma%emission%potential_scale(plasma%electron_temperature_ev)`、SI の接続残差 $`R_{\mathrm{conn}} =`$ `connection_residual_v2_m2` に対して

```math
R_A = \frac{R_{\mathrm{conn}} \cdot \varepsilon_0 \sqrt{V_s}}{e\,n_{i\infty}\,(-\phi_m)^{3/2}}
```

です（浅い極小で積分区間が縮むだけで残差が小さく見える効果を $`(-\phi_m)^{3/2}`$ で除いています）。

**高度な引数 `electron_normalization_m3`**：急峻な bin スペクトルの端点等で、外側方程式の根が隣接する binary64 電位の間に落ちる場合のための引数です（通常は省略）。Type B / C（かつ $`\phi_H \ne 0`$）でのみ指定でき、**現在電位の直前・直後の binary64 値における中性密度 $`N_e`$ の間**に厳密に制限されます（範囲外は `SHEATH_INVALID_ARGUMENT`）。指定した $`N_e`$ で密度・電場・電流を一貫して再計算し、準中性残差と物理解判定の許容値は一切緩めません。

**使用例**：

```fortran
program static_example
  use sheath_model
  implicit none
  type(plasma_input) :: plasma
  type(sheath_state_result) :: state
  integer(i32) :: status
  character(len=256) :: message

  plasma%electron_drift_mps = 0.0_dp
  plasma%emission = binned_emission( &
      [0.0_dp, 1.0_dp, 3.0_dp, 8.0_dp], [2.0e12_dp, 5.0e11_dp, 1.0e11_dp])
  call evaluate_sheath_state(plasma, 'B', 0.5_dp, state, status, message)
  if (status /= SHEATH_OK) stop 1
  print *, state%boundary_field_squared_v2_m2, state%net_current_a_m2
  if (state%admissible) print *, state%electric_field_v_m
end program static_example
```

---

<a id="解マップと-continuation"></a>

## 6. 解マップと continuation

解マップ（Atlas）は、受理済みの物理解を無次元座標で記録する呼び出し側所有の表です。問い合わせ時の初期値生成と continuation の出発点にのみ使い、**問い合わせでは毎回元の方程式を解き直します**（解マップを自動更新しません）。

- `sheath_equilibrium_atlas`：$`J_z = 0`$ 用（6 次元キー、Python の `EquilibriumAtlas` とテキスト形式を共有）
- `sheath_field_atlas`：$`E_H`$ 指定用（$`E_H`$ を加えた 7 次元キー）

```fortran
call solver%build_equilibrium_atlas(inputs, atlas, status, message [, report, deflation])
call solver%build_field_atlas(inputs, field_atlas, status, message [, report, deflation, max_roots])

solver%equilibrium_atlas = atlas   ! 以後の求解で初期値・continuation に使用
call solver%solve_equilibrium(query, root, status, message, diagnostics)
```

**`sheath_solver` の解マップ構築・登録メソッド**：

| メソッド | 動作 |
| --- | --- |
| `solver%build_equilibrium_atlas(inputs, atlas, status, message [, report, deflation])` | 入力配列を解いて既存の表に追加し、後から見つかった近傍解で未解決点を再探索する。`deflation` 既定は `.false.` |
| `solver%build_field_atlas(inputs, atlas, status, message [, report, deflation, max_roots])` | $`E_H`$ 指定版の表を構築・追加する |
| `solver%add_equilibrium_to_atlas(input, root, atlas, status, message [, component])` | 既存の $`J_z = 0`$ 解を元の方程式・物理解判定で検査してから登録する |
| `solver%add_field_to_atlas(input, root, atlas, status, message [, component])` | 既存の $`E_H`$ 指定解を同様に検査してから登録する |

- `report(3, n)`（`integer(i32), allocatable`）は Type（A/B/C）× 入力ごとのステータスを返します（指定しなかった Type は `SHEATH_INVALID_ARGUMENT`）。
- 構築の `SHEATH_OK` は有限の探索が完了したことを意味し、全入力で解が見つかったことは保証しません。
- `component` は Type 内の解の族を区別する正の整数です（省略時は近傍距離で自動付与。数学的な連結性の証明ではありません）。異なる bin スペクトル形状の記録は問い合わせに使用しません。

**解マップ型の操作**：

| 操作・成分 | 意味 |
| --- | --- |
| `atlas%size()` | 登録点数 |
| `atlas%point(i)` | $`i`$ 番目の `sheath_atlas_point`（成分：`branch`, `component`, `key(:)`, `coordinates(3)`, `spectrum_shape(:)`） |
| `atlas%clear()` | 全登録を削除 |
| `atlas%write(unit, iostat)` / `atlas%read(unit, iostat)` | 版付きテキスト形式での入出力（`unit` は `formatted` で開く）。読み込み失敗時は元の表を変更しない |
| `atlas%options` | `sheath_atlas_options`（既定：`neighbors = 8`, `max_distance = 1.0`, `interpolate = .true.`, `component_distance = 0.75`） |

実例は [example/solution_atlas.f90](../example/solution_atlas.f90) および [example/field_atlas.f90](../example/field_atlas.f90) を参照してください。

---

<a id="探索の診断"></a>

## 7. 探索の診断（`sheath_search_diagnostics`）

すべての成分は **A / B / C 順の長さ 3 の配列** です。

| 成分 | 意味 |
| --- | --- |
| `searched(3)`, `excluded(3)` | その Type を探索したか、解析条件で除外したか |
| `starts(3)`, `unconverged(3)`, `rejected(3)`, `profile_failures(3)` | 初期値試行数、未収束数、物理条件による棄却数、プロファイル評価失敗数 |
| `roots_found(3)`, `best_residual(3)` | 見つかった根の数、観測した最小残差 |
| `evaluations(3)`, `iterations(3)`, `lm_steps(3)`, `brackets(3)` | 残差評価回数、反復回数、LM ステップ数、括弧付け回数 |
| `atlas_starts(3)`, `atlas_hits(3)`, `continuation_steps(3)`, `continuation_retries(3)`, `deflations(3)` | 解マップ・continuation・deflation の利用回数 |
| `subdivisions(3)`, `tangencies(3)`, `invalid_evaluations(3)` | スカラー探索の細分化回数・接根検出数・無効評価点数 |

採用解が見つかった場合でも、別初期値での未収束回数はそのまま残ります。採用解がなく棄却と未収束が混在する場合は `SHEATH_NUMERICAL_FAILURE` です。

---

<a id="fixed-reservoir"></a>

## 8. 遠方固定モデル（`fixed_reservoir_solver`）

遠方 0 V のリザーバーの電子分布と密度を固定し、有限箱または外側領域付きモデルで閉じる解法です（仮定と各枝の意味は [物理モデル：遠方固定モデル](model/fixed/index.md#fixed-reservoir)）。Python の `classify_branch`・`solve_finite_column`・`solve_presheath` と同じ物理・同じ既定値を持ち、Fortran ではさらに壁電位を指定した解（壁電流が出力）を解けます。シミュレータとの結合は [遠方固定モデルを外部解にする](coupling.md#fixed-reservoir-coupling) を参照してください。

```fortran
program fixed_reservoir_example
  use sheath_model
  implicit none
  type(fixed_reservoir_input) :: reservoir
  type(fixed_reservoir_solver) :: solver
  type(finite_column_result) :: column
  type(presheath_result) :: outer
  integer(i32) :: status
  character(len=256) :: message

  ! 遠方 0 V: 4 eV・壁向き 400 km/s の電子と、温かいイオン
  reservoir%electrons = [maxwellian_electrons(20e6_dp, 4.0_dp, 400e3_dp)]
  reservoir%ion_density_m3 = 20e6_dp
  reservoir%ion_entry_speed_mps = 400e3_dp
  reservoir%ion_temperature_ev = 10.0_dp
  ! 36 uA/m^2・2.2 eV の半 Maxwell 放出（規格化密度で指定。binned_emission も可）
  reservoir%emission = maxwellian_emission(9.0544e8_dp, 2.2_dp)

  solver%height_m = 56.5_dp
  call solver%solve_finite_column(reservoir, column, status, message)
  if (status /= SHEATH_OK) stop 1
  call solver%solve_presheath(reservoir, 'auto', outer, status, message)
  if (status /= SHEATH_OK) stop 1
  print '(a,a,f8.4,a)', 'finite column ', column%branch, column%wall_potential_v, ' V'
  print '(a,a,f8.4,a)', 'presheath ', trim(outer%branch), outer%wall_potential_v, ' V'
end program fixed_reservoir_example
```

<a id="fixed-reservoir-input"></a>

### 入力（`fixed_reservoir_input`）

| 成分 | 既定値 | 制約・意味 |
| --- | --- | --- |
| `electrons(:)` | 未確保 | 遠方の電子成分（`reservoir_electrons`）の配列。1 成分以上が必要で、各成分の分布を足し合わせる |
| `ion_density_m3`, `ion_entry_speed_mps`, `ion_temperature_ev`, `ion_pressure_factor`, `ion_mass_kg`, `electron_mass_kg` | `plasma_input` と同じ | `plasma_input` と同じ意味と制約（温かいイオンの入口は超音速）。結合の閉じ方 `'rarefaction'` に渡すときだけ、`ion_entry_speed_mps` は 0 や負でもよい（[希薄波モデルの面の条件](coupling.md#rarefaction-coupling)） |
| `emission` | `plasma_input` と同じ | 境界の放出源。`maxwellian_emission` または `binned_emission`（求解には正の外向き流束が必要） |

電子成分はコンストラクタ関数で作ります。密度は全速度域の数密度 [m⁻³] です。

| 関数 | 成分 |
| --- | --- |
| `maxwellian_electrons(density_m3, temperature_ev [, drift_mps])` | 壁向き法線ドリフト `drift_mps` [m/s]（既定 0）の Maxwell 分布 |
| `kappa_electrons(density_m3, core_temperature_ev, kappa)` | 中心静止の $`\kappa`$ 分布（有限流束のため $`\kappa > 1`$） |

`reservoir_electrons` の成分は `density_m3`, `temperature_ev`, `drift_mps`, `kappa`（`0` が Maxwell）です。外側領域付きモデルでは遠方が準中性（電子密度の和 $`=`$ `ion_density_m3`、相対 $`10^{-10}`$ 以内）である必要があります。

<a id="fixed-reservoir-solver"></a>

### ソルバー（`fixed_reservoir_solver`）

閉じ方と数値設定を保持します。求解メソッドはすべて `intent(in)` で、前回の解を保持しません。

| 成分 | 既定値 | 制約・意味 |
| --- | --- | --- |
| `closure` | `'crossflow'` | 結合 API が外部解に使う閉じ方（16 文字）：`'crossflow'`（横流れモデルの内層。端の条件は `'nonlinear'`）、`'crossflow_linear'`（同じ内層で端の条件が `'linear'`。どちらも [第 9 節](#steady-connection) の `solve_crossflow_layer`）、`'rarefaction'`（希薄波モデル。[第 12 節](#rarefaction-model) の `solve_rarefaction_sheath`）、`'presheath'`（外側領域付き）、`'finite_column'`（有限箱）。横流れモデルの閉じ方は天体の幾何にも横流れの速さにも依らず、横流れモデルと希薄波モデルの閉じ方はこのソルバーに数値設定を持たない。求解メソッドは閉じ方を問わず呼べる |
| `height_m` | `0.0` | 有限箱の高さ $`H`$ [m]。有限箱の求解では正が必要 |
| `column_points`, `column_order` | `2049`, `80` | 有限箱の電位点数（129 以上）と求積次数（24 以上） |
| `presheath_nodes`, `presheath_order`, `far_tau` | `33`, `96`, `16.0` | 外側領域の collocation 節点数（9 以上の奇数。fold 端の `B_out` では折り返し領域の、谷が正の `A`・`B_nw`・正則な端の `B_out` では外側全体の節点。数を保存する置換では `A` と `C` の外側もこの点数で、fold 端の `B_out` は谷の先をさらに `presheath_nodes - 1` 点で解く）、軌道積分の求積次数（24 以上）、外側を解く距離 $`\tau`$ の上限（1〜50） |
| `presheath_replacement` | `'time'` | 外側領域の置換則（[置換則](model/fixed/replacement.md#置換則)）：`'time'`（滞在時間に比例）、`'distance'`（距離に比例）、`'conserving'`（数を保存）のどれか（10 文字）。Python の `replacement` と同じ。`'conserving'` は遠方の分布が電流を持たない入力（電子の正味流束とイオンの流束の差が相対 $`10^{-6}`$ 以内）だけを受け付け、違えば `SHEATH_INVALID_ARGUMENT`（[数を保存する置換](model/fixed/replacement.md#数を保存する置換)） |
| `ratio_tolerance`, `scan_points` | `1e-7`, `96` | 分岐判定の比の許容値（正）と谷の深さの走査点数（8 以上） |

| メソッド | 動作 |
| --- | --- |
| `solver%classify_branch(input, criterion, status, message)` | 仮の中性谷底での分岐判定（[判定の定義](model/fixed/branch-criterion.md#fixed-criterion)）→ `fixed_branch_criterion` |
| `solver%solve_finite_column(input, column, status, message [, branch])` | 有限箱の零電流解 → `finite_column_result`。`branch` は `'auto'`（既定：0 V で全放出が脱出するなら `C`、そうでなければ `B` の単調解を先に試し、高さに届かなければ谷のある `A`）、`'A'`、`'B'`、`'C'` |
| `solver%solve_presheath(input, branch, solution, status, message [, seed])` | 外側領域付きの零電流解 → `presheath_result`。`branch` は `'A'`、`'B_out'`、`'B_nw'`、`'C'`、または `'auto'`（[決まった順](model/fixed/branches.md#presheath-branches) に試し、最初に解けた枝を返す。順は計算時間のためで、安定性による選択ではない）。`seed` は近い条件の fold 端の `B_out` 解の `solution%seed` で、`'B_out'` と `'auto'`（`B_out` を試すとき）に使う。`'auto'` で全枝が失敗したときの `message` は枝ごとの理由を縦棒で区切ってつなぎ、`status` はいずれかの枝が数値的に失敗していれば `SHEATH_NUMERICAL_FAILURE`、そうでなければ `SHEATH_NO_PHYSICAL_SOLUTION` |
| `solver%solve_finite_column_at_wall(input, wall_potential_v, columns, status, message)` | 壁電位を指定した有限箱の解をすべて返す（`allocatable` 配列）。壁電位の符号に応じた単調解（正なら B、負なら C）と、谷の深さの走査で見つかった A の全根（深さの昇順） |
| `solver%solve_presheath_at_wall(input, wall_potential_v, solutions, status, message [, branch, seed])` | 壁電位を指定した外側領域付きの解（`allocatable` 配列）。`branch` 既定 `'auto'` は、負の壁電位で `C`・`A`、0 V 以上で `A`・`B_out`・`B_nw` を試す（`B_out` は `A` が見つからないときだけ）。`seed` は `B_out` の継続に使う。`presheath_replacement = 'conserving'` では解かず、`SHEATH_INVALID_ARGUMENT` を返す（壁電流を遠方へ運ぶ解になり、電流を持たない遠方の分布とつながらないため） |

- **壁電位を指定した解**：零電流の条件を外し、壁電流を `current_residual_a_m2` に出力します（[壁電位を指定した解](model/fixed/at-wall.md#fixed-reservoir-at-wall)）。見つからない枝は飛ばし、配列が空のときは、いずれかの枝が数値的に失敗していれば `SHEATH_NUMERICAL_FAILURE`、そうでなければ `SHEATH_NO_PHYSICAL_SOLUTION` です。配列は失敗時も長さ 0 で確保されます。
- **走査の限界**：有限箱の A は谷の深さを有限個の点で走査します。無効な軌道の格子点に挟まれた格子より狭い有効な深さの窓や、走査で分解できないほど近い 2 根は見落とすことがあります。
- **計算時間の目安**（release ビルド・1 コア、既定設定）：有限箱は壁電位 1 点あたり（`column_points = 1025`）0.3〜0.5 s です。外側領域の零電流解（`'auto'`）は、谷が 0 V 以下の `A`、`C`、fold 端の `B_out` で約 1 s、正則な端の `B_out` で約 1.5 s、`B_nw` と谷が正の `A` で約 3 s です。壁電位を指定した解は、枝を指定すれば 1 点あたり 1〜3 s です。`'auto'` では解けない枝の失敗を待つ分だけ長くなり、fold 端の `B_out` で約 3 s、`B_nw` で約 5 s、正則な端の `B_out` で約 12 s、谷が正の `A` で約 40 s かかります。`presheath_order = 48` にしても、谷が 0 V 以下の `A` と `C` が 3〜4 割速くなるだけです。距離に比例する置換（`presheath_replacement = 'distance'`）では、谷が正の `A` の連立が収束せずに棄却されるまで時間がかかり、ドリフトなし 60° の `'auto'`（`B_nw` を返す）は約 145 s です（滞在時間に比例する置換では約 3 s）。数を保存する置換（`'conserving'`）は倍率 1 の解から外側を解き直すので、枝を指定して、端が負の `A` で約 4 s、`C` と `B_nw` で約 6 s、fold 端の `B_out` で約 25 s かかります（`B_nw` を `'auto'` で解くと約 42 s）。

<a id="fixed-reservoir-results"></a>

### 結果型

**`fixed_branch_criterion`**：

| 成分 | 意味 |
| --- | --- |
| `outcome` | `'A'`、`'B'`、`'marginal'`、`'no_current'`（放出 0、または障壁なしの電子流束がイオン流束以下）、`'no_minimum'`（走査点で谷の電子過剰がすべて負）、`'unresolved'`（候補を一意に絞れない） |
| `neutral_depth_v`, `emission_barrier_ev`, `ratio`, `effective_emission_temperature_ev` | 中性谷底の深さ [V]、壁〜谷の放出障壁 [eV]、位相空間密度比 $`R`$、$`\Gamma_{\mathrm{esc}} / g(B)`$ [eV]。`A`・`B`・`marginal` のときだけ設定 |

**`finite_column_result`**：

| 成分 | 単位・意味 |
| --- | --- |
| `valid`, `branch` | 有効な解か、枝（`'A'` / `'B'` / `'C'`） |
| `wall_potential_v`, `minimum_potential_v`, `wall_field_v_m` | 壁電位、最低電位（A は谷、B は 0、C は壁）[V]、壁の電場 $`-d\phi/dz`$ [V/m] |
| `escaping_flux_m2_s` | 上端から抜ける放出電子の数流束 [m⁻² s⁻¹] |
| `minimum_height_m`, `monotone_max_height_m` | 谷の高さ [m]、単調解（`C` の領域では `C`、それ以外は `B`）で届く最大高さ [m]（有限の上限がなければ `huge`。`A` 解でも入る） |
| `current_residual_a_m2` | 壁の $`+z`$ 向き通常電流 [A/m²]（壁へ向かう電子が正）。零電流解ではほぼ 0、壁電位を指定した解では出力 |
| `z_m(:)`, `potential_v(:)`, `field_v_m(:)` | 壁（0 m）から上端 $`H`$ までのプロファイル |

**`presheath_result`**：

| 成分 | 単位・意味 |
| --- | --- |
| `valid`, `branch` | 有効な解か、枝（`'A'` / `'B_out'` / `'B_nw'` / `'C'`、5 文字） |
| `replacement` | 解いた置換則（`'time'` / `'distance'` / `'conserving'`、10 文字） |
| `wall_potential_v`, `band_potential_v` | 壁電位と準中性域の端の電位 [V] |
| `has_minimum`, `minimum_potential_v` | 谷があるか（`B_nw` は `.false.`）と谷の電位（`C` では壁電位）[V] |
| `wall_field_v_m` | 壁の電場 [V/m] |
| `current_residual_a_m2`, `outer_neutrality_residual_m3` | 壁電流（`finite_column_result` と同じ符号）と外側領域の準中性残差 [m⁻³] |
| `outer_tau(:)`, `outer_potential_v(:)` | 外側領域の距離 $`\tau`$（端 $`\tau = 0`$ から、置換長 $`\ell`$ を単位とする。滞在時間に比例する置換では $`\ell = v_{\mathrm{ref}} t_{\mathrm{conv}}`$）と電位 [V] |
| `outer_current_a_m2(:)` | 外側の各節点の法線電流密度 [A/m²]。`current_residual_a_m2` と同じ符号で、$`e`$（電子の正味流束 − イオンの流束）。`'conserving'` では全ての節点で端の値 |
| `outer_time_share(:)`, `outer_amplitude(:)` | 隣り合う外側の節点の間ごとの、時間に比例する率の割合 $`a`$（`'time'` で 1、`'distance'` で 0）と置換先の倍率 $`\gamma`$（`'time'` と `'distance'` で 1）。要素数は `outer_tau` より 1 少ない |
| `time_share_coefficient` | `'conserving'` の係数 $`\beta`$ [$`\mathrm{V}^{-1/2}`$]。ほかの置換則では 0 |
| `sheath_z_m(:)`, `sheath_potential_v(:)`, `sheath_field_v_m(:)` | 無衝突シースのプロファイル（壁から準中性域の端へ、漸近端の手前で停止） |
| `replaced_return_energy_ev(:)`, `replaced_return_flux_m2_s_ev(:)`, `replaced_return_bin_flux_m2_s(:)` | 外側領域で折り返し、置換されて壁へ戻る放出電子の表：遠方エネルギー（昇順）[eV]、遠方エネルギーあたりの数流束 [m⁻² s⁻¹ eV⁻¹]、隣り合うエネルギーの間の数流束 [m⁻² s⁻¹]（要素数は 1 少ない）。谷が正の `A`、`B_out`、`B_nw` で設定され、他の枝では長さ 0 |
| `seed` | fold 端の `B_out` の継続用 `outer_well_seed`。他の枝では成分が 0（`minimum_tau = 0`） |

**`outer_well_seed`**：成分は `minimum_depth_v`、`band_above_minimum_v`、`minimum_tau`、`escaping_flux_m2_s` と、任意の経路 `path_coordinate(:)`（0 = 谷 から 1 = 帯 へ厳密に増加）・`path_tau(:)` です（Python の `OuterWellSeed` と同じ量）。通常は前回の結果の `seed` をそのまま渡します。

---

<a id="steady-connection"></a>

## 9. 横流れモデル（`solve_crossflow_layer` / `solve_crossflow_exterior` / `solve_crossflow_sphere` / `solve_crossflow_disk`）

日照面の上の定常シースを、磁化された外側を通して太陽風へつなぐ既定のモデルです（物理と仮定は [物理モデル：横流れモデル](model/steady/index.md#steady-connection)）。壁から準中性の端までの内層は `solve_crossflow_layer` が解き、`solve_crossflow_exterior` は端から風までの非線形の外側（高さ ÷ 経過時間だけで決まる電位）を、`solve_crossflow_sphere` / `solve_crossflow_disk` は球の昼側・円板の幾何で、端から遠方までの外側を加えます。`solve_crossflow_at_wall` は、零電流解の外側を固定したまま、壁電位を指定した内層を解きます。Python の同名の関数と同じ物理・同じ既定値で、成分名と意味は Python の同名の dataclass（[Python API Part 1](python-api.md#steady-connection)）と同じです。粒子シミュレータとの結合では、`fixed_reservoir_solver%closure` の既定 `'crossflow'` がこのモデルの内層を外部解にします（[横流れモデルの面の条件](coupling.md#steady-coupling)）。

球の昼側を壁から遠方まで解く実行例 [steady_sphere](../example/steady_sphere.f90) です（`fpm run --example steady_sphere`）。

```fortran
program steady_sphere
  use sheath_model
  implicit none
  real(dp), parameter :: qe = 1.602176634e-19_dp, me = 9.1093837015e-31_dp
  type(fixed_reservoir_input) :: wind
  type(crossflow_sheath) :: sheath
  type(crossflow_profile) :: profile
  integer(i32) :: status
  character(len=512) :: message

  wind%electrons = [maxwellian_electrons(20e6_dp, 12.0_dp, 400e3_dp)]
  wind%ion_density_m3 = 20e6_dp
  wind%ion_entry_speed_mps = 400e3_dp
  wind%ion_temperature_ev = 10.0_dp
  wind%emission = maxwellian_emission(1.0_dp, 2.2_dp)
  wind%emission = wind%emission%with_outward_flux(36e-6_dp/qe, me)   ! 36 uA/m^2

  call solve_crossflow_sphere(wind, sheath, status, message)   ! 月の半径・330.9 km/s・太陽天頂角 45°
  if (status /= SHEATH_OK) error stop trim(message)
  call sheath%profile_at([0.0_dp, sheath%layer%minimum_height_m, 100.0_dp, 1e5_dp, 1e7_dp], profile, status, message)
  if (status /= SHEATH_OK) error stop trim(message)
  print '(5f9.3)', profile%potential_v   ! 3.787 -4.511 -4.004 -3.950 -0.433
end program steady_sphere
```

内層だけを解く `solve_crossflow_layer` と、壁電位を指定した解の実行例は [steady_wall_scan](../example/steady_wall_scan.f90) です（[壁電位を指定した解](#steady-at-wall)）。冷たい風（3.5 eV）の Type B で、非線形の外側（`solve_crossflow_exterior`）と `exterior = 'nonlinear'` の球を解く実行例は [steady_cold_wind](../example/steady_cold_wind.f90) です（`fpm run --example steady_cold_wind`。壁 9.411 V、端 −0.033 V、外側の最低点 −0.099 V）。

放出スペクトルは `input%emission = binned_emission(edges, flux)` とします。`edges` に法線運動エネルギーの境界 N+1 個 [eV]、`flux` に区間ごとの積分数流束 N 個 [m⁻² s⁻¹] を渡します。[steady_spectrum](../example/steady_spectrum.f90) は同じ総流束の半 Maxwell 源と 2 温度の bin 源を `solve_crossflow_exteriors` でまとめて解きます（`fpm run --example steady_spectrum --profile release`）。

### 求解

| 呼び出し | 動作 |
| --- | --- |
| `call solve_crossflow_layer(input, result, status, message [, exterior, secondaries, start, reflection])` | 壁から準中性の端までの零電流の内層 → `inner_layer`。`exterior` は端に入ってくる電子の条件（[端の条件](model/steady/inner-layer.md#steady-edge-condition)）で、`'nonlinear'`（既定）は端に入る風の電子の軌道を未擾乱の風までたどり、天体の幾何も横流れの速さも含まない。`'linear'` は外側の定常な線形応答。形（Type A：内層の中に谷、Type C：壁が最低、Type B：壁が最高）は [形の判定](model/steady/inner-layer.md#steady-branch-decision) の順に解き、Type B は `'nonlinear'` だけにある。`secondaries` を渡すと、一次放出に加えて Sternglass 二次電子放出を同時に解く（bin 源と組めるのは `'linear'` だけ）。`reflection` を渡すと、壁に当たった風の電子の一部が同じ法線エネルギーで戻る（Type A・C だけ）。`start` に近い入力の `inner_layer`（Type A・C、同じ `exterior`）を渡すと、その根から反復を始め、受理されなければ `start` なしと同じ探索をする（[前の解から始める](coupling.md#fixed-start)） |
| `call solve_crossflow_exterior(input, result, status, message [, secondaries])` | 非線形の条件の内層と、それに続く非線形の外側（[非線形の外側](model/steady/exterior.md#steady-nonlinear-exterior)）→ `crossflow_exterior`。端から未擾乱の風までの電位を、高さ ÷ 経過時間の関数として返す。幾何を取らない |
| `call solve_crossflow_exteriors(inputs, results, statuses, messages [, secondaries])` | `fixed_reservoir_input` の 1 次元配列を一括で解く。半 Maxwell 源と bin 数の異なる放出源を同じ配列に含められる。呼び手が同じ長さの `crossflow_exterior`、整数の状態、文字列の診断の配列を用意する。入力と同じ順で、失敗時もほかの条件の解は有効。OpenMP ビルドでは複数件を条件ごとに並列化する |
| `call solve_crossflow_sphere(input, result, status, message [, radius_m, transverse_speed_mps, solar_cosine, exterior, secondaries, reflection])` | 半径 `radius_m` [m] の球の昼側 → `crossflow_sheath`。`transverse_speed_mps` [m/s] は磁場に垂直な風の速さ、`solar_cosine` は太陽天頂角の余弦 $`0 < \mu \le 1`$。`exterior` は内層の端の条件と、それに続く外側：`'linear'`（既定）は線形のモードの和、`'nonlinear'` は非線形の外側を日照面で平均したもの（[日照面の投影](model/steady/exterior.md#steady-projection)）。`reflection` は `'linear'` だけ |
| `call solve_crossflow_disk(input, result, status, message [, radius_m, transverse_speed_mps, exterior, secondaries, mobile_ions, reflection])` | 半径 `radius_m` の一様な円板 → `crossflow_sheath`。`exterior`・`secondaries`・`reflection` は球と同じ。`mobile_ions`（既定 `.false.`）を真にすると線形の外側の内層で冷イオンの加速を含める |

- `input` は `fixed_reservoir_input`（[入力](#fixed-reservoir-input)）。電子は `maxwellian_electrons` の成分に限り（$`\kappa`$ 成分は不可）、遠方で中性かつ電流 0（電子密度の和 $`=`$ `ion_density_m3`、電子の内向き流束の和 $`=`$ イオンの流束、相対 $`10^{-12}`$ 以内）が必要です。放出源 `input%emission` は正の外向き流束を持つ Maxwell 源か bin 源で、表面の実面積あたり、照射角の係数を含めた量です。
- 壁が返す電子の条件は 2 つの型で渡します（[式と適用範囲](model/surface.md)）。`crossflow_secondaries` の成分は `peak_yield`（既定 0）、`peak_energy_ev`（350）、`temperature_ev`（3）、`perpendicular_temperature_ev`（0）と、面に対して動く層のための `approach_ev`（0。層の速さで動く電子のエネルギー。層が面から離れるなら正、面へ近づくなら負）、`release`（1。放出のうち磁場に沿って出る割合）です。型束縛関数 `struck(energy_ev)` は層の中の壁での法線エネルギーから面に当たるエネルギーを、`outrun()` は層に入れる二次電子のエネルギーの下限の平方根を返します。磁力線移流の交点は後の 2 つを自分で設定するので、内層だけを解くときは既定のままにします。`crossflow_reflection(energy_ev, fraction)` は、壁での法線エネルギー [eV]（0 以上で昇順）と戻る割合（0 以上 1 未満）の、同じ長さの表です。間は単調な 3 次式、外は端の値で、型束縛関数 `at(energy_ev)` が割合を返します。3 つ目の成分 `approach_ev`（0）は `crossflow_secondaries` のものと同じで、0 でなければ、電子は面から見て同じ速さで戻り、表のエネルギーも面から見た値になります（[動く層での式](model/surface.md#surface-reflection)）。
- 球・円板で省略した幾何は公開定数 `CROSSFLOW_DEFAULT_RADIUS_M`（1737.4 km）、`CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS`（468 km/s × sin 45° ≈ 330.9 km/s）、`CROSSFLOW_DEFAULT_SOLAR_COSINE`（cos 45° ≈ 0.7071）です（[既定の幾何](model/steady/index.md#steady-defaults)）。半径と速さは正の有限値です。風の速さとコーン角から横流れ・太陽天頂角・法線ドリフトをそろえる方法は [風の向きとコーン角](model/steady/index.md#steady-cone-angle) にあります。
- `status`：引数の不正（`'nonlinear'`・`'linear'` 以外の `exterior` を含む）は `SHEATH_INVALID_ARGUMENT`、内層の零電流解が見つからない（`'linear'` での Type B の条件、Type B の戻ってきた電子の条件の残差が許容値を超える条件など。[Type B の制約](model/steady/inner-layer.md#steady-type-b)）・求積の次数で結果が変わる・外へ出るモードが端を再現しない・非線形の外側の最小二乗が収束しないか誤差が許容値を超えるときは `SHEATH_NUMERICAL_FAILURE` か `SHEATH_NO_PHYSICAL_SOLUTION` です。`message` は内層で最初に棄却された候補の理由、または外側の診断です。外側の最終残差が許容値を超えた場合は、密度と圧力の誤差と許容値を示します。`solve_crossflow_exterior`、`solve_crossflow_sphere`、`solve_crossflow_disk` は、失敗時に `result` を既定値（配列は未割り付け）に戻します。`solve_crossflow_layer` の失敗時の `result` は使いません。

### 結果型

**`inner_layer`**：`exterior`（解いた端の条件、9 文字）、`branch`（`'A'` / `'B'` / `'C'`、1 文字。`'B'` は `'nonlinear'` だけ）、`edge_potential_v`、`minimum_potential_v`、`wall_potential_v`、`minimum_height_m`、`escaping_flux_m2_s`、`secondary_flux_m2_s`、`secondary_yield`、`returned_flux_m2_s`、`returned_speed_mps`（Type B で外側から戻ってくる放出電子の流束と速さの上限。A・C では 0）、`reflected_flux_m2_s`（壁が反射した電子の流束。磁気ミラーで跳ね返った電子も含む）、`ion_density_change`、`similarity_minimum_excluded`（論理値）と、配列 `inward_speed_mps`、`speed_weights_mps`、`inward_vdf_s_m4`、`wind_inward_speed_mps`、`z_m`、`potential_v`、`electric_field_v_m`、`electron_density_m3`、`emitted_electron_density_m3`。意味は Python の [`InnerLayer`](python-api.md#steady-connection) と同じで、Type B では `minimum_potential_v` が端の電位、`wind_inward_speed_mps` が戻ってきた放出電子の節点で NaN です。

**`crossflow_exterior`**：`layer`（`inner_layer`、`exterior` は `'nonlinear'`）、`speed_mps(:)`（高さ ÷ 経過時間の節点 [m/s]。先頭の 0 が端、最後が未擾乱の風）、`potential_v(:)`（節点の電位 [V]。節点の間は直線）、`minimum_potential_v`、`minimum_speed_mps`（外側の最も低い節点。内層の谷は含まない）、`returned_speed_mps`（外側の軌道が端へ戻す放出電子の速さの上限 [m/s]。端へ戻る電子がなければ 0）、`density_error`、`pressure_error_v`、`edge_mismatch`（最小二乗で残った誤差の指標）。意味は Python の `CrossflowExterior` と同じです。

**`crossflow_sheath`**：`radius_m`、`transverse_speed_mps`、`solar_cosine`（円板では 0）、`layer`（`inner_layer`。`exterior` は球・円板に指定した端の条件）、`similarity`（`crossflow_exterior`。`'nonlinear'` で解いたときの非線形の外側で、`'linear'` では配列が未確保）、`outward_speed_mps(:)`、`outward_weights_mps(:)`、`outward_vdf_s_m4(:)`、`mode_voltage_v(:)`、`mode_reach_m(:)`、`potential_integral_vm`、`field_bounds_v_m(2)`、`distribution_fraction_lower_bound` を持ち、意味は Python の `CrossflowSheath` と同じです。Fortran だけにある `reflected_vdf_s_m4(:)` は、`outward_vdf_s_m4` のうち壁が反射した風の電子の分布です。`'nonlinear'` では `outward_*` の配列は長さ 0、`distribution_fraction_lower_bound` は NaN です。型束縛手続き：

| 手続き | 動作 |
| --- | --- |
| `call sheath%profile_at(z_m, profile, status, message)` | 壁からの高さ `z_m(:)` [m]（有限・非負・厳密に増加、1 点以上）での合成した電位と電場 → `crossflow_profile` |
| `call sheath%reproject(result, status, message, radius_m, transverse_speed_mps [, solar_cosine])` | 非線形の内層・外側を保ち幾何を変える。結果には別の `crossflow_sheath` を渡す。余弦を省くと円板、(0, 1] なら球。線形解は `SHEATH_INVALID_ARGUMENT`。入射分布や入射角補正後の放出が変わる場合は解き直す |
| `call sheath%exterior_voltage_at(height_m, potential_v, status, message)` | 端からの高さ [m] での外側の電位 [V] |
| `call sheath%exterior_at(height_m, plane, status, message)` | 同じ高さでの外側の電位・電場・電子分布 → `exterior_plane`。`'nonlinear'` の解では `SHEATH_INVALID_ARGUMENT` |

**`crossflow_profile`**：`z_m`、`potential_v`、`electric_field_v_m`、`cell_charge_c_m3`、`cell_electron_density_m3`。**`exterior_plane`**：`potential_v`、`field_v_m`、`mismatch_fraction`、`inward_vdf_s_m4(:)`、`outward_vdf_s_m4(:)`。

<a id="steady-at-wall"></a>

### 壁電位を指定した解（`solve_crossflow_at_wall`）

零電流解の外側（端に入ってくる電子の分布と端の電位）を固定したまま、指定した壁電位で内層だけを解き、壁の電流を出力にします（仮定・式・適用範囲は [壁電位を指定した解](model/steady/at-wall.md#steady-at-wall)）。外側が応答する時間（天体の半径 ÷ 横流れの速さ。月で約 5 s）より十分短い時間にだけ成り立つ状態で、電流が 0 でなければ横流れモデルの定常解ではありません。結合の [`matching_states_at`](coupling.md#fixed-combined) は、横流れモデルの閉じ方でこの解を候補にします。

| 呼び出し | 動作 |
| --- | --- |
| `call solve_crossflow_at_wall(input, layer, wall_potential_v, states, status, message)` | 壁電位 `wall_potential_v` [V]（有限）での内層 → `type(crossflow_wall_state), allocatable :: states(:)`。`layer` は外側を固定する零電流解の `inner_layer`（どちらの端の条件で解いたものでも、`crossflow_sheath%layer` でもよい）で、通常は同じ `input` で解いたものを渡す。反射か二次電子を入れて解いた `layer` は `SHEATH_INVALID_ARGUMENT`。谷の深さの走査で見つかった Type A（谷の浅い順）、続いて Type C を返す。内層がなければ長さ 0 の配列と `SHEATH_NO_PHYSICAL_SOLUTION`。未求解の `layer`、Type B の `layer`、有限でない壁電位、上の入力の条件を満たさない `input` は `SHEATH_INVALID_ARGUMENT`。有限の走査なので根を見落とすことがある |
| `call edge_inward_table(layer, electron_mass_kg, edges, flux)` | 端に入ってくる電子の表（`pure`）。全エネルギー $`E = K - \phi`$ の bin 境界 `edges(:)` [eV]（先頭は端の $`-\phi_d`$）と bin ごとの数流束 `flux(:)` [m⁻² s⁻¹] を確保して返す。`solve_crossflow_at_wall` が固定する表で、結合の条件の `exterior_inward_*` と同じもの |

**`crossflow_wall_state`**：`branch`（1 文字）、`wall_potential_v`、`minimum_potential_v`、`top_potential_v`、`top_charge_excess`、`wall_field_v_m`、`inward_flux_m2_s`、`escaping_flux_m2_s`、`net_current_a_m2`、`ion_density_change`（Python の [`CrossflowWallState`](python-api.md#steady-at-wall) と同じ）。

実行例 [steady_wall_scan](../example/steady_wall_scan.f90)（`fpm run --example steady_wall_scan`）は、[第 9 節の例](#steady-connection) と同じ風と放出の零電流解（壁 3.912 V、谷 −4.324 V、端 −3.603 V）の外側を固定し、壁電位を零電流の壁の −2 V から +1.25 V まで 0.25 V 刻みで指定して、最低電位・上端の電位・上端の過剰・壁の電場・壁の電流を出力します。零電流の壁の 1.1〜1.2 V 上で谷が端に溶け、それより上の壁電位には内層がありません。

### 投影の重み

| 呼び出し | 動作 |
| --- | --- |
| `call disk_projection_weights(speed_edges_mps, height_m, radius_m, transverse_speed_mps, weights, status, message)` | 円板の投影の重み → `projection_weights`（成分 `mean(:)`、`field_per_m(:)`） |
| `call sphere_projection_weights(speed_edges_mps, height_m, radius_m, transverse_speed_mps, solar_cosine, weights, status, message)` | 球の昼側の投影の重み |

引数と重みの意味は Python の `disk_projection_weights` / `sphere_projection_weights` と同じです。

---

<a id="steady-tools"></a>

## 10. 定常の仮定の検査と時間発展

定常平面の必要条件、非線形の外側の検査、時間依存の平面です（[存在の検査と時間発展](model/steady/checks.md#steady-checks-family)）。成分名と意味は Python の同名の型（[Python API Part 4](python-api.md#steady-tools)）と同じで、Python の `None` は Fortran では未確保の配列です。入力の放出源は `input%emission` に入れます。

| Fortran | 結果型 | Python |
| --- | --- | --- |
| `call steady_outflow_above(input, wall_potential_v, minimum_potential_v, threshold_ev, result, status, message)` | `steady_outflow` | `steady_outflow_above` |
| `call steady_inflow_balance(input, wall_potential_v, minimum_potential_v, result, status, message)` | `inflow_balance` | `steady_inflow_balance` |
| `call steady_density_lower_bound(input, density_m3, status, message [, panels])` | 実数 [m⁻³] | `steady_density_lower_bound` |
| `call steady_ion_reflection_bound(input, potential_ceiling_v, result, status, message [, panels])` | `ion_reflection_bound` | `steady_ion_reflection_bound` |
| `call valley_density_upper_bound(input, minimum_drop_v, density_m3, status, message)` | 実数 [m⁻³] | `valley_density_upper_bound` |
| `call similarity_drop_lower_bound(inward_speed_mps, wind_inward_speed_mps, wind_speed_error_mps, drop_v, status, message [, electron_mass_kg])` | 実数 [V] | `similarity_drop_lower_bound` |
| `call solve_connection(input, end_omega_pe_t, result, status, message [, options])` | `connection_result` | `solve_connection` |
| `call result%barriers_at(height_m, charge_number, barriers, status, message)` | `energy_barriers` | `ConnectionSolution.barriers_at` |

- `input` は `fixed_reservoir_input`、ただし `steady_ion_reflection_bound` は `kinetic_wind_input`、`solve_connection` は両方を受け付けます（総称名。前者はイオンを等温流体、後者は運動論で解く）。
- `kinetic_wind_input` の成分は `electrons(:)`（`maxwellian_electrons` の成分）、`ion_temperature_ev`（正が必要）、`ion_mass_kg`、`electron_mass_kg`、`emission` です。イオンの密度と入射速度は電子から決まります（Python の `KineticWind` と同じ）。
- `connection_options` の成分と既定値は Python の `ConnectionOptions` と同じです。`connection_result` の速度分布は `(velocity, cell)` の順で、流体のイオンでは `ion_velocity_mps`・`ion_vdf_s_m4`・`ion_energy` が未確保、`track_emission` が偽なら `emitted_electron_*` が未確保です。エネルギーの収支は `kinetic_energy_budget`（成分 `change_j_m2`、`net_inflow_j_m2`、`electric_work_j_m2`、`residual_j_m2`）です。
- 入射電子をすべて集めてもイオンの流束に届かない入力では、`steady_density_lower_bound` と `steady_ion_reflection_bound` は `SHEATH_NO_PHYSICAL_SOLUTION` を返します。

---

<a id="steady-geometry"></a>

## 11. 斜め磁場と三次元の幾何

横流れモデルの仮定を外して調べる計算です（[斜め磁場と三次元の幾何](model/steady/geometry.md#steady-geometry)）。成分名と意味は Python の同名の型（[Python API Part 5](python-api.md#steady-geometry)）と同じです。3 成分のベクトルは長さ 3 の配列で、Python の `(N, 3)` の配列は Fortran では `(3, N)` です。

| Fortran | 結果型 | Python |
| --- | --- | --- |
| `call solve_magnetized_connection(wind, emission, normal, axial_field_t, end_omega_pe_t, monitor_height_m, result, status, message [, options])` | `magnetized_result` | `solve_magnetized_connection` |
| `call result%return_response(start_s, stop_s, delay_s, response, status, message [, wavevector_rad_m, angular_frequency_rad_s])` | `return_response` | `MagnetizedSolution.return_response` |
| `call reconstruct_column_voltage(normal, wind_velocity_mps, magnetic_field_t, density_m3, step_s, momentum_flux_excess_pa, normal_field_v_m, result, status, message [, electron_mass_kg])` | `column_voltage` | `reconstruct_column_voltage` |
| `call trace_magnetic_connection(observer_position_m, wind_velocity_mps, magnetic_field_t, body_radius_m, line, status, message)` | `magnetic_connection` | `trace_magnetic_connection` |
| `call line%ballistic_source(parallel_velocity_mps, source, status, message)` | `ballistic_source` | `MagneticConnection.ballistic_source` |
| `call line%project_electrons(density_m3, parallel_temperature_ev, perpendicular_temperature_ev, projection, status, message [, inward_drift_mps, electron_mass_kg])` | `electron_projection` | `MagneticConnection.project_electrons` |
| `call trace_electron_orbit(position_m, velocity_mps, wind_velocity_mps, magnetic_field_t, body_radius_m, crossing, status, message [, backward, electron_mass_kg])` | `electron_crossing` | `trace_electron_orbit` |
| `call crossing%through_sheath(profile, height_m, transit, status, message)` | `sheath_transit` | `ElectronCrossing.through_sheath` |
| `call exterior%initialize(normal, wind_velocity_mps, magnetic_field_t, height_m, time_s, potential_v, status, message [, electron_mass_kg])` | `planar_exterior` | `PlanarExterior(...)` |
| `call exterior%trace_electron(velocity_mps, launch_time_s, flight, status, message [, end_time_s])` | `exterior_flight` | `PlanarExterior.trace_electron` |
| `call maxwellian_gyro_escape(line, emission, parallel_speed_mps, result, status, message [, potential_drop_v, electron_mass_kg])` | `gyro_escape` | `maxwellian_gyro_escape` |
| `call linear_spherical_response(line, electron_temperature_ev, outward_temperature_ev, result, status, message [, outward_center_mps, gyro_emission, electron_mass_kg])` | `spherical_response` | `linear_spherical_response` |
| `call planar_charge_mode(wavenumber_rad_m, relative_permittivity, height_m, charge_c_m2, result, status, message)` | `mode_field` | `planar_charge_mode` |
| `call spherical_charge_mode(radius_m, degree, relative_permittivity, height_m, charge_c_m2, result, status, message)` | `mode_field` | `spherical_charge_mode` |

- `solve_magnetized_connection` は総称名で、`emission` に Maxwell の `emission_source` か `lambertian_spectrum`（成分 `total_energy_edges_ev(:)`、`bin_flux_m2_s(:)`）を受け付けます。風は `gyrotropic_wind`（成分 `velocity_mps(3)`、`axis(3)`、`electrons(:)`）と `gyrotropic_electrons` です。
- Python で `None` を返す場合（交点・接続がない）は、`magnetic_connection%connected`、`electron_crossing%hit`、`ballistic_source%hit` が `.false.` で、`status` は `SHEATH_OK` です。他の成分は命中・接続したときだけ有効です。
- `planar_exterior` の `potential_v` は `(size(height_m), size(time_s) - 1)` の順です。
- `planar_charge_mode` で $`k = 0`$ の全電荷が打ち消し合わないときは `SHEATH_NO_PHYSICAL_SOLUTION` です。

---

<a id="rarefaction-model"></a>

## 12. 希薄波モデル（`solve_rarefaction_sheath` / `solve_rarefaction_at_wall`）

イオンの法線速さが音速より遅い面と、面から遠ざかる面（低い太陽、夜側）で、壁の電位と、その上のシース・イオンの希薄波を求めます（物理と仮定は [物理モデル：希薄波モデル](model/rarefaction/index.md#rarefaction-model)）。Python の同名の関数と同じ計算で、結果の成分名と意味は Python の `RarefactionSheath`（[Python API Part 6](python-api.md#rarefaction-model)）と同じです。結合の閉じ方 `'rarefaction'` は [粒子シミュレータとの結合](coupling.md#rarefaction-coupling) にあります。

明暗境界の面（法線速さ 0、放出なし）を解く例です。太陽高度を変えた表、シースのプロファイル、壁電位を指定した解は、実行例 [rarefaction_wall](../example/rarefaction_wall.f90) にあります（`fpm run --example rarefaction_wall`）。

```fortran
program rarefaction_terminator
  use sheath_model
  implicit none
  type(rarefaction_input) :: wind
  type(rarefaction_sheath) :: sheath
  integer(i32) :: status
  character(len=512) :: message

  wind%electrons = [maxwellian_electrons(8.7e6_dp, 12.0_dp)]   ! 法線ドリフトなし
  wind%ion_speed_mps = 0.0_dp                                   ! 壁向きが正。負でもよい
  call solve_rarefaction_sheath(wind, sheath, status, message)
  if (status /= SHEATH_OK) error stop trim(message)
  print '(2f9.3,es11.3)', sheath%wall_potential_v, sheath%edge_potential_v, sheath%ion_flux_m2_s
  ! -46.133  -11.908  1.082E+11
end program rarefaction_terminator
```

### 入力（`rarefaction_input`）

| 成分 | 既定値 | 制約・意味 |
| --- | --- | --- |
| `electrons(:)` | 未確保 | 未擾乱のプラズマの電子成分（`reservoir_electrons`）。`maxwellian_electrons(density_m3, temperature_ev)` と `kappa_electrons(density_m3, core_temperature_ev, kappa)` を混合可。1 成分以上、法線ドリフトは 0、κ は 1.5 より大きく、コア温度は運動温度の (κ−1.5)/κ 倍。イオンの密度は電子の密度の和 |
| `secondaries` | `rarefaction_secondaries()` | `peak_yield`（非負、既定 0 で無効）、`peak_energy_ev`（正、既定 350 eV）、`temperature_ev`（正、既定 3 eV）で[入射電子による二次電子放出](model/rarefaction/night.md)を指定 |
| `emission` | 放出なし | 二次電子とは別に指定する壁の放出源（[放出源](#放出源)）。`maxwellian_emission` か `binned_emission`。bin 源は bin の中で法線エネルギーあたりの流束が一様として扱う。外向きの流束で与えるときは `with_outward_flux` を使う |
| `ion_speed_mps` | `0.0` | 未擾乱のイオンの法線速さ [m/s]。壁向きが正で、0 でも負でもよい（有限） |
| `ion_temperature_ev`, `ion_pressure_factor` | `0.0`, `1.0` | イオンの温度 [eV]（非負）と圧力の係数 $`\gamma`$（正）。圧力の係数 $`\gamma T_i`$ は一定 |
| `ion_mass_kg`, `electron_mass_kg` | 陽子、電子 | 質量 [kg]（正） |

### 求解

| 呼び出し | 動作 |
| --- | --- |
| `call solve_rarefaction_sheath(input, result, status, message [, monotone])` | 浮いた壁の `rarefaction_sheath`。論理値 `monotone` は既定で `.false.`（半 Maxwell 源・bin 源・二次電子ともに空間電荷制限解も探す）。`.true.` では単調解だけを探す |
| `call solve_rarefaction_at_wall(input, wall_potential_v, result, status, message)` | 壁電位 `wall_potential_v` [V]（有限・負）を指定した単調解。壁に流れる電流が `result%net_current_a_m2` に入る（[壁電位を指定した解](model/rarefaction/sheath.md#rarefaction-at-wall)） |
| `call rarefaction_sheath_profile(input, sheath, profile, status, message [, points, closest, wall_points])` | 解 `sheath` の最低電位から端へ向かうシース → `rarefaction_profile`。`input` は `sheath` を解いたときと同じものを渡す。`points`（既定 200、2 以上）は点数、`closest`（既定 `1e-3`、0 と 1 の間）は、最低電位と端の電位差に対して端へどこまで近づくか |

- `status`：入力の不正（ドリフトのある電子成分、κ が 1.5 以下の κ 成分、不正な二次電子源、正でない密度・温度・質量、有限でない壁電位、プロファイルの範囲外の引数や未求解の `sheath`）は `SHEATH_INVALID_ARGUMENT`。解がないとき（[解がない条件](model/rarefaction/sheath.md#rarefaction-no-solution)。0 V 以上を指定した壁を含む）は `SHEATH_NO_PHYSICAL_SOLUTION`。壁電位の反復が収束しない、音速点や浮遊電位を挟めないときは `SHEATH_NUMERICAL_FAILURE`。
- 失敗したときは、`result` の実数成分が NaN、配列が未確保です。

### 結果型

**`rarefaction_sheath`**：`normal_mach`、`wall_potential_v`、`edge_potential_v`、`edge_density_m3`、`edge_speed_mps`、`ion_flux_m2_s`、`electron_flux_m2_s`、`emitted_flux_m2_s`、`escaping_flux_m2_s`、`secondary_yield`、`minimum_potential_v`、`net_current_a_m2`、`electron_normalization`、`wall_field_v_m`、`ion_wall_energy_ev`、`edge_debye_length_m` と、波の標本の配列 `wave_speed_mps(:)`、`wave_potential_v(:)`、`wave_density_m3(:)`、`wave_ion_speed_mps(:)`（257 点。先頭がシースの端、最後が波の頭。法線マッハ数が 1 以上では長さ 0）。

`emitted_flux_m2_s` は二次電子を含めた全放出流束、`escaping_flux_m2_s` はそのうち脱出する分です。`secondary_yield` は吸収電子あたりの二次電子放出数です。`minimum_potential_v` が壁電位より低いとき、既定のプロファイルの高さ 0 は谷です。整数 `wall_points`（既定 0、非負）を正にすると、谷がある場合に壁から谷の手前まで指定点数を先頭に加え、高さを壁から測ります。

**`rarefaction_profile`**：`height_m(:)`、`potential_v(:)`、`electric_field_v_m(:)`（外向きが正）、`electron_density_m3(:)`、`ion_density_m3(:)`。

---

<a id="diurnal"></a>

### 太陽高度と地方太陽時から解く

[昼夜の選択条件と近似](model/diurnal.md)に従い、壁を浮遊させた平面解を求めます。[実行例](../example/diurnal_cycle.f90)は真夜中から翌日の真夜中までを扱います。

```fortran
call solve_diurnal_sheath(input, solar_elevation_deg, result, status, message, with_profile=.true.)
call solve_diurnal_cycle(input, hours, results, status, message, &
    latitude_deg=0.0_dp, declination_deg=0.0_dp, with_profile=.true.)
```

`input` は `diurnal_input`、`result` は `diurnal_sheath`、`results` は同じ型で `hours(:)` と同じ長さの配列です。角度は度で −90〜90、`hours` は 0〜24 の空でない配列です。緯度・赤緯は省略時 0、`with_profile` は省略時偽です。列の途中で失敗すると `message` に要素番号（1 始まり）が入ります。結果は `status == SHEATH_OK` のときだけ使います。

| 入力成分 | 既定値と範囲（実数は有限） |
| --- | --- |
| `density_m3`, `electron_temperature_ev`, `speed_mps` | 上流密度 [m⁻³]、電子の運動温度 [eV]、風速 [m/s]。初期値は 0 で、必ず正値を設定 |
| `zenith_photo_flux_m2_s`, `photo_temperature_ev` | 天頂の光電子流束（既定 0、非負）[m⁻² s⁻¹]、温度（既定 2.2、正）[eV] |
| `ion_temperature_ev`, `ion_pressure_factor` | イオン温度（既定 0、非負）[eV]、圧力係数（既定 1、正） |
| `ion_mass_kg`, `electron_mass_kg` | 正。既定は陽子質量、電子質量 |
| `rarefaction_kappa`, `rarefaction_secondaries` | 希薄波側の κ（既定 0 で Maxwell、指定時は 1.5 より大）と `rarefaction_secondaries` 型の放出則（既定は無効） |
| `mach_half_width` | 両方試す範囲の半幅。既定 0.25、0 以上 1 未満 |
| `crossflow_secondaries` | 横流れ側の `crossflow_secondaries` 型の二次電子放出則（既定は無効） |
| `crossflow_kappa` | 論理値（既定 `.false.`）。真のとき `rarefaction_kappa > 1.5` と同じ密度・流束・運動温度を持つ 3 次元ドリフト κ 分布を 10 成分の Maxwell スケール混合で横流れ側にも適用 |
| `crossflow_mobile_ions` | 論理値（既定 `.false.`）。真かつ `ion_temperature_ev == 0` のとき、線形の外側で解く横流れ内層にシース内の冷イオン加速を含める |

`result%model` は `'crossflow'` または `'rarefaction'`、`%branch` は A・B・C。希薄波では谷があれば A、単調なら C です。`%solar_elevation_deg`、`%ion_speed_mps`（面向き）、`%photo_flux_m2_s`、`%nominal_mach` は実際の入力条件です。

`%selected()` は採用解、`%estimate` は `%crossflow_weight` で補間した境界量です。`%rarefaction`、`%crossflow` はそれぞれ `%rarefaction_status`、`%crossflow_status` が 0 のときだけ有効です。−1 は未試行、正はエラーです。いずれの境界量も `diurnal_boundary` 型です。

- `wall_potential_v`、`edge_potential_v`、`minimum_potential_v` は壁・端・シース内の最低電位 [V]。`wall_field_v_m` は外向きの壁電場 [V/m]。
- `ion_flux_m2_s`、`electron_flux_m2_s` は吸収イオンと風電子の流束。`emitted_flux_m2_s` は全放出、`escaping_flux_m2_s` は外側からの戻りも除いた正味の脱出流束です。`net_current_a_m2()` は外向きの電流密度 [A/m²] です。

`with_profile=.true.` では、`%profile` は両モデルとも壁から測った `rarefaction_profile` 型です。`%exterior_status` は外側についての状態コードです。0 のときに限り `%exterior_speed_mps(:)`（高さ ÷ 経過時間）、`%exterior_potential_v(:)`、`%exterior_density_m3(:)` を使えます。波がない希薄波解では長さ 0 です。`%linear_exterior` は比較用も含む横流れ候補を線形で解き直した印です。プロファイルを要求しない場合と境界値が変わり得ます。

<a id="field-line"></a>

### 円を通過する磁力線の交点と外側の断面

[磁力線移流の仮定と適用範囲](model/field-line.md) ／ [実行例](../example/field_line.f90)

#### 入力と呼び出し

`field_line_input` の成分を宣言順に示します。風と光電子の成分はすべて `real(dp)` の有限値です。

| 成分 | 意味・単位 | 既定値と条件 |
| --- | --- | --- |
| `radius_m`、`density_m3` | 半径 m、未擾乱の数密度 m⁻³ | いずれも初期値 0。正の値を設定 |
| `electron_temperature_ev`、`speed_mps` | 風の電子温度 eV、磁場に垂直な風速 m/s | 初期値 0。正の温度とイオン音速を超える風速を設定 |
| `zenith_photo_flux_m2_s`、`photo_temperature_ev` | 天頂での放出数流束 m⁻² s⁻¹、光電子温度 eV | 0 以上（既定 0）、正（既定 2.2） |
| `ion_mass_kg`、`electron_mass_kg` | 各粒子の質量 kg | 陽子質量と電子質量、いずれも正 |
| `ion_temperature_ev`、`ion_polytropic_index` | 上流イオン温度 eV、ポリトロープ指数 $`\gamma`$（$`p_i \propto n_i^\gamma`$） | 0 以上（既定 0：冷イオン）、1 以上（既定 1：等温。3 で 1D 断熱） |

続く成分は、面が電子を返す条件と昼の交点の外側です（[式と適用範囲](model/surface.md)）。既定では、面は風の電子を吸収し、外側は線形です。

| 成分 | 意味・単位 | 既定値と条件 |
| --- | --- | --- |
| `photo_kappa` | 光電子の法線方向の速さの $`\kappa`$（`real(dp)`） | 0 は Maxwell 分布。使うなら 2 より大きい値 |
| `reflection` | `crossflow_reflection` 型。面に当たった電子のうち戻る割合の、面から見た磁場方向のエネルギーに対する表。`approach_ev` は交点ごとに設定されるので、渡しても使わない | 未確保：吸収する面 |
| `secondaries` | `crossflow_secondaries` 型。`approach_ev` と `release` は交点ごとに設定されるので、渡しても使わない | `peak_yield` が 0：なし。`exterior = 'linear'` だけ |
| `shadow_zenith_deg(:)`、`shadow_fraction(:)` | 太陽天頂角 [°] と、凹凸で日の当たらない割合の表（`real(dp)`）。間は線形、外は端の値 | 未確保：なめらかな面。角は 0〜90 で昇順、割合は 0 以上 1 未満 |
| `exterior` | 昼の交点の外側。`'linear'` または `'nonlinear'`（`character(9)`）。夜の交点は常に線形 | `'linear'` |
| `mirror` | `magnetic_mirror` 型。設定するのは `ratio(:)`（面での磁場 ÷ 上の磁場）だけ。比ごとの磁力線は、ミラーの上で等しい面積を占める | 未確保：一様な磁場。1 以上。`exterior = 'nonlinear'` と、一定の割合の反射（または反射なし）が必要 |

`input%shadow(zenith_deg)` は、影の表から日の当たらない割合を返します。斜面の傾きから表を作る関数は Python の [`SurfaceShadow.smith`](python-api.md#field-line) だけにあります。面が風の電子の 1 割を跳ね返し、磁力線が面へ向かって細くなる交点は、次のように設定します。

```fortran
input%reflection = crossflow_reflection([0.0_dp], [0.1_dp])
input%mirror%ratio = [1.0_dp, 1.5_dp, 2.0_dp]
input%exterior = 'nonlinear'
call solve_field_line_contact(input, -0.342_dp, point, status, message)
```

次の手続きは `use sheath_model` から呼び出せます。角括弧内は省略できる引数です。`status` は `integer(i32)`、`message` は文字列、分割数は既定の整数型です。

- `solve_field_line_contact(input, x_r, point, status, message [, bins, transition, profile])` は、風下座標 $`-1 < X < 1`$ で交点 `point` を 1 つ求めます。`x_r` は半径単位の `real(dp)` です。太陽高度 $`\alpha`$ からは $`X=-\sin\alpha`$ とします。
- `solve_field_line_contacts(input, x_r, points, codes, status, message [, bins, transition, profiles])` は同じ風で複数の位置を求めます。`x_r(:)`、`points(:)`、`codes(:)`（`integer(i32)`）、省略可能な `profiles(:)` は同じ正の長さで用意します。入力順を保ちます。全体の `status` が 0 でも個々の `codes(i)` を確認します。
- `prepare_field_line(input, panels_per_quadrant, history, status, message [, bins, allow_partial, transition])` は上半円の昼と夜を各 `panels_per_quadrant` 等分し、交点の解と飛び出す電子のスペクトルを保存します。分割数は正です。既定の `allow_partial=.false.` では、未解の区間があれば失敗します。`.true.` でも全区間が未解なら失敗します。
- `sample_field_line(history, x_r, dy_r, cells, result, status, message [, wall_coupled])` は作成済みの履歴で $`X\ge-1`$ の断面を求めます。`dy_r` は半径単位の正の幅、`cells` は 4 以上です。外側の面 $`Y_0+N\,\Delta Y`$ が希薄波の先頭 $`\sqrt{1+M^{-2}}+X/M`$ より外に来るように、`cells`（$`N`$）と `dy_r`（$`\Delta Y`$）を指定します。論理値 `wall_coupled`（既定 `.false.`）を真にすると、$`-1 < X < 1`$ で内側の面の背景境界電位を有限デバイ背景（`poisson`）の壁面値に合わせます。

`bins` は放出の速度区間数（既定 32、正）、`transition` は入口電場の求め方で、`'curvature'`（既定）、`'fan'`、`'frozen'`、`'poisson'`（[全周有限デバイ閉包](model/field-line.md#field-line-poisson)）から選びます。入力不正は `SHEATH_INVALID_ARGUMENT`、単点の成立条件を満たさなければ `SHEATH_NO_PHYSICAL_SOLUTION`、未収束や分解能不足は `SHEATH_NUMERICAL_FAILURE` です。未解の交点にプロファイルは作りません。

#### 交点と内層

`field_line_contact` は 1 つの交点に対応します。まず `resolved` または対応するステータスを確認してください。未解では `branch` は空白で、壁電位などは NaN です。`thin` 単独では収束を示しません。

| 成分 | 意味 |
| --- | --- |
| `x_r`、`y_r`、`transition` | 風下座標と上側の交点の高さ（半径単位）、入口電場の指定 |
| `resolved`、`thin`、`branch` | 採用可否、評価した薄層条件の成否、`'A'`・`'C'`、または `'B'`（`exterior = 'nonlinear'` だけ） |
| `density_m3`、`relative_speed_mps`、`ion_temperature_ev` | 交点に届くイオンの密度 m⁻³、交点に対する速さ m/s、局所イオン温度 eV（$`T_{i0}\rho_t^{\gamma-1}`$） |
| `debye_to_gradient`、`curvature`、`layer_to_curvature` | 局所 Debye 長と密度変化尺度の比、Debye 長と曲率長の比、計算した層厚と曲率長の比。`frozen` では後二者は 0、NaN |
| `layer_height_m`、`ion_density_change` | 解いた層の厚さ m、冷イオンの定常応答で見積もる最大相対密度変化。`frozen` の後者は風からの電位差に対する診断値 |
| `background_v`、`edge_v`、`minimum_v`、`wall_v` | 風を基準にした局所背景、内層の端、最低点、壁の電位 V |
| `edge_field_v_m`、`parallel_field_v_m` | 端と壁での磁場方向の電場 V/m。円の上側で外向きが正 |
| `ion_flux_m2_s`、`electron_flux_m2_s` | 壁に吸収されるイオンと、上から来て壁に吸収される電子の数流束 m⁻² s⁻¹。実表面積あたりの正の大きさ。壁が反射した電子は含まない。非線形の外側では、外側で向きを変えて戻った光電子を含む |
| `source_flux_m2_s`、`secondary_flux_m2_s` | 交点を追い越せる光電子と二次電子の数流束 m⁻² s⁻¹。電位障壁の手前、実表面積あたり |
| `escaping_flux_m2_s` | 電位障壁を越えた光電子と二次電子の数流束の和 m⁻² s⁻¹。実表面積あたり |
| `shadow_fraction`、`shadow_wall_v`、`shadow_edge_v` | 影の表があるとき、日の当たらない部分の割合と、その壁と端の電位 V（影がなければ 0）。このとき `branch`、`wall_v`、`minimum_v` は日の当たる部分の値、流束と `edge_v` は面の平均 |

`field_line_profile` は壁から磁場に沿う `height_m(:)`、`potential_v(:)`、`field_v_m(:)`、`ion_density_m3(:)`、全電子の `electron_density_m3(:)`、うち放出電子（光電子と二次電子）の `photo_density_m3(:)` を持ちます。影の表があるときは日の当たる部分のプロファイルです。最後の点は端のすぐ内側です。

`transition='fan'` または `'poisson'` の場合、`profile%fan`（`field_line_fan`）の配列が割り当てられます。添字 0 は内層の入口に対応し、高さの原点もここです。`height_m`、`potential_v`、`field_v_m`、`ion_density_m3`、`electron_density_m3` は輸送モードを含まない背景です。さらに磁場方向のイオン速度 `ion_velocity_mps`、接線特性の対数密度比 `tangent_log_density`、反復数 `iterations` と無次元の残差 `gauss_error` が得られます。`'fan'` で希薄波がない場合は 0 番の 1 点だけ、`'poisson'` では昼側・夜側とも先頭の外までの引き伸ばし格子全体が入ります。

#### 履歴と断面

`field_line_history` の `contact(:)` と `code(:)` は $`X`$ の昇順で、長さは `2*panels_per_quadrant` です。`field_line_slice` にもある次の集計値は、履歴では全区間、断面ではその位置までの分です。

- `missed_day`、`missed_night` は解が得られなかった昼・夜の区間数です。
- `launched_column_m2` は脱出した放出電子の柱数密度 m⁻²、`missing_source_bound_m2` は欠損区間での光電子の放出の上限 m⁻² です（二次電子は含まない）。どちらも片側について数えます。断面の計算領域の外へ出た粒子も含みます。

`result` は `field_line_slice` です。`x_r`、`time_s`（風上端からの通過時間 s）、`y0_r`（内側の面 $`Y_0`$）、`dy_r` と、次の長さ `cells` の配列を持ちます。

| 配列 | 意味 |
| --- | --- |
| `y_r` | 半径単位のセル中心。内側の面は円の表面、円を通り過ぎた後は対称軸 |
| `ion_density_m3`、`opposite_density_m3` | 全イオン密度と、そのうち反対側から届いた分 m⁻³ |
| `parallel_flux_m2_s` | 磁場方向の符号付きイオン数流束 m⁻² s⁻¹ |
| `electron_density_m3`、`background_v` | 背景の Boltzmann 電子密度 m⁻³ と電位 V |
| `mode_v`、`photo_density_m3` | 移流したモード電位 V と放出電子の追跡密度 m⁻³。[合算と解釈の注意](model/field-line.md#円の外側の断面) |

#### 後流の運動論と対向イオンビーム

[後流の運動論と対向流の物理](model/wake.md)で扱う手続きです。入力の風はどれも `field_line_input` を共有し、意味と既定値は [Python の後流関数](python-api.md#wake-api)と共通です（多次元配列の軸順は Fortran の列優先）。

| 手続き | 結果型・出力 |
| --- | --- |
| `call solve_kinetic_line(wind, x_r, result, status, message [, options])` | `kinetic_line_options`（既定値は `KineticLine` と共通）で $`X = -1`$ から後流までの 1D-1V 運動論移流 → `kinetic_line_result`（表面診断は `kinetic_line_wall` の配列 `surface(:)`）。面が電子を返す条件と `exterior = 'nonlinear'` は受け付けない |
| `call wake_ion_fans(wind, x_r, y_r, tilt_rad, fans, status, message)` | $`X > 1`$ での独立な上下冷イオンまたはポリトロープイオン膨張扇 → `wake_ion_fan_result` |
| `call solve_wake_response(wind, faces_r, ion_density_m3, symmetric, potential_v, electron_density_m3, status, message [, electron_kappa, cutoff_ev])` | 固定イオン密度に対する静止電子の 1D Poisson 応答 |
| `call wake_continuity_flux(speed_mps, x_r, faces_r, density_m3, flux_m2_s, status, message)` | 連続する開いた磁力線断面の密度変化が要求する面流束 `flux_m2_s(face, interval)` |
| `call solve_arrival_wake(wind, x_r, faces_r, result, status, message [, ion_density_m3, velocity_edges_mps, quadrature_order, potential_weighted])` | 開いた磁力線 $`X \ge 1`$ での方向別電子到達閉包 → `arrival_wake_result` |
| `call evolve_arrival_wake(wind, x_r, faces_r, result, status, message [, max_step_r, subdivisions, quadrature_order, potential_weighted, front_debye_ratio, opening_density_m3, opening_velocity_mps, allow_folds, transfer_passes])` | 共通の到達閉包電場の中での上下冷イオンシートの発展 → `arrival_evolution` |
| `call trace_wake_electrons(wind, x_r, y_r, field_v_m, sample_y_r, velocity_mps, result, status, message [, max_step_r])` | 与えた電場履歴の中での電子特性曲線の逆追跡 → `wake_trace_result` |
| `call solve_wake_beam_modes(wind, local_density_m3, beam_speed_mps, ion_temperature_ev, k_lambda, result, status, message)` | 対向する 2 本のイオンビームの縦波線形分散関係（遅いビームモード）→ `wake_beam_modes` |
| `call solve_wake_beam_vlasov(wind, local_density_m3, beam_speed_mps, ion_temperature_ev, k_lambda, end_time_s, result, status, message [, seed_amplitude, cells, velocity_nodes, wavelengths, snapshots, kinetic_electrons])` | 局所周期箱での対向イオンビーム **1D Vlasov–Poisson ズームイン** → `wake_beam_vlasov` |

---

<a id="補助関数と定数"></a>

## 13. 補助関数と定数

| 名前 | 内容 |
| --- | --- |
| `ion_density_ratio(potential_v, entry_energy_ev, pressure_energy_ev)` | 超音速イオン流体密度比 $`n_i / n_{i\infty}`$。`entry_energy_ev` $`= m_i u_{i\infty}^2 / (2e)`$、`pressure_energy_ev` $`=`$ `ion_pressure_factor` $`\times T_i`$。到達不可の電位では `NaN` |
| `ion_critical_potential(entry_energy_ev, pressure_energy_ev)` | イオンが越えられる最大電位 $`\phi_{\mathrm{crit}}`$ [V]。入口が熱音速以下なら `NaN` |
| `plane_*`, `log_energy_*`, `energy_bin`, `observed_outflow_source`, `LOG_ENERGY_DEFAULT_*` | シミュレータ結合用の判定・流束・スペクトル集計関数と定数（[シミュレータとの結合](coupling.md)） |
| `dp`, `i32` | `real64`、`int32` の kind 定数 |
| `SHEATH_OK`, `SHEATH_INVALID_ARGUMENT`, `SHEATH_NO_PHYSICAL_SOLUTION`, `SHEATH_NUMERICAL_FAILURE`, `SHEATH_AMBIGUOUS_SOLUTION` | ステータス定数（[共通の規約](conventions.md#ステータスとエラー処理)） |
