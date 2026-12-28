# Python API リファレンス

Python パッケージ `sheath_model` は、次の **4 つの物理モデル** と補助計算を提供します。数値計算には `ctypes` を通じて共通の Fortran 共有ライブラリを使います。初めに [Python の導入手順](getting-started.md#python-で始める) に従ってインストールしてください。

1. **横流れモデル**（既定）：`solve_crossflow_layer` による内層（壁・谷・端の電位）、`solve_crossflow_exterior` による端から風までの非線形の外側（高さ ÷ 経過時間だけで決まる電位）、`solve_crossflow_sphere` / `solve_crossflow_disk` による球の昼側・円板の上の壁から遠方までの電位、`solve_crossflow_at_wall` による壁電位を指定した内層
2. **Zhao モデル**（$`J_z = 0`$）：`SheathSolver` による平衡解・プロファイル・局所流束・1 次元速度分布（VDF）・解マップ
3. **遠方固定モデル（Fixed-Reservoir）**：遠方 0 V の電子分布を固定した分岐判定・有限箱・準中性外側領域付きプロファイル
4. **希薄波モデル**：イオンの法線速さが音速より遅い面・負の面（低い太陽、夜側）の壁電位と、イオンの希薄波・シース。`solve_rarefaction_sheath` による浮いた壁、`solve_rarefaction_at_wall` による壁電位を指定した解
5. **補助計算**：定常の仮定の検査と時間依存の平面、斜め磁場と三次元の幾何

> [!NOTE]
> Zhao モデルの $`E_H`$ 指定、静的評価、bin 放出源、遠方固定モデルの壁電位指定の解、および粒子シミュレータ結合 API（希薄波モデルの閉じ方を含む）は [Fortran API](fortran-api.md) / [結合 API](coupling.md) で提供しています。

- 物理入力や設定の多くは不変の dataclass です。値を一部だけ変更するときは `dataclasses.replace` が使えます。解はソルバーから取得してください。
- `SheathSolver` は前回の解を保持せず、異なる入力にそのまま再利用できます。
- 単位・符号・例外の基本方針は [共通の規約](conventions.md) を参照してください。

<a id="native-results"></a>

### 配列と解の保存

`CrossflowSheath`（高さごとの再評価）、`MagnetizedSolution`（帰還応答）、`PlanarExterior`（電子の軌道追跡）は、後続の計算に必要なデータを Fortran 側に保持します。これらのオブジェクトをコピーしても、`copy.deepcopy` を含めて読み取り専用の内部データは共有され、最後の参照がなくなると解放されます。

出力の NumPy 配列は Python が所有し、解放後も利用できます。出力配列を変更しても Fortran が保持するデータは更新されません。上の 3 種類のオブジェクトは `pickle` で保存できません。別のプロセスで計算を再開するには、元の入力条件からオブジェクトを作り直してください。計算結果だけを使うときは必要な配列を保存できます。

## 目次

1. [公開シンボル一覧](#公開シンボル一覧)（[非推奨の名前](#deprecated-names)）
2. [Part 1：横流れモデル（既定）](#steady-connection)
3. [Part 2：Zhao モデル（J=0）](#part-1zhao-モデル)
   - [物理入力（`FixedEntryParams` / `ZhaoParams`）](#物理入力)
   - [ソルバーと設定（`SheathSolver`）](#sheathsolver)
   - [結果・プロファイル・VDF](#結果)
   - [解マップ（`EquilibriumAtlas`）](#解マップ)
4. [Part 3：遠方固定モデル](#fixed-reservoir)
5. [Part 4：定常の仮定の検査と時間発展](#steady-tools)
6. [Part 5：斜め磁場と三次元の幾何](#steady-geometry)
7. [Part 6：希薄波モデル](#rarefaction-model)
    - [昼夜の切り替え](#diurnal)
    - [磁力線移流](#field-line)
8. [Part 7：補助関数とコマンドライン](#補助関数とコマンドライン)

---

## 公開シンボル一覧

`from sheath_model import ...` で直接インポートできる全シンボル（`__all__`）です。

| カテゴリ | シンボル |
| --- | --- |
| **横流れモデル** | `solve_crossflow_layer`, `InnerLayer`, `CrossflowSecondaries`, `WallReflection`, `solve_crossflow_exterior`, `solve_crossflow_exteriors`, `CrossflowExterior`, `solve_crossflow_sphere`, `solve_crossflow_disk`, `CrossflowSheath`, `CrossflowProfile`, `ExteriorPlane`, `solve_crossflow_at_wall`, `CrossflowWallState`, `edge_inward_table`, `CROSSFLOW_DEFAULT_RADIUS_M`, `CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS`, `CROSSFLOW_DEFAULT_SOLAR_COSINE`, `disk_projection_weights`, `sphere_projection_weights`, `ProjectionWeights` |
| **Zhao モデル入力** | `FixedEntryParams`, `ZhaoParams` |
| **Zhao モデル求解・設定** | `SheathSolver`, `SearchOptions`, `ProfileOptions`, `ContinuationOptions` |
| **Zhao モデル結果・診断** | `EquilibriumResult`, `CandidateSet`, `DensityResult`, `SheathProfile`, `SearchDiagnostics`, `SearchFailure` |
| **解マップ** | `EquilibriumAtlas`, `AtlasOptions`, `AtlasPoint` |
| **遠方固定モデル・横流れモデルの入力** | `FixedReservoir`, `MaxwellianElectrons`, `KappaElectrons`, `MaxwellianEmission`, `BinnedEmission`, `EmissionSpectrum`, `lambertian_emission` |
| **遠方固定モデル診断・求解** | `classify_branch`, `BranchCriterion`, `turning_field_difference`, `solve_finite_column`, `FiniteColumnSolution`, `solve_presheath`, `PresheathSolution`, `OuterWellSeed`, `replacement_targets` |
| **希薄波モデル** | `solve_rarefaction_sheath`, `solve_rarefaction_at_wall`, `RarefactionWind`, `RarefactionSecondaries`, `RarefactionSheath`, `RarefactionProfile` |
| **磁力線移流と後流** | [`solve_field_line_contact`, `solve_field_line_contacts`, `prepare_field_line`](#field-line), `FieldLineWind`, `SurfaceShadow`, `MagneticMirror`, `FieldLineContact`, `FieldLineProfile`, `FieldLineFan`, `FieldLineHistory`, `FieldLineSlice`, [`solve_kinetic_line`, `KineticLine`, `wake_ion_fans`, `WakeIonFans`, `solve_wake_response`, `WakeResponse`, `wake_continuity_flux`, `solve_arrival_wake`, `ArrivalWake`, `evolve_arrival_wake`, `ArrivalEvolution`, `trace_wake_electrons`, `WakeTrace`, `solve_wake_beam_modes`, `WakeBeamModes`, `solve_wake_beam_vlasov`, `WakeBeamVlasov`](#wake-api) |
| **昼夜の切り替え** | [`solve_diurnal_cycle`, `solve_diurnal_sheath`](#diurnal), `DiurnalWind`, `DiurnalBoundary`, `DiurnalSheath`, `DiurnalExterior` |
| **定常の仮定の検査** | `steady_outflow_above`, `SteadyOutflow`, `steady_inflow_balance`, `InflowBalance`, `steady_density_lower_bound`, `steady_ion_reflection_bound`, `IonReflectionBound`, `valley_density_upper_bound`, `similarity_drop_lower_bound` |
| **時間依存の平面** | `solve_connection`, `KineticWind`, `ConnectionOptions`, `ConnectionSolution`, `EnergyBarriers`, `KineticEnergyBudget` |
| **斜め磁場と三次元の幾何** | `solve_magnetized_connection`, `GyrotropicWind`, `GyrotropicElectrons`, `LambertianSpectrum`, `MagnetizedOptions`, `MagnetizedSolution`, `ReturnResponse`, `reconstruct_column_voltage`, `ColumnVoltage`, `trace_magnetic_connection`, `MagneticConnection`, `BallisticSource`, `ElectronProjection`, `trace_electron_orbit`, `ElectronCrossing`, `SheathTransit`, `PlanarExterior`, `ExteriorFlight`, `maxwellian_gyro_escape`, `GyroEscape`, `linear_spherical_response`, `SphericalResponse`, `planar_charge_mode`, `spherical_charge_mode`, `ModeField` |
| **共通補助関数** | `ion_density_ratio`, `ion_critical_potential` |

<a id="deprecated-names"></a>

### 非推奨の名前

版 0.6 までの横流れモデル（当時の名前は定常接続モデル）の名前は、今も `from sheath_model import ...` で使えます。使うと `DeprecationWarning` が出て、新しい名前と同じオブジェクトが返ります。将来の版で削除するので、新しい名前に置き換えてください。`__all__` には入れていません。

| 非推奨の名前 | 新しい名前 |
| --- | --- |
| `solve_steady_layer` | `solve_crossflow_layer` |
| `solve_steady_exterior` | `solve_crossflow_exterior` |
| `solve_steady_sphere` | `solve_crossflow_sphere` |
| `solve_steady_disk` | `solve_crossflow_disk` |
| `solve_steady_at_wall` | `solve_crossflow_at_wall` |
| `SteadyExterior` | `CrossflowExterior` |
| `SteadySheath` | `CrossflowSheath` |
| `SteadyProfile` | `CrossflowProfile` |
| `SteadyWallState` | `CrossflowWallState` |
| `STEADY_DEFAULT_RADIUS_M` | `CROSSFLOW_DEFAULT_RADIUS_M` |
| `STEADY_DEFAULT_TRANSVERSE_SPEED_MPS` | `CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS` |
| `STEADY_DEFAULT_SOLAR_COSINE` | `CROSSFLOW_DEFAULT_SOLAR_COSINE` |

---

<a id="steady-connection"></a>

## Part 1：横流れモデル（既定）

日照面の上の定常シースを、磁化された外側を通して太陽風へつなぐモデルです（物理と仮定は [物理モデル：横流れモデル](model/steady/index.md#steady-connection)）。壁から準中性の端までの内層は `solve_crossflow_layer` が解き、`solve_crossflow_exterior` は端から風までの非線形の外側（高さ ÷ 経過時間だけで決まる電位）を、`solve_crossflow_sphere` / `solve_crossflow_disk` は球の昼側・円板の幾何で、端から遠方までの外側を加えます。`solve_crossflow_at_wall` は、零電流解の外側を固定したまま、壁電位を指定した内層を解きます。

### 計算例

```python
from scipy.constants import elementary_charge
from sheath_model import (
    FixedReservoir, MaxwellianElectrons, MaxwellianEmission, solve_crossflow_layer, solve_crossflow_sphere,
)

wind = FixedReservoir(
    (MaxwellianElectrons(density_m3=20e6, temperature_ev=12.0, drift_mps=400e3),),
    ion_density_m3=20e6,
    ion_speed_mps=400e3,
    ion_temperature_ev=10.0,
)
emission = MaxwellianEmission(flux_m2_s=36e-6 / elementary_charge, temperature_ev=2.2)

layer = solve_crossflow_layer(wind, emission)        # 端の条件は既定の "nonlinear"
print(f"Type {layer.branch}: wall {layer.wall_potential_v:.3f} V, valley {layer.minimum_potential_v:.3f} V "
      f"at {layer.minimum_height_m:.2f} m, edge {layer.edge_potential_v:.3f} V")

sheath = solve_crossflow_sphere(wind, emission)      # 月の半径・横流れ 330.9 km/s・太陽天頂角 45°
profile = sheath.profile_at([0.0, sheath.layer.minimum_height_m, 100.0, 1e5, 1e7])
print(sheath.layer.exterior, profile.potential_v)
```

内層は Type A で、壁 3.912 V、谷 −4.324 V（9.12 m）、端 −3.603 V です。球の解は、線形の端の条件で解いた内層（`sheath.layer.exterior` が `"linear"`。壁 3.787 V、谷 −4.511 V、端 −4.005 V）の上に外側を作り、`profile.potential_v` は順に約 3.787、−4.511、−4.004、−3.950、−0.433 V です。高さ 100 km でも端の電位に近く、月半径の程度の高さ（10⁴ km で −0.43 V）にかけて 0 V へ戻ります。2 つの端の条件の違いは [端の条件](model/steady/inner-layer.md#steady-edge-condition) にあります。

風が冷たいと、壁が最高の Type B になります。同じ放出で、風の電子を 3 eV にした例です。

```python
import dataclasses

cold = dataclasses.replace(wind, electrons=(MaxwellianElectrons(20e6, 3.0, 400e3),))
cold_layer = solve_crossflow_layer(cold, emission)
print(f"Type {cold_layer.branch}: wall {cold_layer.wall_potential_v:.3f} V, "
      f"edge {cold_layer.edge_potential_v:.3f} V, "
      f"returned {100 * cold_layer.returned_flux_m2_s / cold_layer.escaping_flux_m2_s:.2f} % "
      f"below {cold_layer.returned_speed_mps / 1e3:.1f} km/s")
```

壁 9.744 V、端 0.194 V で、内層を出た放出電子の 0.90 % が外側から戻ってきます。戻ってきた電子は、端に入る電子のうち 84.2 km/s より遅い部分です（[Type B](model/steady/inner-layer.md#steady-type-b)）。この条件では `exterior="linear"`（球・円板の既定）はエラーになります。

端より外の電位は `solve_crossflow_exterior` が、球・円板の上の電位は `exterior="nonlinear"` を指定した `solve_crossflow_sphere` / `solve_crossflow_disk` が返します。

```python
from sheath_model import solve_crossflow_exterior

exterior = solve_crossflow_exterior(cold, emission)
print(f"lowest {exterior.minimum_potential_v:.4f} V at {exterior.minimum_speed_mps / 1e3:.0f} km/s, errors "
      f"{exterior.density_error:.1e}, {1e3 * exterior.pressure_error_v:.2f} mV, {exterior.edge_mismatch:.1e}, "
      f"returned below {exterior.returned_speed_mps / 1e3:.1f} km/s")

sheath = solve_crossflow_sphere(cold, emission, exterior="nonlinear")
print(sheath.profile_at([0.0, 100.0, 1e5, 1e6, 1e7, 1e8]).potential_v)
```

端（+0.194 V）の外で電位は風の電位より 8.0 mV 低い点まで下がり、そこから 0 V へ戻ります。最低点は高さ ÷ 経過時間が 1453 km/s（風の熱速度の 2 倍）の所で、誤差の指標は順に $`1.3 \times 10^{-5}`$、0.35 mV、$`8.7 \times 10^{-5}`$ です。外側の軌道が端へ戻す放出電子の速さの上限は 84.0 km/s で、内層の 84.2 km/s と 0.3 % で合います（[非線形の外側](model/steady/exterior.md#steady-nonlinear-exterior)）。月の上の電位は、高さ 0、100 m、100 km、10³ km、10⁴ km、10⁵ km で 9.744、0.194、0.176、0.067、−0.002、0 V です。球や円板をすでに解いたときは、`sheath.similarity` から非線形の外側を取り出せます。

<a id="steady-spectrum"></a>

### 放出スペクトルを指定して外側まで解く

`BinnedEmission` には法線運動エネルギーの境界 N+1 個 [eV] と、各区間で積分した外向きの数流束 N 個 [m⁻² s⁻¹] を渡します。微分流束を測ったときは各区間で積分します。上で定義した 12 eV の `wind` に、総流束を揃えた 2 種類の放出を与え、壁と端の電位を比較します。ここでは 1.6 eV と 4 eV の放出を数流束で 8 対 2 に混ぜ、80 eV 以上の小さな残りを最後の bin に含めます。

```python
import numpy as np
from sheath_model import BinnedEmission, solve_crossflow_exteriors

edges = 80.0 * np.linspace(0.0, 1.0, 65)**2
tail = emission.flux_m2_s * (0.8 * np.exp(-edges / 1.6) + 0.2 * np.exp(-edges / 4.0))
tail[-1] = 0.0
spectrum = BinnedEmission(edges, -np.diff(tail))
thermal, mixed = solve_crossflow_exteriors([(wind, emission), (wind, spectrum)])
for result in (thermal, mixed):
    print(result.layer.branch, result.layer.wall_potential_v, result.layer.edge_potential_v)
    print(result.density_error, result.pressure_error_v, result.edge_mismatch)
```

どちらも Type A で、壁と端は 2.2 eV の半 Maxwell 源で +3.912 V と −3.603 V、2 温度の 64 bin で +5.228 V と −3.071 V です。ビン幅の影響は、刻みを変えて電位と 3 つの誤差を比較して確かめます。1 件だけなら `solve_crossflow_exterior(wind, spectrum)`、球なら `solve_crossflow_sphere(wind, spectrum, exterior="nonlinear")` を使います。円板でも `exterior="nonlinear"` を指定できます。

### 条件を変えて繰り返し計算する

`solve_crossflow_exteriors` には、異なる風、半 Maxwell 源と bin 源、境界の異なる bin 源を混ぜて渡せます。[OpenMP を有効にしたビルド](getting-started.md#crossflow-openmp)では複数の条件を並列に解きます。

入射分布と入射角の補正を済ませた放出が同じときは、非線形解の `reproject` で、内層と外側の軌道を解き直さずに幾何を変えられます。次は上の `sheath` から別の球と円板の解を作る例です。太陽天頂角とともに放出強度も変える場合や、流れの法線成分を変える場合は、新しい入力で解き直します。

```python
sphere = sheath.reproject(radius_m=1e6, transverse_speed_mps=3e5, solar_cosine=0.6)
disk = sheath.reproject(radius_m=1e6, transverse_speed_mps=3e5)
```

### 入力

風と放出は遠方固定モデルと共通の型です（[入力クラス](#fixed-inputs)）。

- `reservoir`：`FixedReservoir`。電子は `MaxwellianElectrons` の和に限り（$`\kappa`$ 分布は不可）、遠方で中性かつ電流 0（電子密度の和 $`=`$ `ion_density_m3`、電子の内向き流束の和 $`=`$ イオンの流束、どちらも相対 $`10^{-12}`$ 以内）が必要です。イオンは高マッハ数として密度一定で扱います。
- `emission`：正の外向き流束を持つ `MaxwellianEmission` か `BinnedEmission`。表面の実面積あたりで、照射角による減衰を含めた量を与えます（関数の中で余弦を掛けません）。全運動エネルギーのスペクトルは、各区間で位相空間密度が一定で流束の角分布が余弦則に従う場合に `lambertian_emission` で法線エネルギーへ写せます。
- `secondaries`（省略可）：`CrossflowSecondaries(peak_yield, peak_energy_ev=350.0, temperature_ev=3.0, perpendicular_temperature_ev=0.0)`。吸収された風の電子による Sternglass 二次電子放出を同時に解きます（`perpendicular_temperature_ev=0.0` では各成分の温度を垂直熱運動温度に使い、正の値では共通の垂直温度を設定）。`BinnedEmission` と組み合わせられるのは `exterior="linear"` だけです。
- `reflection`（省略可）：`WallReflection(energy_ev, fraction)`。壁に当たった電子のうち、同じ法線エネルギーで戻る割合を、壁での法線エネルギー [eV]（0 以上で昇順）の表で渡します。割合は 0 以上 1 未満で、間は単調な 3 次式、外は端の値です。`WallReflection(0., 0.2)` のように 1 組だけ渡すと一定の割合になります（[式と適用範囲](model/surface.md#surface-reflection)）。

### 求解関数

| 関数 | 動作と引数 |
| --- | --- |
| `solve_crossflow_layer(reservoir, emission, *, exterior="nonlinear", secondaries=None, reflection=None) -> InnerLayer` | 壁から準中性の端までの零電流の内層。`exterior` は端に入ってくる電子の条件（[端の条件](model/steady/inner-layer.md#steady-edge-condition)）で、`"nonlinear"`（既定）は端に入る風の電子の軌道を未擾乱の風までたどり、天体の幾何も横流れの速さも含まない。`"linear"` は外側の定常な線形応答。形（Type A：内層の中に谷、Type C：壁が最低、Type B：壁が最高）は [形の判定](model/steady/inner-layer.md#steady-branch-decision) の順に解き、Type B は `"nonlinear"` だけにある。`reflection` を渡すと Type A・C だけを解く |
| `solve_crossflow_exterior(reservoir, emission, *, secondaries=None) -> CrossflowExterior` | 非線形の条件の内層と、それに続く非線形の外側（[非線形の外側](model/steady/exterior.md#steady-nonlinear-exterior)）。端から未擾乱の風までの電位を、高さ ÷ 経過時間の関数として返す。幾何を取らない |
| `solve_crossflow_exteriors(cases, *, secondaries=None) -> tuple[CrossflowExterior, ...]` | `(reservoir, emission)` の組を入力順に解いて返す。放出源は上の 2 種類を利用できる。空なら空タプル。失敗時は添字（0 始まり）を含む例外を送出し、部分解は返さない |
| `solve_crossflow_sphere(reservoir, emission, *, radius_m=CROSSFLOW_DEFAULT_RADIUS_M, transverse_speed_mps=CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS, solar_cosine=CROSSFLOW_DEFAULT_SOLAR_COSINE, exterior="linear", secondaries=None, reflection=None) -> CrossflowSheath` | 半径 `radius_m` [m] の球の昼側。`transverse_speed_mps` [m/s] は磁場に垂直な風の速さ（$`\mathbf E\times\mathbf B`$ ドリフト）、`solar_cosine` は代表地点の太陽天頂角の余弦 $`0 < \mu \le 1`$。磁場を代表地点の法線に取り、その面へ投影した太陽の方向を風上とする。`exterior` は内層の端の条件と、それに続く外側：`"linear"`（既定）は線形のモードの和、`"nonlinear"` は非線形の外側を日照面で平均したもの（[日照面の投影](model/steady/exterior.md#steady-projection)）。`reflection` は `"linear"` だけ |
| `solve_crossflow_disk(reservoir, emission, *, radius_m=CROSSFLOW_DEFAULT_RADIUS_M, transverse_speed_mps=CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS, exterior="linear", secondaries=None, reflection=None) -> CrossflowSheath` | 半径 `radius_m` の一様な円板。外側は円板の面平均。`exterior` と `reflection` は球と同じ |

半径と横流れの速さは正の有限値です。球・円板の既定値の定数は次のとおりです（理由は [既定の幾何](model/steady/index.md#steady-defaults)。風の速さとコーン角から横流れ・太陽天頂角・法線ドリフトをそろえる方法は [風の向きとコーン角](model/steady/index.md#steady-cone-angle)）。

| 定数 | 値 |
| --- | --- |
| `CROSSFLOW_DEFAULT_RADIUS_M` | `1737.4e3`（月の半径） |
| `CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS` | `468e3 * sqrt(0.5)` ≈ 330.9 km/s（468 km/s の風が 45° の磁場を横切る $`\mathbf E\times\mathbf B`$ ドリフト） |
| `CROSSFLOW_DEFAULT_SOLAR_COSINE` | cos 45° ≈ `0.7071`（横流れと同じ配置で、磁場が法線になる地点の太陽天頂角 45°） |

### 内層の結果（`InnerLayer`）

`solve_crossflow_layer` の戻り値で、球・円板の解では `CrossflowSheath.layer`、非線形の外側の解では `CrossflowExterior.layer` です。電位は遠方の風を 0 V とし、速度はすべて壁へ向かう向きを正とする大きさです。

| 属性 | 単位・意味 |
| --- | --- |
| `exterior`, `branch` | 解いた端の条件（`"nonlinear"` / `"linear"`）と、電位の形（`"A"`：内層の中に谷、`"B"`：壁が最高で壁から端へ単調に下がる、`"C"`：壁が最低で壁から単調に上がる）。`"B"` は `"nonlinear"` だけ（[Type B](model/steady/inner-layer.md#steady-type-b)）。A と B の境のすぐ近くでは、戻る流束が 0 の `"B"`（谷が端に重なる境界の層）を返す |
| `wall_potential_v`, `minimum_potential_v`, `edge_potential_v` | 壁、内層の最低点（谷）、端の電位 [V]。Type C では最低点 $`=`$ 壁、Type B では最低点 $`=`$ 端。内層の中の最低点で、外側を含む最低点とは限らず（外側の最低点は `CrossflowExterior.minimum_potential_v`）、遠方の風の 0 V より高いこともある |
| `minimum_height_m` | 壁から最低点までの距離 [m]。Type C では 0、Type B ではプロファイルの最後の高さ |
| `escaping_flux_m2_s` | 最低点を越えて内層を出る放出電子の数流束 [m⁻² s⁻¹]。Type C では全放出。Type B では、外側から戻る分を引く前の値 |
| `secondary_flux_m2_s`, `secondary_yield` | 再捕獲前に壁から出た二次電子の数流束 [m⁻² s⁻¹] と、吸収された風の電子流束に対する比（二次電子なしのとき 0） |
| `returned_flux_m2_s`, `returned_speed_mps` | Type B で、外側から端へ戻ってくる放出電子の数流束 [m⁻² s⁻¹] と、その速さの上限 $`c v_0`$ [m/s]。端に入る電子のうち、これより遅いものが戻ってきた放出電子、速いものが風の電子。Type A・C と、境界の層の `"B"` では 0 |
| `reflected_flux_m2_s` | 内層の上から来た電子のうち、壁が反射した分の数流束 [m⁻² s⁻¹]。`escaping_flux_m2_s` には入らない。反射がなければ 0 |
| `ion_density_change` | 得た電位を定常のイオン流体に戻したときの最大 $`\lvert n_i/n_0 - 1\rvert`$（[イオン](model/steady/inner-layer.md#steady-ions)） |
| `inward_speed_mps`, `speed_weights_mps`, `inward_vdf_s_m4` | 端で壁へ向かう分布の求積の速さ [m/s]、重み [m/s]、分布 [s m⁻⁴] |
| `wind_inward_speed_mps` | 各節点に入る軌道の、未擾乱の風での速さ [m/s]。`"linear"` では端の擾乱の 1 次まで。Type B では、戻ってきた放出電子の節点（速さが `returned_speed_mps` 未満）は NaN で、風の節点は負（風の中で壁から遠ざかっていた）になりうる |
| `similarity_minimum_excluded` | `"nonlinear"` の Type A でだけ行う判定。高さと時刻の比だけで決まる、滑らかで準中性の外側を仮定したとき、端と風の途中に全域の最低点を置けないと数値的に判定すると `True`。`False` は判定保留で、判定しない場合も `False`（[非線形の外側の検査](model/steady/checks.md#steady-nonlinear-checks)） |
| `z_m`, `potential_v`, `electric_field_v_m` | 壁から端の手前までの非等間隔の高さ [m]、電位 [V]、外向き電場 [V/m]。壁・谷を含み、最後の点は端との差が谷と端の差の $`10^{-4}`$（Type B では壁と端の差の $`10^{-3}`$）の高さ |
| `electron_density_m3`, `emitted_electron_density_m3` | 同じ高さでの全電子密度と、そのうち壁が放出した電子の密度 [m⁻³]。上から来て壁が反射した電子は前者だけに入る |

### 非線形の外側の結果（`CrossflowExterior`）

`solve_crossflow_exterior` の戻り値で、`exterior="nonlinear"` の球・円板の解では `CrossflowSheath.similarity` です。

| 属性 | 単位・意味 |
| --- | --- |
| `layer` | 内層（`InnerLayer`、`exterior` は `"nonlinear"`） |
| `speed_mps`, `potential_v` | 高さ ÷ 経過時間の節点 [m/s]（先頭の 0 が端、最後が未擾乱の風）と、そこでの電位 [V]（遠方の風が 0 V。先頭は端の電位、最後は 0）。節点の間は直線。28 点、戻ってきた放出電子のある Type B の上では 35 点 |
| `minimum_potential_v`, `minimum_speed_mps` | 外側の最も低い節点の電位 [V] と位置 [m/s]。端が最低なら端の電位と 0。内層の谷は含まないので、壁から風までの最低点は `layer.minimum_potential_v` との低いほう |
| `returned_speed_mps` | 外側の軌道が端へ戻す放出電子の速さの上限 [m/s]。端へ戻る電子がなければ 0（戻る電子のない内層の上では常に 0）。内層の `layer.returned_speed_mps` とは別に求めた値で、Type A との境の近くでは節点の間隔より小さくなって合わない（[非線形の外側](model/steady/exterior.md#steady-nonlinear-exterior)） |
| `density_error` | 全ての節点（風の電位に固定した最後の節点を含む）での $`\lvert n_e/n_0 - 1\rvert`$ の最大 |
| `pressure_error_v` | 節点での、電位と電子の法線圧力のつり合い $`\lvert \phi - T(P - P_\infty)\rvert`$ の最大 [V] |
| `edge_mismatch` | 内層が解いた端の入射分布と、外側の軌道をたどって得た入射分布の差の絶対値を速さで積分し、入射密度で割った量 |

誤差の 3 つは最小二乗で残った残差で、解ごとに確かめます。`density_error` が $`5 \times 10^{-3}`$、`pressure_error_v` が風の温度の $`10^{-2}`$ を超える解は返さず、`ArithmeticError` になります。最小二乗の反復は電位が動かなくなったところで終わり、そこが残差の最小である保証はありません。

### 球・円板の結果（`CrossflowSheath`）

| 属性・メソッド | 単位・意味 |
| --- | --- |
| `radius_m`, `transverse_speed_mps`, `solar_cosine` | 解いた幾何。円板では `solar_cosine` は `None` |
| `layer` | 内層（`InnerLayer`。`exterior` は球・円板に指定した端の条件）。壁・谷・端の電位は幾何に依らない |
| `similarity` | `exterior="nonlinear"` で解いたときの非線形の外側（`CrossflowExterior`）。`"linear"` では `None` |
| `outward_speed_mps`, `outward_weights_mps`, `outward_vdf_s_m4` | 端で外へ出る分布の求積の速さ [m/s]（正）、重み [m/s]、分布 [s m⁻⁴]。$`\sum`$ 重み × 分布が外向きの電子の密度。`"nonlinear"` では長さ 0 |
| `mode_voltage_v` | 外へ出るモードごとの符号付き電圧 [V]（求積の重みを含む）。和が端の電位。`"nonlinear"` では、非線形の外側の折れ線の各区間を 4 点の Gauss 求積で速さごとに分けた電圧 |
| `mode_reach_m` | 各モードが日照面の上に届く高さの上限 [m]（[投影幅 $`L_s`$](model/steady/exterior.md#steady-projection)） |
| `potential_integral_vm` | 外側の電位を端から無限遠まで高さで積分した値 [V m]（内層を除く） |
| `field_bounds_v_m` | 全ての高さでの外側の電場の下限と上限 [V/m]（[外側の検査](model/steady/exterior.md#steady-checks)） |
| `distribution_fraction_lower_bound` | 全ての高さで外側の分布 $`\ge \alpha\,[P F_d + (1-P) M]`$ となる $`\alpha`$。負なら判定保留。`"nonlinear"` では NaN |
| `reproject(*, radius_m, transverse_speed_mps, solar_cosine=None) -> CrossflowSheath` | 非線形解から別の幾何の解を作る。半径 [m] と横流れの速さ [m/s] は正。余弦を省くと円板、(0, 1] なら球。線形解では `ValueError` |
| `profile_at(z_m) -> CrossflowProfile` | 壁からの高さ `z_m` [m]（有限・非負・厳密に増加する 1 次元配列、1 点以上）での、内層と外側を合成した電位と電場（[壁から遠方までの電位](model/steady/exterior.md#steady-composite)） |
| `exterior_voltage_at(height_m) -> float` | 端から磁場に沿って測った高さ `height_m` [m]（有限・非負）での外側の電位 [V]。計算量は速度点数に比例 |
| `exterior_at(height_m) -> ExteriorPlane` | 同じ高さでの外側の電位・電場・電子分布。計算量は速度点数の二乗に比例。分布が有意に負になると `ArithmeticError`。`"nonlinear"` の解では `ValueError`（電位は `exterior_voltage_at` と `profile_at` で得る） |

`exterior_at(0)` は内層と外側の共通の極限（端）で、壁の値ではありません。壁から一本の曲線が欲しいときは `profile_at` を使います。

**`CrossflowProfile`**：`z_m`、`potential_v`、`electric_field_v_m`（入力した高さでの値）と、隣り合う高さの間ごとの `cell_charge_c_m3`（一次元の Gauss の法則による電荷密度 [C/m³]）、`cell_electron_density_m3`（一定のイオン密度から電荷を引いた電子密度 [m⁻³]）。後の 2 つは要素数が 1 少なく、三次元の横方向の微分は含みません。

**`ExteriorPlane`**：`potential_v` [V]、`field_v_m`（外向き [V/m]。背景の対流電場を除く）、`inward_vdf_s_m4`（`layer.inward_speed_mps` での分布）、`outward_vdf_s_m4`（`outward_speed_mps` での分布）、`mismatch_fraction`（未擾乱の風との分布の差の絶対値の積分を、風の密度の 2 倍で割った量）。

<a id="steady-at-wall"></a>

### 壁電位を指定した解（`solve_crossflow_at_wall`）

零電流解は壁電位を 1 つに決めます。`solve_crossflow_at_wall` は、零電流解の外側（端に入ってくる電子の分布と端の電位）を固定したまま、指定した壁電位で内層だけを解き、壁の電流を出力にします（仮定・式・適用範囲は [壁電位を指定した解](model/steady/at-wall.md#steady-at-wall)）。外側が応答する時間（天体の半径 ÷ 横流れの速さ。月で約 5 s）より十分短い時間にだけ成り立つ状態で、電流が 0 でなければ横流れモデルの定常解ではありません。

| 関数 | 動作と引数 |
| --- | --- |
| `solve_crossflow_at_wall(reservoir, emission, wall_potential_v, *, layer=None) -> tuple[CrossflowWallState, ...]` | 壁電位 `wall_potential_v` [V]（有限）での内層。`layer` は外側を固定する零電流解の `InnerLayer`（どちらの端の条件で解いたものでも、`CrossflowSheath.layer` でもよい）で、省略すると同じ `reservoir` と `emission` を既定の端の条件で解く。Type B の零電流解と、反射か二次電子を入れて解いた内層は固定できず、`ValueError`。谷の深さの走査で見つかった Type A（谷の浅い順）、続いて Type C を返し、内層がなければ空のタプル。有限の走査なので根を見落とすことがある |
| `edge_inward_table(layer, electron_mass_kg) -> (edges, flux)` | 端に入ってくる電子を、全エネルギー $`E = K - \phi`$（$`K`$ は電位 $`\phi`$ の位置での法線運動エネルギー）の bin 境界 `edges` [eV] と bin ごとの数流束 `flux` [m⁻² s⁻¹] の表にする。先頭の境界は端の $`-\phi_d`$ で、谷を越える障壁は bin の境界になる。`solve_crossflow_at_wall` が固定する表で、結合の条件の `exterior_inward_*`（[横流れモデルの面の条件](coupling.md#steady-coupling)）と同じもの |

`CrossflowWallState` の属性：

| 属性 | 単位・意味 |
| --- | --- |
| `branch` | `"A"`（最低点が内層の中の谷）か `"C"`（壁が最低） |
| `wall_potential_v`, `minimum_potential_v` | 指定した壁電位と内層の最低電位 [V]。Type C では同じ値 |
| `top_potential_v`, `top_charge_excess` | 内層の上端（電場が 0 になる所）の電位 [V] と、そこでの $`n_e/n_i - 1`$。固定した端で電子が過剰になるときは、端以下で最も高い中性の電位が上端で、過剰は 0（端までの段差は外側が受け持つ）。そうでなければ上端は固定した端の電位で、過剰は 0 以下（外側が中和しない電荷）。零電流解ではどちらの残りも 0 |
| `wall_field_v_m` | 壁の外向き電場 [V/m] |
| `inward_flux_m2_s`, `escaping_flux_m2_s` | 最低点を越えて壁に届く入射電子と、最低点を越えて抜ける放出電子の数流束 [m⁻² s⁻¹] |
| `net_current_a_m2` | 外向き法線に沿う通常の電流 $`e(\Gamma_{e,\mathrm{in}} - \Gamma_i - \Gamma_{\mathrm{esc}})`$ [A/m²]（[符号の規約](conventions.md)） |
| `ion_density_change` | 壁・最低点・上端の電位を定常のイオン流体に戻したときの最大 $`\lvert n_i/n_0 - 1\rvert`$。計算ではイオンの密度を一定とする |

上の計算例の零電流解（壁 3.912 V）の外側を固定し、壁を 2 V 下げる例です。

```python
from sheath_model import solve_crossflow_at_wall

for state in solve_crossflow_at_wall(wind, emission, layer.wall_potential_v - 2.0, layer=layer):
    print(f"Type {state.branch}: valley {state.minimum_potential_v:.3f} V, top {state.top_potential_v:.3f} V, "
          f"field {state.wall_field_v_m:.3f} V/m, J {1e6 * state.net_current_a_m2:+.3f} uA/m^2")
```

Type A が 1 つ返り、谷 −5.951 V、上端 −4.737 V（中性）、壁の電場 8.041 V/m、電流 −0.386 µA/m² です。零電流の壁の 0.3 V 上では、上端が固定した端（−3.603 V）になってイオンが 0.6 % 過剰に残り、谷 −4.087 V、電流 +0.059 µA/m² です。零電流の壁の 1.1〜1.2 V 上で谷が端に溶け、それより上では空のタプルが返ります。

### 投影の重み

別に求めた、高さ ÷ 経過時間だけで決まる平面の解（区分一定の速度の区間ごとの値）を、日照面の投影で平均するための重みです。`solve_crossflow_exterior` の非線形の外側は、`exterior="nonlinear"` の球・円板が同じ投影で平均するので、この重みを使う必要はありません。

| 関数 | 動作 |
| --- | --- |
| `disk_projection_weights(speed_edges_mps, height_m, *, radius_m, transverse_speed_mps) -> ProjectionWeights` | 円板。`speed_edges_mps` は速度の区間の内部境界（正・厳密に増加）[m/s]、`height_m` は端からの高さ [m] |
| `sphere_projection_weights(speed_edges_mps, height_m, *, radius_m, transverse_speed_mps, solar_cosine) -> ProjectionWeights` | 球の昼側 |

`ProjectionWeights` の `mean` と `field_per_m` は、前後に 0 と無限大を補った区間（境界が $`n`$ 個なら $`n+1`$ 区間）について低速側から並べた重みです。区間ごとの値（電位なら [V]）との内積が、それぞれ面の平均と外向き電場 [V/m] になります。内層との接続や入射分布は決めません。

### 例外

引数の型・範囲の不正（電流を持つ風、$`\kappa`$ 成分、正でない放出、`"nonlinear"`・`"linear"` 以外の `exterior`、範囲外の幾何や高さ、有限でない壁電位、`solve_crossflow_at_wall` に渡した Type B の内層と反射か二次電子のある内層、`"nonlinear"` の球・円板に渡した `reflection`、その解での `exterior_at`）は `ValueError` です。内層の零電流解が見つからない、求積の次数で結果が変わる、外へ出るモードが端の分布やエネルギー流束を再現しない、といった場合は `ArithmeticError` です。内層の解が見つからないときの文は、最初に棄却された候補の理由です。受理した内層の電位がイオンの流入を止めるときは、ほかの候補を試さずに `inner voltages block the assumed ion beam` です。反復がどの形にも届かなければ `no resolved layer from the edge conditions`、Type A・C の候補で端に入る軌道が風から直接来ていなければ `the incident branch folds or contains returning orbits`、Type B の戻ってきた電子の条件の残差が許容値を超えれば `no layer with returned emitted electrons from the edge conditions` などになります。非線形の外側で最小二乗が収束しなければ `No similarity profile of the exterior from this layer.`、最終的な密度・圧力の誤差が許容値を超えれば `Exterior residuals` で両方の誤差と許容値を示します。`solve_crossflow_at_wall` は、指定した壁電位に内層がないとき例外を送出せず、空のタプルを返します。

---

<a id="part-1zhao-モデル"></a>

## Part 2：Zhao モデル（J=0）

### 基本的な使い方

```python
from sheath_model import ZhaoParams, SheathSolver

params = ZhaoParams(sun_elevation_deg=60.0, electron_drift_mode="zero")
profile = SheathSolver().solve_profile(params, branch="A")

eq = profile.equilibrium
flux = profile.fluxes(0.0)
vdf = profile.vdf(0.0, species="swe")
print(f"phi_H={eq.surface_potential_v:.3f} V, phi_min={eq.minimum_potential_v:.3f} V")
print(f"inward ion flux={-flux['Gamma_swi_signed_m2s']:.3e} m^-2 s^-1")
print(f"VDF grid points={len(vdf['swe']['vz_mps'])}")
```

固定入口・温かいイオンの例は [examples/fixed_entry.py](../examples/fixed_entry.py) を参照してください。

---

<a id="物理入力"></a>

### 物理入力

<a id="fixedentryparams"></a>

#### `FixedEntryParams`

法線入口条件と半 Maxwell 放出源を直接指定します。

| 属性 | 既定値 | 単位・意味 |
| --- | --- | --- |
| `ion_density_m3` | `8.7e6` | m⁻³。上流イオン密度 $`n_{i\infty}`$ |
| `ion_entry_speed_mps` | `405299.88897111727` | m/s。内向き法線入口速度 $`u_{i\infty}`$ |
| `ion_temperature_ev`, `ion_pressure_factor` | `0.0`, `1.0` | eV, 無次元。イオン温度と圧力項係数 |
| `electron_temperature_ev` | `12.0` | eV。背景電子温度 $`T_e`$ |
| `electron_drift_mps` | `0.0` | m/s。背景電子の内向き法線ドリフト $`v_d`$ |
| `emission_density_m3`, `emission_temperature_ev` | `0.0`, `2.2` | m⁻³, eV。放出電子 Maxwell 規格化 $`N_{\mathrm{em}}`$（外向き半分の密度は $`N_{\mathrm{em}}/2`$）と温度 |
| `ion_mass_kg`, `electron_mass_kg` | 陽子・電子質量 | kg |

<a id="zhaoparams"></a>

#### `ZhaoParams`

太陽高度と全風速から法線条件と光電子源を構成します（[変換規則](model/zhao/closures.md#太陽風と照射角からの入力)）。属性と既定値は Fortran の `zhao_equilibrium_input` と同一です。

| 属性 | 既定値 | 意味 |
| --- | --- | --- |
| `sun_elevation_deg` | `60.0` | 太陽高度 $`\alpha`$（`0`〜`90`） |
| `ion_density_m3` | `8.7e6` | 上流イオン密度 |
| `photoelectron_reference_density_m3` | `64e6` | 垂直入射時の光電子規格化密度 $`n_{\mathrm{pe,ref}}`$ |
| `electron_temperature_ev`, `ion_temperature_ev`, `ion_pressure_factor` | `12.0`, `0.0`, `1.0` | `FixedEntryParams` と同じ |
| `photoelectron_temperature_ev` | `2.2` | 光電子温度 $`T_{\mathrm{pe}}`$ |
| `solar_wind_speed_mps` | `468e3` | 全太陽風速 $`v_{\mathrm{sw}}`$ |
| `ion_mass_kg`, `electron_mass_kg` | 陽子・電子質量 | 粒子質量 |
| `electron_drift_mode` | `"normal"` | `"normal"`, `"full"`, `"zero"`（無ドリフトの A / C には `"zero"` を指定） |
| `ion_drift_mode` | `"normal"` | `"normal"`, `"full"` |
| `electron_distribution` | `"orbit"` | 背景電子の分布。`"orbit"`（上流の分布をエネルギー保存で運ぶ）または `"separable"`（Zhao et al. 2021 の式 (5)。[分離形](model/zhao/background-electrons.md#分離形)）。`"separable"` は解マップを付けたソルバーでは `ValueError` |

両入力型とも、読み取り専用の導出プロパティとして `length_scale_m`、`density_scale_m3`、`v_swe_th_mps`、`v_emission_th_mps`、`cs_mps`、`mach`、`u`、`tau` を持ちます（`ZhaoParams` はさらに `alpha_rad`, `normal_wind_speed_mps`, `electron_drift_mps`, `ion_entry_speed_mps`, `emission_density_m3`, `emission_temperature_ev` を提供します）。

---

<a id="sheathsolver"></a>

### ソルバーと設定（`SheathSolver`）

```python
SheathSolver(
    search=SearchOptions(),
    profile=ProfileOptions(),
    continuation=ContinuationOptions(),
    equilibrium_atlas=None,
)
```

| メソッド | 戻り値 | 動作 |
| --- | --- | --- |
| `solve_equilibrium(inputs, *, branch="auto", initial_guess=None)` | `EquilibriumResult` | 指定 Type、または `auto` 順で最初の物理解。`initial_guess` に過去の `EquilibriumResult` を渡すと同 Type の初期値に追加 |
| `solve_equilibrium_candidates(inputs, *, branch="auto", deflation=True, max_roots=16)` | `CandidateSet` | 見つかった全物理解（`candidates` タプルと `diagnostics`）。`max_roots` は Type ごとの上限 |
| `build_profile(equilibrium)` | `SheathProfile` | 探索を行わず、`equilibrium.inputs` で元の方程式と物理解判定を検査して再構成 |
| `solve_profile(inputs, *, branch="auto", initial_guess=None)` | `SheathProfile` | `solve_equilibrium` に続けて `build_profile` を実行 |
| `build_equilibrium_atlas(parameters, *, branches=("A", "B", "C"), options=None, deflation=False)` | `EquilibriumAtlas` | 新しい解マップを構築して返す（ソルバーに添付済みの表は変更しない） |

- `branch="auto"` の試行順：`ZhaoParams` で `sun_elevation_deg < 20` のとき `C → A → B`、それ以外は `A → B → C`。
- 探索に失敗すると `SearchFailure` を送出し、`exc.diagnostics` に A / B / C 順の `SearchDiagnostics` を保持します。

#### `SearchOptions`

Fortran の `sheath_search_options` と同じ意味です（$`E_H`$ 指定専用の `scalar_max_depth` を除く）。

| 属性 | 既定値 | 制約・意味 |
| --- | --- | --- |
| `method` | `"auto"` | `"auto"`, `"newton"`, `"lm"`, `"bracket"`（`"bracket"` は明示的な `"B"` / `"C"` のみ） |
| `residual_tolerance` | `1e-10` | 正。規格化残差の許容値 |
| `max_iterations`, `max_backtracks`, `max_starts` | `100`, `24`, `32` | 反復（0 以上）、直線探索（1 以上）、初期値数（1 以上）の上限 |
| `use_default_guesses` | `True` | 標準初期値を使うか |
| `bracket_points` | `96` | 2 以上。スカラー探索格子点数 |
| `potential_extent` | `200.0` | 正。探索電位の無次元上限 |
| `upstream_band_tolerance` | `0.0` | 0 以上 1 未満。正ドリフト A / C の上流帯許容幅（割合） |
| `upstream_field_floor_v_m` | `0.0` | 0 以上。正ドリフト A / C の上流帯の場不足上限 [V/m] |

#### `ProfileOptions`

位置と電位は無次元量（長さ尺度 `inputs.length_scale_m`、電位尺度 `inputs.emission_temperature_ev`）で指定します。

| 属性 | 既定値 | 制約・意味 |
| --- | --- | --- |
| `zmax_hat` | `80.0` | 正。返す高さの上限（`length_scale_m` の倍数） |
| `n_profile_grid` | `600` | 32 以上。B / C の電位点数（内部では最低 600 点を使用） |
| `n_type_a_grid` | `8000` | 32 以上。Type A の境界側と上流側の各区間で使う電位点数（各区間で最低 2000 点） |
| `profile_phi_tol_hat` | `1e-3` | 正。上流側の打ち切り電位 $`\lvert \hat{\phi} \rvert`$。上限は Type A では極小電位の絶対値の半分、B / C では壁電位の絶対値の半分 |
| `type_a_phi_m_eps_hat` | `1e-5` | 正。Type A で極小電位との差がこの値未満の出力点を間引く幅（$`\lvert \hat{\phi}_m \rvert`$ の 5% が上限） |
| `upstream_band_margin` | `0.05` | 0 より大きく 1 未満。受理した上流帯がある根で帯の手前に残す余白の割合 |

Type A は極小点から両側へ積分します。`type_a_phi_m_eps_hat` は積分後の出力にだけ適用し、出力区間の両端と、区間内にある極小点は必ず残します。高さや電位の打ち切りと間引きにより、返る点数は設定した格子点数と異なります。複数の解を比較する場合は `profile.z_m` で高さを確認し、`profile.sample(z)` で同じ高さの値を取り出せます。

#### `ContinuationOptions`

Fortran と同一です（`method="parameter"` または `"arclength"`, `initial_step=0.25`, `min_step=1e-4`, `max_step=0.5`, `max_steps=128`, `max_root_distance=0.75`）。

---

<a id="結果"></a>

### 結果・プロファイル・VDF

#### `EquilibriumResult` / `CandidateSet` / `DensityResult`

- **`EquilibriumResult`** の属性・メソッド：
  - `inputs`, `branch`, `surface_potential_v`, `minimum_potential_v`, `ambient_electron_density_m3`（規格化 $`N_e`$）, `residual_norm`, `diagnostics`（`SearchDiagnostics`）, `upstream_negative_band_v`, `upstream_field_deficit_v_m`
  - `density(potential_v, *, side="upper") -> DensityResult`：指定電位 [V]（スカラーまたは配列）での局所密度。Type A は `side="lower"` または `"upper"` を選択。
- **`CandidateSet`**：`candidates: tuple[EquilibriumResult, ...]` と `diagnostics: SearchDiagnostics`。
- **`DensityResult`**：`ion_m3`, `electron_free_m3`, `electron_reflected_m3`, `emitted_free_m3`, `emitted_captured_m3` とプロパティ `charge_c_m3` [C/m³]。

#### `SheathProfile`

| 属性・メソッド | 意味 |
| --- | --- |
| `equilibrium` | 元の `EquilibriumResult` |
| `z_m`, `z_hat`, `potential_v`, `electric_field_v_m` | 境界から上流への読み取り専用 NumPy 配列（非一様間隔） |
| `density` | 配列を保持する `DensityResult` |
| `turning_height_m` | Type A の極小高さ [m]（B / C は `-1.0`） |
| `sample(z, *, unit="m") -> dict` | 位置 `z` での局所状態（電位・電場・枝の区間・カットオフ速度・各集団の密度） |
| `fluxes(z, *, unit="m") -> dict` | 位置 `z` での正確な軌道流束・電流・平均速度（表示格子ではなく分布積分で計算）。`electron_distribution="separable"` では、背景電子の流束はその位置の分布の流束で、位置によって変わる |
| `vdf(z, *, species="all", unit="m", n_v=4001, n_sigma=6.0, ion_sigma_frac=0.03) -> dict` | 位置 `z` での 1 次元速度分布関数 $`g(v_z)`$（$`\int g\,dv_z = n(z)`$） |

- 位置 `z` の単位は既定で `"m"` です。無次元位置を渡す場合は `unit="hat"` を明示します。計算区間外は `ValueError` です。格子点の間では、電位と電場を高さについて線形補間し、その電位と極小点に対する位置から局所密度・流束・速度分布を計算します。
- **`sample` / `fluxes` の主なキー**（集団略称：`swe`＝背景電子、`swi`＝イオン、`phe`＝放出電子）：
  - `sample`：`branch`, `side`, `z_m`, `z_hat`, `phi_V`, `E_Vpm`, `vcut_swe_mps`, `vcut_phe_mps`, `v_i_mps`, `swe_reflected_active`, `phe_captured_active`, `n_swi_m3`, `n_swe_f_m3`, `n_swe_r_m3`, `n_phe_f_m3`, `n_phe_c_m3`, `n_total_m3`, `rho_m3`（および対応する `*_hat`）
  - `fluxes`：`sample` の全キーに加え、`Gamma_net_m2s`, `J_net_Apm2`、集団別の `Gamma_{swi,swe,phe}_signed_m2s`, `J_{swi,swe,phe}_signed_Apm2`, `mean_v_{swi,swe,phe}_mps`、および成分別の `Gamma_*_m2s`, `J_*_Apm2`。**`*_signed_m2s` と `*_Apm2` はすべて $`+z`$ 向きを正とします**（例：境界へ入るイオン数流束は `-fluxes["Gamma_swi_signed_m2s"]`）。
- **`vdf` の戻り値と制約**：
  - `species` は `"swe"`, `"phe"`, `"swi"`, `"all"`。`n_v` は 201 以上の整数（偶数は +1 して奇数化）。
  - 戻り値 dict は `"state"`、`"species"` と、要求した各集団の dict（`"vz_mps"`, `"g_total"`、さらに `"swe"` は `"g_free_incoming"`, `"g_reflected_incoming"`, `"g_reflected_outgoing"`、`"phe"` は `"g_free_outgoing"`, `"g_captured_outgoing"`, `"g_captured_returning"`）を含みます。
  - イオン VDF は冷たいビームを幅 `ion_sigma_frac` の Gauss 分布で表示用に正則化したものです。**温かいイオン（`ion_temperature_ev > 0`）では定義されないため `ValueError`** になります。温かいイオンでは `species="swe"` または `"phe"` を指定してください。

---

<a id="解マップ"></a>

### 解マップ（`EquilibriumAtlas`）

構築・保存・読込と候補探索の実行例は [examples/solution_atlas.py](../examples/solution_atlas.py) にあります。

| 名前 | 意味 |
| --- | --- |
| `EquilibriumAtlas(points=(), *, options=None)` | 呼び出し側所有の解マップ。`points` は `AtlasPoint` のタプル |
| `atlas.add(result, *, component=None, search=None)` | 元の方程式と物理解判定を検査して登録する（求解による自動登録は行わない） |
| `atlas.save(path)` / `EquilibriumAtlas.load(path, *, options=None)` | Fortran の `sheath_equilibrium_atlas` と互換の版付きテキスト形式で保存・読込 |
| `atlas.attempts` | `build_equilibrium_atlas` が記録する入力・Type ごとの結果（`"accepted"` / `"excluded"` / `"unresolved"` と `diagnostics`） |
| `AtlasOptions` | 既定：`neighbors=8`, `max_distance=1.0`, `interpolate=True`, `component_distance=0.75` |
| `AtlasPoint` | 記録点（`branch`, `component`, `key`, `coordinates`, `spectrum_shape`） |

Fortran が保存した bin スペクトルの記録も読み込めますが、Python の Maxwell 源の問い合わせには使用しません。

---

<a id="fixed-reservoir"></a>

## Part 3：遠方固定モデル

遠方 0 V のリザーバーで全速度域の電子分布と密度を固定するモデル群です（物理モデルと模式図は [物理モデル：遠方固定モデル](model/fixed/index.md#fixed-reservoir) を参照してください）。

- 入射速度は壁向き（$`-z`$ 向き）を正、温度は eV、放出は外向き数流束 [m⁻² s⁻¹] で指定します。
- 有限箱では 0 V の上端からの入射分を用い、外側領域付きモデルでは遠方で全電子密度 $`=`$ イオン密度（準中性）である必要があります。
- 有限箱と外側領域の計算には Fortran の [`fixed_reservoir_solver`](fortran-api.md#fixed-reservoir) を使います。

### 計算例

次の条件では、仮の中性谷底の局所判定は Type B 側（`"B"`）を示します。高さ 56.5 m の有限箱では上端付近に谷が現れ `A` となり、外側領域付きモデルでは枝を省略すると、シースの外側に谷を持つ `B_out` が得られます。

```python
from scipy.constants import elementary_charge
from sheath_model import (
    FixedReservoir, MaxwellianElectrons, MaxwellianEmission,
    classify_branch, solve_finite_column, solve_presheath,
)

wind = FixedReservoir(
    (MaxwellianElectrons(density_m3=20e6, temperature_ev=4.0, drift_mps=400e3),),
    ion_density_m3=20e6,
    ion_speed_mps=400e3,
    ion_temperature_ev=10.0,
)
emission = MaxwellianEmission(flux_m2_s=36e-6 / elementary_charge, temperature_ev=2.2)

criterion = classify_branch(wind, emission)
column = solve_finite_column(wind, emission, height_m=56.5)
outer = solve_presheath(wind, emission)

print("criterion:", criterion.outcome, f"(R={criterion.ratio:.3f})")
print("finite column:", column.branch, f"z_min={column.minimum_height_m:.2f} m")
print("presheath:", outer.branch, f"phi_band={outer.band_potential_v:.3f} V, phi_min={outer.minimum_potential_v:.3f} V")
```

<a id="fixed-inputs"></a>

### 入力クラス

横流れモデルと補助計算もこの入力を使います。

| クラス | 属性と制約 |
| --- | --- |
| `MaxwellianElectrons(density_m3, temperature_ev, drift_mps=0.0)` | 全速度域の密度（正）、温度（正、eV）、内向き法線ドリフト [m/s]。複数成分をタプルで足し合わせ可能 |
| `KappaElectrons(density_m3, core_temperature_ev, kappa)` | 全速度域の密度（正）、コア温度（正、eV）、$`\kappa > 1`$（中心静止） |
| `FixedReservoir(electrons, ion_density_m3, ion_speed_mps, ion_temperature_ev=0.0, ion_pressure_factor=1.0, ion_mass_kg=..., electron_mass_kg=...)` | 電子成分の列（空不可）、正のイオン密度・速度・質量。温イオンの入口は超音速が必要 |
| `MaxwellianEmission(flux_m2_s, temperature_ev)` | 半 Maxwell 放出の総外向き数流束（非負、プロファイルソルバーは正）と温度（正、eV） |
| `BinnedEmission(energy_edges_ev, bin_flux_m2_s)` | 厳密に増加する非負のエネルギー境界 [eV] と各 bin の積分数流束（非負）。各 bin の流束を保つ連続なスペクトルに再構成する（[再構成の定義](model/fixed/binned-emission.md#fixed-binned-emission)）。`flux_above`・`differential_flux` はこの再構成を返す |
| `lambertian_emission(total_energy_edges_ev, bin_flux_m2_s) -> BinnedEmission` | 全運動エネルギーの境界 [eV]（厳密に増加・非負）と各 bin の半球の数流束 [m⁻² s⁻¹] を、法線エネルギーの bin 源へ写す。各エネルギーの殻の中で位相空間密度が一定で、角度分布が余弦則に従うと仮定する。下端が正なら 0 を補う。境界で厳密で、bin の間の形は bin を細かくして確かめる |
| `EmissionSpectrum`（`Protocol`） | 独自の放出スペクトルを `classify_branch`、`turning_field_difference`、`steady_outflow_above` に渡す場合は、Python で `flux_above(barrier_ev)` [m⁻² s⁻¹] と `differential_flux(energy_ev)` [m⁻² s⁻¹ eV⁻¹] を実装する。各呼び出しではエネルギー [eV] が 1 つ渡され、実数を 1 つ返す |

`FixedReservoir` の補助メソッド（規格化速度 $`u = v / \sqrt{2e/m_e}`$、単位 $`\sqrt{\mathrm{eV}}`$）：

- `reservoir.phase(u)`：規格化速度 $`u`$ での電子分布（$`u`$ で積分すると数密度 [m⁻³]）
- `reservoir.inward_flux(depth)`：深さ `depth` [V] を越えて到達する入射電子数流束 [m⁻² s⁻¹]
- `reservoir.passing_density(depth)`：深さ `depth` [V] での通過背景電子密度 [m⁻³]
- `reservoir.ion_density(potential_v)`：電位 `potential_v` [V] でのイオン密度 [m⁻³]

### 診断・プロファイル関数

| 関数 | 動作と引数の制約 |
| --- | --- |
| `classify_branch(reservoir, emission, *, ratio_tolerance=1e-7, scan_points=96) -> BranchCriterion` | 仮の中性谷底を探し、位相空間密度比 $`R`$ で判定する。`ratio_tolerance > 0`, `scan_points >= 8` |
| `turning_field_difference(reservoir, emission, depth_v, barrier_ev, offset_v) -> float` | 谷から `offset_v` [V] 高い両側での $`E_{\mathrm{wall}}^2 - E_{\mathrm{up}}^2`$ [V²/m²]。`0 <= offset_v <= min(depth_v, barrier_ev)` |
| `solve_finite_column(reservoir, emission, height_m, *, branch=None, points=2049, order=80) -> FiniteColumnSolution` | 高さ `height_m > 0`・上端 0 V（電場自由）の零電流解。`branch` は `"A"`, `"B"`, `"C"`, または `None`（単調解（0 V で全放出が脱出するなら `C`、そうでなければ `B`）を先に試し、高さに届かなければ `A`）。`points >= 129`, `order >= 24`。正の外向き流束を持つ `MaxwellianEmission` または `BinnedEmission` |
| `solve_presheath(reservoir, emission, branch=None, *, seed=None, nodes=33, order=96, far_tau=16.0, replacement="time") -> PresheathSolution` | 外側領域付きの零電流解。`branch` は `"A"`, `"B_out"`, `"B_nw"`, `"C"`、または `None`（[決まった順](model/fixed/branches.md#presheath-branches) に試し、最初に解けた枝を返す。順は計算時間のためで、安定性による選択ではない）。遠方は準中性で、放出は正の外向き流束を持つ `MaxwellianEmission` または `BinnedEmission`。`seed` は `"B_out"` か `None` のときだけ渡せる。`nodes` は外側の collocation 節点数（fold 端の `B_out` では折り返し領域の、谷が正の `A`・`B_nw`・正則な端の `B_out` では外側全体の）で 9 以上の奇数、`order >= 24` は軌道積分の求積次数、`far_tau` は外側を解く距離 $`\tau`$ の上限で 1〜50、`replacement` は外側領域の置換則で `"time"`（滞在時間に比例）、`"distance"`（距離に比例）、`"conserving"`（数を保存）のどれか（[置換則](model/fixed/replacement.md#置換則)）。`"conserving"` は遠方の分布が電流を持たない入力（電子の正味流束とイオンの流束の差が相対 $`10^{-6}`$ 以内）だけを受け付け、`A` と `C` の外側も `nodes` 点の節点で、fold 端の `B_out` は谷の先をさらに `nodes - 1` 点で解く（[数を保存する置換](model/fixed/replacement.md#数を保存する置換)） |
| `replacement_targets(reservoir, energy_ev) -> tuple` | 外側領域の置換先（外向き、内向き）の分布（単位は `reservoir.phase` と共通）。遠方の法線エネルギー `energy_ev` [eV] が負のところは遠方の速度 0 の値 |

### 戻り値クラスと例外

- **`BranchCriterion`**：
  - `outcome`：`"A"` / `"B"` / `"marginal"` / `"no_current"`（放出 0 または障壁なし電子流束 $`\le`$ イオン流束）/ `"no_minimum"`（走査点で電子過剰がすべて負）/ `"unresolved"`（候補を一意に絞れなかった）
  - `neutral_depth_v`, `emission_barrier_ev`, `ratio`（比 $`R`$）, `effective_emission_temperature_ev`（$`\Gamma_{\mathrm{esc}} / g(B)`$）
- **`FiniteColumnSolution`**：
  - `branch`, `z_m`（壁 0 m → 上端 $`H`$）, `potential_v`, `field_v_m`, `escaping_flux_m2_s`, `minimum_height_m`, `monotone_max_height_m`（単調解で届く最大高さ。`A` 解でも入る。有限上限がない場合は `inf`）
- **`PresheathSolution`**：
  - `branch`, `replacement`（解いた置換則）, `wall_potential_v`, `band_potential_v`（準中性域の端の電位）, `minimum_potential_v`（谷の電位。`C` では壁電位、`B_nw` では `None`）
  - 外側領域：`outer_tau`（端 $`\tau = 0`$ から、置換長 $`\ell`$ を単位とした距離。滞在時間に比例する置換では $`\ell = v_{\mathrm{ref}} t_{\mathrm{conv}}`$）, `outer_potential_v`, `outer_current_a_m2`（各節点の法線電流密度 [A/m²]。壁へ向かう電子が正で、$`e`$（電子の正味流束 − イオンの流束）。`"conserving"` では全ての節点で端の値）
  - 置換の内訳（隣り合う外側の節点の間ごと、要素数は `outer_tau` より 1 少ない）：`outer_time_share`（時間に比例する率の割合 $`a`$。`"time"` で 1、`"distance"` で 0）, `outer_amplitude`（置換先の倍率 $`\gamma`$。`"time"` と `"distance"` で 1）。`time_share_coefficient` は `"conserving"` の係数 $`\beta`$ [$`\mathrm{V}^{-1/2}`$] で、ほかの置換則では `None`
  - 無衝突シース：`sheath_z_m`, `sheath_potential_v`, `sheath_field_v_m`（壁から準中性域へ向かい漸近端の手前で停止）
  - 置換されて戻る放出電子：`replaced_return_energy_ev`（遠方エネルギー [eV]、昇順）, `replaced_return_flux_m2_s_ev`（遠方エネルギーあたりの、壁へ戻る数流束 [m⁻² s⁻¹ eV⁻¹]）, `replaced_return_bin_flux_m2_s`（隣り合うエネルギーの間の数流束 [m⁻² s⁻¹]、要素数は 1 少ない）。外側で折り返す放出電子がない（谷が 0 V 以下の `A`、`C`）と空
  - 残差・継続：`current_residual_a_m2`, `outer_neutrality_residual_m3`, `outer_well_seed`（fold 端の `B_out` のみ。他は `None`）
- **`OuterWellSeed(minimum_depth_v, band_above_minimum_v, minimum_tau, escaping_flux_m2_s, turning_path=())`**：
  - fold 端の `B_out` の継続用シード。近い条件の解の `outer.outer_well_seed` を次の `solve_presheath(..., seed=...)` へ渡すと、折り返し領域をその形から解き始めます。`turning_path` は谷を 0、準中性域の端を 1 とする昇順座標と $`\tau`$ の組です。
- **例外**　両プロファイルソルバーは引数不正で `ValueError`、解が見つからないときに `ArithmeticError` を送出します。`solve_presheath` では、メッセージに含まれる枝とその理由から、[物理条件による棄却](model/fixed/branches.md#presheath-branches) と収束の失敗を区別できます。

| 文（抜粋） | 意味 |
| --- | --- |
| `the local closure gives no seed for ...` | シースと外側を一緒に解く初期値を作れない |
| `the coupled outer collocation did not converge` | シースと外側の連立が収束しない |
| `the outer potential settles at ... instead of returning to the far 0 V` | 外側が遠方の別の中性電位に落ち着く |
| `the outer potential falls below 0 V ...` | ドリフトのある遠方分布で、外側の電位が負のまま下がるか、0 V を越えた後に 0 V より下がる |
| `the outer neutral root vanishes ...` | 外側の中性根が途中で消える（イオンの流入がほぼ音速など） |
| `the outer potential dips below 0 V: an outer valley (B_out)` | `B_nw` を求めたが外側に谷がある |
| `the outer potential rises from the ... edge` | `A` 以外で外側の電位が端から上がる |
| `the fold edge lies on the outer valley (the A solution)` | fold 端の `B_out` の端が谷に重なった（$`R > 1`$ で `A` と同じ解） |
| `the outer neutral potential jumps at the ... edge` / `... jumps between nodes` | 外側の電位が端で跳ぶか、節点ごとに別の中性根へ移る（区間の中点で準中性が崩れる） |

---

<a id="steady-tools"></a>

## Part 4：定常の仮定の検査と時間発展

定常の平面が成り立つための必要条件、非線形の外側の検査、時間依存の平面の計算です（使い分けは [存在の検査と時間発展](model/steady/checks.md#steady-checks-family)）。Fortran 版は [Fortran API 第 10 節](fortran-api.md#steady-tools) です。

### 定常平面の必要条件

どれも無衝突・定常・一次元の静電場、吸収壁と既知の放出源、横の補給や散乱のない電子を仮定した **否定の必要条件** です。電位は遠方の風を 0 V とし、`wall_potential_v` は壁電位 $`W`$、`minimum_potential_v` は壁と遠方を含む全域の最低電位 $`m \le \min(0, W)`$ [V] です。

| 関数 | 動作と戻り値 |
| --- | --- |
| `steady_outflow_above(reservoir, emission, *, wall_potential_v, minimum_potential_v, threshold_ev) -> SteadyOutflow` | 遠方の分布を両向きとも指定したときの、遠方の法線エネルギー `threshold_ev` $`\ge 0`$ [eV] 以上の外向き数流束の比較。`wind_flux_m2_s`（風が要求する量）、`reflected_flux_m2_s`（跳ね返った風）、`emitted_flux_m2_s`（壁から抜けた放出電子）と `excess_m2_s`（反射 ＋ 放出 − 要求。負にもなる） |
| `steady_inflow_balance(reservoir, emission, *, wall_potential_v, minimum_potential_v) -> InflowBalance` | 入射の半分だけを指定し、イオンを全通過とした遠方の釣り合い。`incoming_density_m3`、`reflected_density_m3`、`emitted_density_m3`（遠方での入射・反射・壁由来の密度 [m⁻³]）、`electron_excess_m3`（その和 − イオン密度）、`current_a_m2`（外向きを正とする電流密度 [A/m²]）、`inflow_slope_m3_ev`（入射分布の原点での片側微分 [m⁻³/eV]。正なら負の谷から 0 V へ単調に近づく解と両立しない） |
| `steady_density_lower_bound(reservoir, emission, *, panels=512) -> float` | 壁と全域の最低電位をともに自由にしたときの、零電流を満たす全ての候補についての遠方の電子密度の下限 [m⁻³]。丸めを超えてイオン密度より大きければ中性な解はない。`panels` は正の整数 |
| `steady_ion_reflection_bound(wind, emission, *, potential_ceiling_v, panels=512) -> IonReflectionBound` | 運動論的なイオン（`KineticWind`）で、全域の電位が `potential_ceiling_v` $`\ge 0`$ [V] 以下のとき。`incoming_ion_m3`、`reflected_ion_upper_m3`（反射イオンの上限）、`electron_lower_m3`（零電流に要る電子密度の下限）、`excess_lower_m3`（電子の下限 − 入射と最大反射のイオン。正なら中性な遠方につながらない） |
| `valley_density_upper_bound(reservoir, emission, *, minimum_drop_v) -> float` | 壁から谷までの電位差が少なくとも `minimum_drop_v` $`\ge 0`$ [V] のときの、谷での電子密度の上限 [m⁻³]。谷でのイオン密度と比べる（滑らかな谷では電子密度 $`\ge`$ イオン密度が必要）。上限が大きくても解の存在は示さない |

`reservoir` は `FixedReservoir`、`emission` は `MaxwellianEmission` か `BinnedEmission`（`steady_outflow_above` は任意の `EmissionSpectrum`）です。入射電子をすべて集めてもイオンの流束に届かない入力では、`steady_density_lower_bound` と `steady_ion_reflection_bound` は `ArithmeticError` を送出します。

### 非線形の外側の検査

| 関数 | 動作と戻り値 |
| --- | --- |
| `similarity_drop_lower_bound(inward_speed_mps, wind_inward_speed_mps, wind_speed_error_mps, *, electron_mass_kg=m_e) -> float` | 電位が高さと時刻の比だけで決まる外側を仮定したときの、端から外側の最低点までの落差の下限 [V]。2〜4 点の単調増加の配列で、端での入射速度と、同じ軌道の未擾乱の風での速度 [m/s]（内向き正）を渡す。`wind_speed_error_mps` は風の側の各速度に許す絶対誤差。0 は除外しないことを表し、解の存在は示さない |

2 つの速度の配列は、端の条件を `"nonlinear"` にした内層（[`InnerLayer`](#steady-connection)）の `inward_speed_mps` と `wind_inward_speed_mps` から、離れた節点を選んで作ります。同じ仮定のもう 1 つの検査は、内層の `similarity_minimum_excluded` です（[非線形の外側の検査](model/steady/checks.md#steady-nonlinear-checks)）。

### 時間依存の平面

```python
solution = solve_connection(reservoir, emission, end_omega_pe_t=t, options=ConnectionOptions())
```

未擾乱の風が吸収・放出する壁に接してから無次元時刻 $`\omega_{pe} t`$ = `end_omega_pe_t` までの平面の柱を解きます。

- `reservoir` は `FixedReservoir`（イオンは等温流体。全計算点で内向き超音速が必要）か `KineticWind`（運動論的な一価イオン）。電子は Maxwell 成分の和で、遠方で中性・電流 0（相対 $`10^{-12}`$）。
- `KineticWind(electrons, ion_temperature_ev, ion_mass_kg=m_p, electron_mass_kg=m_e)`：イオンの温度は正。イオンの密度は電子の密度の和、平均の入射速度は電子の密度で重み付けしたドリフト（属性 `ion_density_m3`、`ion_speed_mps`）で、初期のイオンは Maxwell 分布です。
- `emission` は `MaxwellianEmission` か `BinnedEmission`。放出 0 も扱えます。
- 参照量：イオン密度 $`n_0`$、密度が最大の電子成分の法線温度 $`T_0`$、$`v_0 = \sqrt{eT_0/m_e}`$、$`\omega_{pe}`$、$`\lambda_0 = v_0/\omega_{pe}`$。

`ConnectionOptions` の属性：

| 属性 | 既定値 | 意味 |
| --- | ---: | --- |
| `velocity_cells` | 384 | 各速度格子の偶数の bin 数。風と放出の最も冷たい Maxwell 成分の標準偏差に 3 bin 以上 |
| `wall_step_debye` | 0.06 | 壁の近く（最初の $`4\lambda_0`$ 以上）の格子幅 [$`\lambda_0`$]。0 より大きく 1 以下 |
| `outer_step_debye` | 2.0 | 外側の最大の格子幅 [$`\lambda_0`$]。壁の幅以上 |
| `grid_growth` | 1.04 | 隣り合う格子幅の比の上限（1 で一様） |
| `max_step_omega_pe_t` | 0.05 | 無次元の時間刻みの上限（0 より大きく 1 以下）。流体のイオンでは音速を含む Courant 条件でも制限 |
| `average_fraction` | 0.4 | 最後のこの割合の期間に Hann 窓を掛けて平均する。0 は最後の刻みの中点、1 は全期間 |
| `track_emission` | `False` | 壁から出た電子を区別して運ぶ（全体の場と分布は変わらない） |

`ConnectionSolution` の属性（流束は数流束、電流は電荷の符号を含む。速度・流束・電流は外向き正）：

| 属性 | 単位・意味 |
| --- | --- |
| `plasma_frequency_rad_s`, `thermal_speed_mps`, `debye_length_m` | $`\omega_{pe}`$、$`v_0`$、$`\lambda_0`$ |
| `mean_time_s`, `end_time_s` | 平均の窓の中心時刻と終了時刻 [s] |
| `z_m` | 壁、内部の面、遠方の基準の順の高さ [m] |
| `potential_v`, `electric_field_v_m` | 面の平均電位 [V]（右端で 0）と電場 [V/m] |
| `potential_std_v`, `wall_relative_std_v` | 同じ窓での、各面の電位と「壁 − 各面」の標準偏差 [V] |
| `wall_potential_v`, `minimum_potential_v`, `minimum_height_m` | 壁電位、両端を含む平均電位の最小とその高さ（各瞬間の極小の平均ではない） |
| `electron_flux_m2_s`, `ion_flux_m2_s` | 面での正味の数流束 [m⁻² s⁻¹]。壁の電子流束は放出を含む |
| `current_a_m2`, `displacement_current_a_m2` | 粒子の電流密度 $`e(\Gamma_i - \Gamma_e)`$ と $`\varepsilon_0\,\partial_t E`$ [A/m²] |
| `electron_density_m3`, `ion_density_m3` | 面の間のセル平均 [m⁻³] |
| `electron_velocity_mps`, `electron_vdf_s_m4`, `ion_velocity_mps`, `ion_vdf_s_m4` | 速度の bin の中心 [m/s] と縮約分布 [s m⁻⁴]（配列は `[cell, velocity]`、$`\sum f\,\Delta v = n`$）。流体のイオンでは `None` |
| `emitted_electron_vdf_s_m4`, `emitted_electron_flux_m2_s` | `track_emission` のとき、壁から出た電子の分布と各面の正味流束。それ以外は `None` |
| `electron_energy`, `ion_energy` | 開始から終了までの運動エネルギーの収支（`KineticEnergyBudget`。流体のイオンでは `ion_energy` は `None`） |
| `field_energy_j_m2`, `emission_energy_j_m2` | 終了時の電場のエネルギーと、放出の運動エネルギーの合計 [J/m²] |

`KineticEnergyBudget` は `change_j_m2`（柱の中の運動エネルギーの増分）、`net_inflow_j_m2`（両端を通る正味の流入。電子は放出を含む）、`electric_work_j_m2`（粒子電流と電場の積の積分。粒子が得ると正）、`residual_j_m2`（増分 − 流入 − 仕事。正なら数値的な加熱）です。

`solution.barriers_at(height_m, charge_number) -> EnergyBarriers` は、平均した電位を高さ `height_m` [m] まで線形補間し、電荷数 `charge_number`（0 でない整数。電子は −1）の粒子が `wall_to_height_ev`、`height_to_wall_ev`、`height_to_wind_ev`、`wind_to_height_ev` の各経路を通るのに要る最小の法線エネルギー [eV] と、`height_potential_v`、`wall_relative_v`（壁 − その高さ）を返します。凍結した平均の電位での値です。

---

<a id="steady-geometry"></a>

## Part 5：斜め磁場と三次元の幾何

横流れモデルの仮定（法線に平行な磁場、日照面で一様な内層）を外して調べる計算です（使い分けは [斜め磁場と三次元の幾何](model/steady/geometry.md#steady-geometry)）。位置・速度・磁場は天体中心の直交座標の 3 成分 [m、m/s、T] です。Fortran 版は [Fortran API 第 11 節](fortran-api.md#steady-geometry) です。

### 斜めの磁場の平面

```python
solution = solve_magnetized_connection(wind, emission, normal, axial_field_t,
                                       end_omega_pe_t=t, monitor_height_m=H, options=MagnetizedOptions())
```

| 入力 | 意味と制約 |
| --- | --- |
| `GyrotropicWind(velocity_mps, axis, electrons)` | 天体基準の風の速度、分布の軸（非零の 3 成分。内部で正規化）、`GyrotropicElectrons` の列 |
| `GyrotropicElectrons(density_m3, parallel_temperature_ev, perpendicular_temperature_ev, parallel_drift_mps=0.0)` | 密度と平行・垂直の温度（正）、風に対する軸方向のドリフト [m/s]。密度で重み付けしたドリフトの平均は 0 で、風は面に入射すること |
| `emission` | `MaxwellianEmission`（等方な半 Maxwell）か `LambertianSpectrum(total_energy_edges_ev, bin_flux_m2_s)`（全運動エネルギーの境界 [eV] と各 bin の半球の数流束 [m⁻² s⁻¹]。法線エネルギーへ写すと横速度の情報を失うので、このまま渡す） |
| `normal`、`axial_field_t` | 外向きの法線（非零の 3 成分）と、軸に沿う磁場の強さ [T] |
| `end_omega_pe_t`、`monitor_height_m` | 接触から終了までの時間 [$`1/\omega_{pe}`$]、放出電子の通過を記録する高さ $`H > 0`$ [m]（境界ではない） |

`MagnetizedOptions` の既定値は `cells_per_debye=8`、`samples_per_cell=64`、`max_step_omega_pe_t=0.0625`、`average_fraction=0.4`、`reference_speed=5.0`（参照の帯を広げる速さ [$`v_0`$]）、`guard_sigma=5.5`（流入側の余裕 [各成分の法線熱速度]）、`sequence=1`（乱数の系列）です。時間刻みは旋回角 0.125 rad 以内にも制限します。

`MagnetizedSolution` は、`plasma_frequency_rad_s`、`reference_length_m`（密度最大の成分の平行温度による $`v_0/\omega_{pe}`$）、`end_time_s`、`mean_time_s`、`monitor_height_m`、各節点の `height_m`、`potential_v`（セル間の電場から）、`force_potential_v`（粒子に使った補間電場の積分）、`field_v_m`（法線電場。背景の対流電場を除く）、`wind_density_m3`、`emitted_density_m3`、`reference_rms_v`（外側 2 割の電圧の RMS）、`reference_emitted_fraction`、`surface_charge_c_m2`（終了時の表面電荷）、`ion_inflow_m2`、`emitted_m2`、`wind_absorbed_m2`、`reabsorbed_m2`（全期間の累積数 [m⁻²]）を持ちます。

`solution.return_response(start_s, stop_s, delay_s, *, wavevector_rad_m=(0, 0, 0), angular_frequency_rad_s=0) -> ReturnResponse` は、時刻 $`[`$`start_s`, `stop_s`$`)`$ に高さ $`H`$ を初めて外向きに横切った放出電子について、遅延 `delay_s` 内の初回の帰還を集計します。`outgoing_m2`、`returned_m2`、`reabsorbed_m2`、`lost_m2`（出発・帰還・壁で吸収・領域外へ出た数 [m⁻²]）、`kernel`（帰還に $`\exp(i\omega\Delta t - i\mathbf k\cdot\Delta\mathbf r_\perp)`$ を掛けて全出発で割った複素数）、`mean_delay_s`、`rms_displacement_m` です。

### 運動量から電圧を復元する

`reconstruct_column_voltage(normal, wind_velocity_mps, magnetic_field_t, density_m3, step_s, momentum_flux_excess_pa, normal_field_v_m, *, electron_mass_kg=m_e) -> ColumnVoltage`

- `normal`、`wind_velocity_mps`、`magnetic_field_t`：外向きの単位法線、風 [m/s]、一様な磁場 [T]。`density_m3`（一定のイオン密度）と `step_s`（等しい時間刻み）は正。
- `momentum_flux_excess_pa`：時間区間ごとの電子の運動量流束の風からの差 $`m_e\int\mathbf v(\mathbf v\cdot\mathbf n)(f - f_{\mathrm{wind}})\,d^3v`$ [Pa]、形は `(N, 3)`。通過・反射・壁由来の全電子を含めます。
- `normal_field_v_m`：対流電場を除いた法線電場 [V/m]、初期の 0 を含む `N + 1` 点。

`ColumnVoltage` は `potential_v`（`N + 1` 個の時刻の電圧 [V]）、`mean_potential_v`（区間平均）とその内訳 `normal_stress_v`、`magnetic_v`、`inertia_v`、`integrated_current_a_m`（観測面から上流までの粒子電流の空間積分 [A/m]、形は `(N, 3)`）です。

### 磁力線と軌道

| 関数・メソッド | 戻り値と意味 |
| --- | --- |
| `trace_magnetic_connection(observer_position_m, wind_velocity_mps, magnetic_field_t, body_radius_m) -> MagneticConnection \| None` | 観測点を通る直線の磁力線と球の接続。接しない・接線なら `None`。磁場 0 は不可 |
| `line.ballistic_source(parallel_velocity_mps) -> BallisticSource \| None` | 風の対流に、観測者側へ向かう平行速度を加えて逆にたどった最初の交点 `position_m` と `flight_time_s` |
| `line.project_electrons(density_m3, parallel_temperature_ev, perpendicular_temperature_ev, *, inward_drift_mps=0, electron_mass_kg=m_e) -> ElectronProjection` | 風に対して内向きの平行ドリフト `inward_drift_mps` を加えた二温度 Maxwell 分布の、足元の法線への厳密な周辺分布 `normal`（`MaxwellianElectrons`）、その入射流束 `inward_flux_m2_s`、足元を通る案内中心の流束 `guiding_center_flux_m2_s` |
| `trace_electron_orbit(position_m, velocity_mps, wind_velocity_mps, magnetic_field_t, body_radius_m, *, backward=True, electron_mass_kg=m_e) -> ElectronCrossing \| None` | 一様な磁場と対流電場の中の旋回軌道を、半径 `body_radius_m` の球との最初の交点までたどる（既定は過去向き。速度は物理速度のまま渡す）。`position_m`、`velocity_mps`、`flight_time_s`、`normal_energy_ev` |
| `crossing.through_sheath(profile, height_m) -> SheathTransit` | 交点の下に `solve_connection` の解 `profile` を高さ `height_m` の局所の平面の層として置き、層を通る間の `reaches_wall`、`closest_height_m`、`flight_time_s`、`displacement_m`、`velocity_mps`。最初の交点を求める半径は $`R + h`$ にする |

`MagneticConnection` の属性：`footpoint_m`、`outward`（観測者側の単位ベクトル）、`field_polarity`（磁場がその向きなら +1、逆なら −1）、`normal`（足元の外向き法線）、`distance_m`、`convection_mps`（風の磁場に垂直な成分）、`footpoint_velocity_mps`、`normal_inflow_mps`、`parallel_inflow_mps`、`age_s`（直線が球に接し始めてからの経過時間。動かないなら無限大）。

### 時間変化する外側での帰還

```python
exterior = PlanarExterior(normal, wind_velocity_mps, magnetic_field_t, height_m, time_s, potential_v)
flight = exterior.trace_electron(velocity_mps, launch_time_s, end_time_s=None)   # 省略時は記録の最後まで
```

- `normal` は外向きの単位法線（長さの許容差 $`10^{-12}`$）、風と磁場は一様で一定。`height_m` は 2 点以上の増加する高さ（最低点が境界、0 以上）、`time_s` は 2 点以上の増加する区間端 [s]（共通の時計）、`potential_v` は形 `(len(time_s) - 1, len(height_m))` の擾乱電位 [V]（時間区間ごとに一定、高さ方向に折れ線）。一様な $`-\mathbf U\times\mathbf B`$ は内部で加えます。
- `trace_electron` の `velocity_mps` は最低点を外向きに横切る速度（$`\mathbf v\cdot\mathbf n > 0`$）、`launch_time_s` はその時刻です。
- `ExteriorFlight`：`returned`（最低点へ初めて戻った）、`reached_top`（先に上端へ届いた）、`flight_time_s`、`maximum_height_m`、`displacement_m`、`velocity_mps`、`field_work_ev`（擾乱電場の仕事）、`convection_work_ev`（対流電場の仕事）。両方の仕事の和が全運動エネルギーの変化 [eV] です。

### 傾いた磁場での放出

`maxwellian_gyro_escape(line, emission, parallel_speed_mps, *, potential_drop_v=0.0, electron_mass_kg=m_e) -> GyroEscape`

天体表面に静止した等方な半 Maxwell 放出（`MaxwellianEmission`）が、壁から電位降下 `potential_drop_v` $`\ge 0`$ [V] の薄い減速層を越えて抜ける分布です。`parallel_speed_mps` は移動する足元から見た外向きの平行速度 [m/s]（非負）。`outward_vdf_s_m4` は脱出電子の平行の一次元分布、`outward_flux_m2_s` は脱出の数流束、`magnetic_return_flux_m2_s` は障壁を越えた後に旋回で戻る分、`barrier_return_flux_m2_s` は越えられない分で、3 つの流束（表面の単位面積あたり）の和が元の放出です。横流れが放出の熱速度の 10 倍を超えると範囲外です。

### 球の外側の線形応答

`linear_spherical_response(line, electron_temperature_ev, outward_temperature_ev, *, outward_center_mps=None, gyro_emission=False, electron_mass_kg=m_e) -> SphericalResponse`

観測点から求めた `line` について、単一 Maxwell の風の平行温度と、外へ出る分布（反射を含む出射全体）の平行温度 [eV] から、観測点を通る磁力線に沿った外側の線形応答を求めます。`outward_center_mps` は出射分布の中心速度（省略すると移動する足元に合わせる）、`gyro_emission=True` は旋回で戻らない放出の形を使い（このとき `outward_temperature_ev` は壁の温度で、`outward_center_mps` は指定不可）。結果は `potential_v`（観測点の電位）、`edge_potential_v`（足元の端）、`edge_outward_flux_per_density_mps`、`edge_mismatch_fraction`、`minimum_phase_speed_mps`、`phase_speed_mps`、`source_positions_m`（形 `(N, 3)`）、`source_mismatch_fraction`、`contribution_v`（重みを含む寄与。和が `potential_v`）です。壁電位や放出電流は解きません。

### 電荷からの電位

| 関数 | 入力 |
| --- | --- |
| `planar_charge_mode(wavenumber_rad_m, relative_permittivity, height_m, charge_c_m2) -> ModeField` | 横波数 $`k \ge 0`$ [rad/m]、物質の比誘電率（正）、高さと面電荷 [C/m²] の配列 |
| `spherical_charge_mode(radius_m, degree, relative_permittivity, height_m, charge_c_m2) -> ModeField` | 半径 $`R > 0`$、球面調和関数の次数 $`\ell \ge 0`$（$`\ell = 0`$ は正味の電荷を許す）。面電荷は半径 $`R`$ での面積あたり |

高さは 0 の表面から厳密に増加し、最初の要素は自由表面電荷です。出力だけ欲しい高さでは電荷を 0 にします。`ModeField` は各高さでの `potential_v`（無限遠で 0）、`normal_field_v_m`（面のすぐ上の外向き電場）、`exterior_charge_c_m2`（その面より上の電荷からの $`\varepsilon_0(\kappa\Phi_H - E_H)`$、$`\kappa = k`$ または $`(\ell + 1)/r_H`$）です。$`k = 0`$ で全電荷が打ち消し合わないと `ValueError` です。

---

<a id="rarefaction-model"></a>

## Part 6：希薄波モデル

イオンの法線速さが音速より遅い面と、面から遠ざかる面（低い太陽、夜側）で、壁の電位と、その上のシース・イオンの希薄波を求めます（物理と仮定は [物理モデル：希薄波モデル](model/rarefaction/index.md#rarefaction-model)、横流れモデルとの使い分けは [同じ頁](model/rarefaction/index.md#rarefaction-day-night)）。電位は未擾乱のプラズマを 0 V とします。

### 計算例

月の太陽風（8.7 cm⁻³、12 eV、468 km/s、冷たいイオン）の、太陽高度 2° の面です。2.2 eV の光電子（垂直入射で 64 cm⁻³）を太陽高度の正弦に比例させて放出源にします。

```python
import math
from scipy.constants import electron_mass, elementary_charge
from sheath_model import MaxwellianElectrons, MaxwellianEmission, RarefactionWind, solve_rarefaction_sheath

sine = math.sin(math.radians(2.0))
wind = RarefactionWind((MaxwellianElectrons(density_m3=8.7e6, temperature_ev=12.0),), ion_speed_mps=468e3 * sine)
emission = MaxwellianEmission(
    64e6 * sine * math.sqrt(2 * elementary_charge * 2.2 / electron_mass) / (2 * math.sqrt(math.pi)), 2.2)
sheath = solve_rarefaction_sheath(wind, emission)
print(f"Mach {sheath.normal_mach:.3f}: wall {sheath.wall_potential_v:.2f} V, edge {sheath.edge_potential_v:.2f} V, "
      f"wave head {sheath.wave_speed_mps[-1] / 1e3:.1f} km/s")
# -> Mach 0.482: wall -23.23 V, edge -6.19 V, wave head 17.5 km/s

profile = sheath.profile(points=5)
print(profile.height_m.round(1), profile.potential_v.round(2))
# -> [  0.   47.9 130.2 311.9 737.2] [-23.23  -9.22  -6.73  -6.29  -6.21]
```

夜側の面では `ion_speed_mps` を負にし、光電子源を省きます。[二次電子放出の例](model/rarefaction/night.md)では `secondaries` を指定します。太陽高度を変えた例と、壁電位を指定した例は [examples/rarefaction_wall.py](../examples/rarefaction_wall.py) にあります。

### 入力

| クラス | 属性と制約 |
| --- | --- |
| `RarefactionWind(electrons, ion_speed_mps, ion_temperature_ev=0.0, ion_pressure_factor=1.0, ion_mass_kg=..., electron_mass_kg=...)` | 未擾乱のプラズマ。`electrons` は `MaxwellianElectrons` と `KappaElectrons` の列（混合可、1 成分以上、ドリフトなし）。κ は 1.5 より大きく、`core_temperature_ev` は運動温度の (κ−1.5)/κ 倍。イオンの密度は電子の密度の和（`wind.ion_density_m3`）。`ion_speed_mps` は未擾乱のイオンの法線速さ [m/s] で、壁向きが正。0 でも負でもよい。`ion_temperature_ev` は非負、`ion_pressure_factor`（イオンの圧力の係数 $`\gamma`$）と質量は正。既定の質量は陽子と電子 |
| `RarefactionSecondaries(peak_yield, peak_energy_ev=350.0, temperature_ev=3.0)` | 入射電子による[二次電子放出](model/rarefaction/night.md)。ピーク収率は非負、ピークのエネルギーと放出温度は正 [eV]。`secondaries=None` または収率 0 で無効 |
| 放出源 `emission` | 省略（`None`）で二次電子以外の放出なし。`MaxwellianEmission(flux_m2_s, temperature_ev)` か `BinnedEmission(energy_edges_ev, bin_flux_m2_s)`（[入力クラス](#fixed-inputs)）。壁の実面積あたりの外向きの数流束。bin 源は、bin の中で法線エネルギーあたりの流束が一様として扱い、遠方固定モデルの連続な再構成は使わない。流束が 0 の源は放出なしと同じ |

### 求解関数

| 関数 | 動作 |
| --- | --- |
| `solve_rarefaction_sheath(wind, emission=None, secondaries=None, monotone=False) -> RarefactionSheath` | 浮いた壁（零電流）の電位と、シースの端・波・流束。既定で半 Maxwell 源・`BinnedEmission`・二次電子のいずれでも空間電荷制限解（Type A）を探す。`monotone=True` では単調解だけを探す |
| `solve_rarefaction_at_wall(wind, wall_potential_v, emission=None, secondaries=None) -> RarefactionSheath` | 壁電位 `wall_potential_v` [V]（負）を指定した単調解。壁に流れる電流が `net_current_a_m2` に入る（[壁電位を指定した解](model/rarefaction/sheath.md#rarefaction-at-wall)） |

### 結果（`RarefactionSheath`）

| 属性 | 単位・意味 |
| --- | --- |
| `wind`, `emission`, `secondaries` | 解いた入力（流束 0 の放出源、ピーク収率 0 の二次電子源は `None`） |
| `normal_mach` | 法線マッハ数（未擾乱のイオンの法線速さ ÷ そこでの音速）。1 以上では波ができない |
| `wall_potential_v`, `edge_potential_v` | 壁電位とシースの端の電位 [V] |
| `edge_density_m3`, `edge_speed_mps` | 端の密度 [m⁻³] と、端でのイオンの速さ [m/s]（波があるときは端の音速） |
| `ion_flux_m2_s`, `electron_flux_m2_s`, `emitted_flux_m2_s` | 壁に届くイオン、壁に吸収される風の電子、壁から出る全放出電子の数流束 [m⁻² s⁻¹] |
| `escaping_flux_m2_s` | 壁に戻らず脱出する全放出電子の数流束 [m⁻² s⁻¹] |
| `secondary_yield` | 風の吸収電子 1 個あたりの二次電子放出数。壁へ戻る分も含む |
| `minimum_potential_v` | 最低電位 [V]。単調解では壁電位、制限解では壁より低い谷の電位 |
| `net_current_a_m2` | 外向き法線に沿う通常の電流 $`e(\Gamma_e - \Gamma_i - \Gamma_{\mathrm{esc}})`$ [A/m²]。浮いた壁では 0 |
| `electron_normalization` | 入力の電子密度に掛かる倍率。未擾乱のプラズマが、吸収されて戻らない電子と抜ける放出電子を含めて中性になるように決まる |
| `wall_field_v_m` | 壁の外向き電場 [V/m]（単調解では負、制限解では正） |
| `ion_wall_energy_ev` | 壁でのイオン流体の運動エネルギー [eV] |
| `edge_debye_length_m` | 端の電子の遮蔽で決まる Debye 長 [m]。波の幅（頭の速さ × 経過時間）がこれより十分大きいとき、波を準中性として扱える |
| `wave_speed_mps`, `wave_potential_v`, `wave_density_m3`, `wave_ion_speed_mps` | 波の標本（257 点）。高さ ÷ 経過時間 [m/s]、電位 [V]、密度 [m⁻³]、イオンの法線速さ [m/s]（壁向きが正）で、先頭が端（0 m/s）、最後が波の頭。最後の点より上は未擾乱のプラズマ。`normal_mach` が 1 以上では空の配列 |

`sheath.profile(points=200, closest=1e-3, wall_points=0) -> RarefactionProfile` は、既定（`wall_points=0`）では最低電位の点を `height_m=0` とし、そこから端へ向かう `potential_v`、`electric_field_v_m`（外向きが正）、`electron_density_m3`、`ion_density_m3` を返します。制限解で `wall_points` に正の整数を渡すと、壁（`height_m=0`）から谷の手前までの戻り層の `wall_points` 点を先頭に加え、全体の高さを壁から測ります。端との電位差が最初の `closest` 倍になるまで、電位差の対数で等間隔に `points` 点を取ります。`points` は 2 以上、`closest` は 0 より大きく 1 未満、`wall_points` は 0 以上です。

### 例外

入力の不正（ドリフトのある電子成分、κ が 1.5 以下の κ 成分、不正な二次電子源、正でない密度・温度・質量、`RarefactionWind` でない入力、`profile` の範囲外の引数）は `ValueError` です。解がないとき（単調解に限った計算で谷が必要になる、放出電子が風の電子を上回る、希薄衝撃波になる。[解がない条件](model/rarefaction/sheath.md#rarefaction-no-solution)）と、数値計算の失敗は `ArithmeticError` で、理由はメッセージに入ります。

---

<a id="diurnal"></a>

### 昼夜の自動切り替え

[物理モデルと使い分け](model/diurnal.md) ／ [実行例](../examples/diurnal_cycle.py)

```python
from sheath_model import DiurnalWind, RarefactionSecondaries, solve_diurnal_cycle

wind = DiurnalWind(8.7e6, 12., 468e3, 1.58822518786716e13,
                   rarefaction_kappa=4.5, rarefaction_secondaries=RarefactionSecondaries(1.2))
hours = [0., 6., 12., 18., 24.]
points = solve_diurnal_cycle(wind, hours, with_profile=True)
for hour, point in zip(hours, points):
    print(f"{hour:2.0f}  {point.model:11}  {point.branch}  {point.selected.wall_potential_v:8.3f} V")
```

- `DiurnalWind(density_m3, electron_temperature_ev, speed_mps, zenith_photo_flux_m2_s, photo_temperature_ev=2.2, ion_temperature_ev=0., ion_pressure_factor=1., ion_mass_kg=MP, electron_mass_kg=ME, rarefaction_kappa=0., rarefaction_secondaries=None, mach_half_width=0.25, crossflow_secondaries=None, crossflow_kappa=False, crossflow_mobile_ions=False)` は上流と放出源です。最初の 4 引数は必須で、各入力の単位と制約は [Fortran と共通](fortran-api.md#diurnal)です。希薄波側の二次電子は `RarefactionSecondaries`、横流れ側の二次電子は `CrossflowSecondaries` で指定します。`crossflow_kappa=True` で横流れ側のドリフト κ 分布（10 成分の Maxwell スケール混合）、`crossflow_mobile_ions=True` で線形の外側におけるシース内冷イオン加速を有効にします（効果は [重なり帯と段差の縮小](model/diurnal.md#diurnal-gap)）。
- `solve_diurnal_sheath(wind, solar_elevation_deg, *, with_profile=False)` は単点の `DiurnalSheath`、`solve_diurnal_cycle(wind, local_hours, *, latitude_deg=0., declination_deg=0., with_profile=False)` は入力順のタプルを返します。角度は度で −90〜90、地方太陽時は 0〜24 の空でない 1 次元配列です。入力不正は `ValueError`、採用できる解がない場合は `ArithmeticError` です。
- `point.selected` が採用した `DiurnalBoundary`、`point.estimate` は比較用の補間です。各量は [Fortran の成分名](fortran-api.md#diurnal)と同じで、`net_current_a_m2` は属性です。`point.model` と `point.branch` で採用モデルと枝を確認できます。候補の `point.crossflow`、`point.rarefaction` は未試行または失敗時に `None` です。`crossflow_status`、`rarefaction_status`、`exterior_status` は未試行で −1、成功で 0、失敗で正です。
- `with_profile=True` で、`point.profile` は壁からの高さに対する `RarefactionProfile`、`point.exterior` は `speed_mps`（高さ ÷ 経過時間）、`potential_v`、`density_m3` の配列を持つ `DiurnalExterior` です。波がない希薄波解は空配列を返します。要求しなかったプロファイルや失敗した外側は `None` です。要求時のみ横流れ候補で外側を検査し、必要なら内層も含めて線形で解き直します（`linear_exterior=True`）。このため、同じ風でも要求の有無で境界値が変わる場合があります。

<a id="field-line"></a>

### 磁力線移流

[交点・入口電場・後流のモデル](model/field-line.md) ／ [動作例](../examples/field_line.py)

`FieldLineWind(radius_m, density_m3, electron_temperature_ev, speed_mps, zenith_photo_flux_m2_s=0., photo_temperature_ev=2.2, ion_mass_kg=MP, electron_mass_kg=ME, ion_temperature_ev=0., ion_polytropic_index=1., reflection=None, photo_kappa=0., shadow=None, secondaries=None, exterior="linear", mirror=None)` に円の半径、風の数密度、電子温度、風速、天頂の光電子流束、光電子温度、イオンと電子の質量、上流イオン温度（0 で冷イオン）、ポリトロープ指数 $`\gamma \ge 1`$（1 で等温、3 で 1D 断熱）を指定します。温度は eV、その他は SI 単位です。質量の既定値は陽子と電子で、垂直対流速度 $`U\sin\theta_B`$ は上流イオン音速 $`\sqrt{e(T_e + \gamma T_{i0})/m_i}`$ を超える必要があります。残りの項目は、[面が電子を返す条件と昼の交点の外側](model/surface.md)です。

| 項目 | 渡すもの |
| --- | --- |
| `reflection` | `WallReflection`。面に当たった電子のうち戻る割合の、面から見た磁場方向のエネルギーに対する表。電子は、面から見て当たったときと同じ速さで戻る（[動く交点での式](model/surface.md#surface-reflection)） |
| `photo_kappa` | 光電子の法線方向の速さの $`\kappa`$。0 は Maxwell 分布、使うなら 2 より大きい値 |
| `shadow` | `SurfaceShadow(zenith_deg, fraction)`。太陽天頂角 [°]（0〜90 で昇順）と、凹凸で日の当たらない割合（0 以上 1 未満）の表。`SurfaceShadow.smith(rms_slope_deg, zenith_deg=None)` は、斜面の傾きの rms [°] から表を作る（角を省くと 0〜89.5° の 180 点） |
| `secondaries` | `CrossflowSecondaries`。`exterior="linear"` だけ |
| `exterior` | 昼の交点の外側。`"linear"` か `"nonlinear"`（内層と外側を一緒に解く。反射や磁気ミラーがあると 1 交点に 1 分以上かかる）。夜の交点は常に線形 |
| `mirror` | `MagneticMirror(ratio)`。面での磁場 ÷ 上の磁場の比（1 以上）。並べた比の磁力線は、ミラーの上で等しい面積を占める。`exterior="nonlinear"` と、一定の割合の反射（または反射なし）が必要 |

使えない組み合わせは `ValueError` です。条件を 1 つずつ加える例は [field_line_surface.py](../examples/field_line_surface.py) にあります。

```python
from sheath_model import FieldLineWind, prepare_field_line, solve_field_line_contacts

wind = FieldLineWind(1737.4e3, 8.7e6, 12., 468.e3, 1.58822518786716e13)
points = solve_field_line_contacts(wind, [-.5, 0., .3, .5], with_profile=True)
for p in points:
    if p.resolved:
        print(p.x_r, p.branch, p.wall_v, p.edge_v)
    else:
        print(p.x_r, "unresolved", p.status)

history = prepare_field_line(wind, 12, allow_partial=True)
print(history.missed_day, history.missed_night)
wake = history.sample(4., dy_r=.002, cells=1024)
print(wake.y_r[0], wake.ion_density_m3[0])
```

- `solve_field_line_contact(wind, x_r, *, bins=32, transition="curvature", with_profile=False)` は `FieldLineContact` を返します。$`-1 < X < 1`$ の風下座標 `x_r` を使い、$`X=-\sin\alpha`$（太陽高度 $`\alpha`$）です。解が得られなければ `ArithmeticError` です。
- `solve_field_line_contacts` は同じ引数で、`x_r` に空でない 1 次元の列を取り、入力順のタプルを返します。未解では `p.resolved` が偽、`p.branch` は空文字、`p.wall_v` は NaN、`p.profile` は `None` です。`p.status` は成功 0、成立条件を満たさないとき 2、数値的に分解できないとき 3 です。入力不正は呼び出し全体の `ValueError` になります。
- `bins` は正の速度区間数、`transition` は `"curvature"`、`"fan"`、`"frozen"`、`"poisson"`（[全周有限デバイ閉包](model/field-line.md#field-line-poisson)）のいずれかです。`with_profile=True` で解けた点の `profile` が `FieldLineProfile` になります。`profile.fan` は `"fan"` と `"poisson"` のときに `FieldLineFan`、それ以外で `None` です。
- `prepare_field_line(wind, panels_per_quadrant, *, bins=32, transition="curvature", allow_partial=False)` は昼と夜をそれぞれ正の整数 `panels_per_quadrant` に分け、`FieldLineHistory` を返します。`contacts` は風下座標順の交点で、プロファイルはありません。未解の区間を含むときは `ArithmeticError` です。`allow_partial=True` なら未解の区間を除いて続けますが、全区間が未解なら失敗します（`transition="poisson"` では夜側の希薄域まで解けるため、`allow_partial=False` のまま全周の履歴を構築できます）。
- `history.sample(x_r, *, dy_r, cells, wall_coupled=False)` は `FieldLineSlice` を返します。$`X\ge-1`$、`dy_r` は正のセル幅（半径単位）、`cells` は 4 以上で希薄波の先頭を越える数です。`wall_coupled=True` にすると、円に接する区間（$`-1 < X < 1`$）で断面の内側境界電位を有限デバイ背景の壁電位に結合します。同じ履歴で断面を任意の順序で求められます。`missed_day`、`missed_night`、`launched_column_m2`、`missing_source_bound_m2` は履歴では全体、断面ではその位置までの集計です。

交点の電位の基準、断面の `background_v` と `mode_v` の違い、密度や流束の単位を含む全成分は [Fortran の成分表](fortran-api.md#field-line)と共通です。影を渡したときの壁・最低点・`branch` は日の当たる部分の値で、流束と端の電位は面の平均です。計算はすべて Fortran で実行します。[OpenMP ビルド](getting-started.md#crossflow-openmp)では異なる交点を並列に解けます。

<a id="wake-api"></a>

### 後流の運動論と対向イオンビーム

[後流の運動論と対向流の物理](model/wake.md) ／ 実行例 [`examples/kinetic_wake.py`](../examples/kinetic_wake.py)・[`examples/arrival_wake.py`](../examples/arrival_wake.py)・[`examples/wake_beams.py`](../examples/wake_beams.py)

すべて `FieldLineWind` を第 1 引数に取り（`wake_continuity_flux` は風速 `speed_mps`）、距離は半径 $`R`$ 単位（`WakeBeamModes` と `WakeBeamVlasov` の出力波長・箱長・空間座標 `y_m` は SI の [m]）、エネルギーと温度は [eV] です。

| 関数 | 戻り値と主な引数 |
| --- | --- |
| `solve_kinetic_line(wind, x_r, *, half_bins=64, first_height_r=0.002, max_height_step_r=0.25, growth=1.07, extent_r=65.0, courant=0.8, electron_limit_thermal=7.0, ion_limit_cs=24.0, ion_temperature_ev=0.0, electron_kappa=0.0, correction_scale=1.0, sonic_estimate=True, surface_frame_emission=True) -> KineticLine` | $`X = -1`$ から指定した昇順の `x_r` までの 1D-1V 運動論的磁力線移流。面が電子を返す条件と `exterior="nonlinear"` を持つ `FieldLineWind` は `ValueError`。配列は `(X, Y)` または `(X, cell, velocity)` 順 |
| `wake_ion_fans(wind, x_r, y_r, *, tilt_rad=0.0) -> WakeIonFans` | $`X > 1`$ での上下両側（`plus_*`, `minus_*`）の独立な冷イオンまたはポリトロープイオン膨張扇の密度と `+B` 向き符号付き粒子流束 |
| `solve_wake_response(wind, faces_r, ion_density_m3, *, symmetric=True, electron_kappa=0.0, cutoff_ev=0.0) -> WakeResponse` | 指定したセル平均イオン密度に対する静止電子（既定 Boltzmann、`electron_kappa > 1.5` で 1D κ、`cutoff_ev > 0` で打ち切り Maxwell）の電位と電子密度 |
| `wake_continuity_flux(speed_mps, x_r, faces_r, density_m3) -> np.ndarray` | 2 つ以上の開いた断面 $`X \ge 1`$ のセル平均密度 `(nx, ncell)` から連続の式が要求する面流束 `(nx - 1, nface)` [m⁻² s⁻¹] |
| `solve_arrival_wake(wind, x_r, faces_r, *, ion_density_m3=None, velocity_edges_mps=None, quadrature_order=40, potential_weighted=False) -> ArrivalWake` | $`X \ge 1`$、半直線 `faces_r`（`0` から始まり外端は 0 V）での方向別電子到達閉包。`potential_weighted=True` で減速電位重み付きのランプ速度を使用 |
| `evolve_arrival_wake(wind, x_r, faces_r, *, max_step_r=0.005, subdivisions=4, quadrature_order=40, potential_weighted=False, front_debye_ratio=None, opening_density_m3=None, opening_velocity_mps=None, allow_folds=False, transfer_passes=1) -> ArrivalEvolution` | $`X = 1`$ から昇順の `x_r` まで、共通の `solve_arrival_wake` 電場の中で上下の冷イオン・ラグランジュシートを時間発展 |
| `trace_wake_electrons(wind, x_r, y_r, field_v_m, sample_y_r, velocity_mps, *, max_step_r=0.002) -> WakeTrace` | 電場履歴 `(nx, ny)` の中で最終断面 $`X \ge 1`$ の `(sample_y_r, velocity_mps)` から電子軌道を過去へたどり、`origin`（`+1`, `-1`, 遮蔽 `0`）と上流速度・位相空間密度を返す |
| `solve_wake_beam_modes(wind, local_density_m3, beam_speed_mps, ion_temperature_ev, k_lambda) -> WakeBeamModes` | 局所密度 `local_density_m3`、対向速度 `±beam_speed_mps`、各ビーム温度 `ion_temperature_ev` [eV]、無次元波数列 `k_lambda`（$`k\lambda_D > 0`$）に対する遅い静電ビームモードの `wavelength_m`, `frequency_rad_s`, `growth_rate_per_s`, `residual` |
| `solve_wake_beam_vlasov(wind, local_density_m3, beam_speed_mps, ion_temperature_ev, k_lambda, end_time_s, *, seed_amplitude=1e-4, cells=64, velocity_nodes=256, wavelengths=1, snapshots=161, kinetic_electrons=True) -> WakeBeamVlasov` | 局所周期箱での対向イオンビーム **1D Vlasov–Poisson ズームイン**。`kinetic_electrons=True` で因果的 2 極 Padé 電子 Landau 共鳴、`False` で断熱 Boltzmann 電子。`fitted_growth_rate_per_s`, `fitted_frequency_rad_s`, `max_potential_span_v`, `mass_error`, 時系列（`time_s`, `mode_amplitude_v`, `potential_span_v`, `field_energy_j_m3`）と最終位相空間 `final_ion_vdf_s_m4(y, v)` を返す |

---

<a id="補助関数とコマンドライン"></a>

## Part 7：補助関数とコマンドライン

### イオン流体補助関数

- `ion_density_ratio(potential_v, entry_energy_ev, pressure_energy_ev=0.0)`：密度比 $`n_i / n_{i\infty}`$（スカラーまたは配列対応）
- `ion_critical_potential(entry_energy_ev, pressure_energy_ev=0.0)`：臨界電位 $`\phi_{\mathrm{crit}}`$ [V]

Fortran と同じ物理式を評価し、定義域外では `ValueError` を送出します。

### コマンドライン（`python -m sheath_model`）

`ZhaoParams` の $`J_z = 0`$ 解を端末に表示する簡易 CLI です。

```bash
python -m sheath_model --branch A --alpha 60 --electron-drift-mode zero --ion-drift-mode normal --zmax-hat 120
```

| オプション | 選択肢・型 | 既定値 |
| --- | --- | --- |
| `--branch` | `A`, `B`, `C`, `auto` | `auto` |
| `--alpha` | float（太陽高度 [deg]） | `60.0` |
| `--zmax-hat` | float（無次元高さ上限） | `80.0` |
| `--electron-drift-mode` | `full`, `normal`, `zero` | **`full`** |
| `--ion-drift-mode` | `full`, `normal` | **`full`** |
| `--electron-distribution` | `orbit`, `separable` | `orbit` |

> [!WARNING]
> CLI のドリフトモードの既定値は **`full`** であり、`ZhaoParams` の既定値（`normal`）とも異なります。正ドリフトの Type A / C は棄却されるため（[物理モデル](model/zhao/upstream-band.md#ドリフトのある-ac-と上流の帯)）、通常は `--electron-drift-mode zero` を明示してください。
