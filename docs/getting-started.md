# 導入と最初の計算

このページでは、Fortran ライブラリおよび Python パッケージの導入手順、最初の計算の動かし方、そして使い始めにつまずきやすい注意点を説明します。

- 単位・座標・符号・エラー処理の基本は [共通の規約](conventions.md) を参照してください。
- 全 API の仕様は [Fortran API](fortran-api.md) / [Python API](python-api.md) にまとめています。

---

## Fortran で始める

### 必要環境

- Fortran 2008（`submodule` を含む）に対応したコンパイラ（GNU Fortran など）
- [fpm](https://fpm.fortran-lang.org/)（Fortran Package Manager）
- 外部ライブラリへの依存はありません。

### 最初の計算を実行する

リポジトリ直下で、既定の [横流れモデル](model/steady/index.md#steady-connection) の実行例 `steady_sphere` を動かします。

```bash
fpm run --example steady_sphere
```

遠方の太陽風（電子 12 eV・400 km/s、イオン 10 eV、20 cm⁻³）の下で 36 µA/m² の光電子（2.2 eV）を放出する月の昼側を、既定の幾何（月の半径、横流れ 330.9 km/s、太陽天頂角 45°）で解き、次の出力を得ます。

```text
wall    3.787 V, valley   -4.511 V at   9.55 m, edge   -4.005 V
potential [V] at 0 m, valley, 100 m, 100 km, 10^4 km:    3.787   -4.511   -4.004   -3.950   -0.433
```

壁は正で、9.55 m の高さに電位の谷（Type A）があり、その上の準中性の端は約 −4 V です。高さ 100 km でも端の電位に近く、月半径の程度の高さ（10⁴ km で −0.43 V）にかけて遠方の 0 V へ戻ります。ソースコードは [example/steady_sphere.f90](../example/steady_sphere.f90)、呼び出しの詳細は [Fortran API 第 9 節](fortran-api.md#steady-connection) です。

球の解は、既定では内層（壁から準中性の端まで）も外側も、線形の端の条件（外側の応答を風のまわりで線形化したもの）で解きます。内層だけを解く `solve_crossflow_layer` は、既定では端に入る電子を未擾乱の風までたどる非線形の条件を使い、同じ入力で壁 3.912 V、谷 −4.324 V、端 −3.603 V を返します（[端の条件](model/steady/inner-layer.md#steady-edge-condition)。実行例 `steady_wall_scan` の最初の行）。球と円板も `exterior = 'nonlinear'` を指定すると、この内層と、それに続く非線形の外側（高さ ÷ 経過時間だけで決まる電位）で解きます。風が冷たく、壁が最高電位になる条件（Type B）はこちらでだけ解けます（実行例 `steady_cold_wind`、[非線形の外側](model/steady/exterior.md#steady-nonlinear-exterior)）。[粒子シミュレータとの結合](coupling.md#steady-coupling) の既定の外部解もこの内層です。

#### Zhao モデルの計算

付属の実行例 `fixed_entry` は [Zhao モデル](model/zhao/index.md) を解きます。

```bash
fpm run --example fixed_entry
```

温かいイオン（$`T_i = 12`$ eV、圧力係数 3）と固定した入口速度の条件で、零電流（$`J_z = 0`$）の Type A を解き、次のような出力を得ます。

```text
Surface potential [V]:     3.84015185
Minimum potential [V]:    -0.33170306
Surface field [V/m]:   1.623755E+00
Inward ion flux [m^-2 s^-1]:   3.526109E+12
```

ソースコードは [example/fixed_entry.f90](../example/fixed_entry.f90) にあります。基本的な呼び出しの流れは次の 3 ステップです。

1. **物理入力を作る**（例：`zhao_equilibrium_input` または `fixed_entry_equilibrium_input`）
2. **`sheath_solver` の求解メソッドを呼ぶ**（例：`solver%solve_equilibrium`）
3. **`status == SHEATH_OK` を確認してから結果を読む**

最小限のコード例（太陽高度 60°・無ドリフトの Type A）は次のとおりです。

```fortran
program quickstart
  use sheath_model
  implicit none
  type(sheath_solver) :: solver
  type(zhao_equilibrium_input) :: input
  type(sheath_equilibrium_result) :: res
  integer(i32) :: status
  character(len=256) :: message

  input%sun_elevation_deg = 60.0_dp
  input%electron_drift_mode = 'zero'
  input%branch = 'A'

  call solver%solve_equilibrium(input, res, status, message)
  if (status /= SHEATH_OK) then
    print '(a)', trim(message)
    stop 1
  end if

  print '(a,f8.3,a)', 'Surface potential: ', res%surface_potential_v, ' V'
  print '(a,f8.3,a)', 'Minimum potential: ', res%minimum_potential_v, ' V'
end program quickstart
```

高さ方向の電位・電場・電荷密度プロファイルを CSV 出力する例は [example/equilibrium_profile.f90](../example/equilibrium_profile.f90)（`fpm run --example equilibrium_profile`）にあります。

### 自分の Fortran プロジェクトに追加する

利用側のコードでは `use sheath_model` を使います。

#### fpm プロジェクトの場合

`fpm.toml` でリリースタグ（`tag`）またはコミット（`rev`）を指定します。

```toml
[dependencies]
sheath-model = { git = "https://github.com/Nkzono99/sheath-model.git", tag = "v0.11.0" }
```

> [!NOTE]
> リリース後に追加された機能を使うには、その機能を含むコミットを `rev = "..."` で指定します。

ローカルに配置したリポジトリを参照する場合は `path` を使います。

```toml
[dependencies]
sheath-model = { path = "../sheath-model" }
```

#### Make / CMake からリンクする場合

利用側と同じコンパイラ・同じバージョンで、静的ライブラリと `.mod` ファイルをインストールしてからリンクします（以下は GNU Fortran の例です）。

```bash
fpm install --profile release --compiler gfortran --prefix /path/to/sheath-model-install
gfortran -I/path/to/sheath-model-install/include -c host.f90
gfortran host.o /path/to/sheath-model-install/lib/libsheath-model.a -o host
```

---

## Python で始める

### 必要環境とインストール

- Python 3.10 以上
- 依存パッケージ（NumPy・SciPy）はインストール時に自動で入ります。
- ソースからのインストールには `submodule` を扱える Fortran 2008 コンパイラが必要です。既定は `gfortran` で、環境変数 `FC` で指定できます。pip のビルド環境に fpm 0.12 以上が自動で入ります。

リポジトリ直下でインストールします。

```bash
python -m pip install -e .
```

ソースを更新したら同じコマンドで Fortran 共有ライブラリを作り直し、実行中の Python を再起動してください。放出スペクトルの一括求解や磁力線移流を使うときは、Python と共有ライブラリの版を揃えてください。

Python パッケージは、4 つのモデルと補助計算に共通の Fortran 共有ライブラリを使います。ソースからインストールすると、fpm が Fortran の数値計算部分をビルドし、インストーラが Python から呼ぶための手続きと一緒に共有ライブラリにまとめます。ビルド済みのホイールを使う場合は、Python の版と実行環境に合うものを選び、コンパイラのランタイムライブラリを利用できるようにします。

> [!IMPORTANT]
> 編集可能なインストールでも、`src/` や `bindings/` の Fortran コードを変更したときは、上のインストールコマンドを再実行してください。すでにライブラリを読み込んだ Python プロセスやノートブックのカーネルは、再起動すると新しい版を読み込みます。共有ライブラリを読み込めないときは、最初にそれを使う入力の作成時や求解時に `ImportError` が発生します。

<a id="crossflow-openmp"></a>

GNU Fortran で日変化・磁力線移流・横流れ・希薄波の計算を並列化するには、Fortran では `fpm build --profile release --flag "-fopenmp"` を使い、Python ではインストール時に OpenMP を有効にします。既定のビルドは逐次実行です。次は 8 コアを使える環境での例です。

```bash
FFLAGS="-O3 -fopenmp" python -m pip install -e .
export OMP_NUM_THREADS=8
```

割り当てられたコア数に合わせてスレッド数を選んでください。

- `solve_diurnal_cycle` は太陽高度が完全に一致する時刻で解を共有し、入力順に返します。通常は異なる高度を並列に解きます。分布も求め、日照のある高度が 1 種類だけなら、その高度での外側の計算にスレッドを使います。
- [磁力線移流](model/field-line.md)の `solve_field_line_contacts` と `prepare_field_line` は異なる交点を並列に解きます。単点求解では 2 つの速度積分次数を並列に計算できます。履歴作成後の断面は逐次計算です。
- `solve_crossflow_exterior` は 1 件の外側の軌道を高度ごとに、`solve_crossflow_exteriors` は複数件を条件ごとに並列に解きます。
- 希薄波のシース全体の分布を求めるときは、高さを電位区間ごとに並列に積分し、壁から順に足し合わせます。

図の描画スクリプト（`examples/plot_*.py`）を使う場合は、`plot` オプション付きで Matplotlib も導入します。

```bash
python -m pip install -e '.[plot]'
```

### 最小限のコード例

Fortran の `steady_sphere` と同じ条件を横流れモデルで解く例です（結果も同じです）。

```python
from scipy.constants import elementary_charge
from sheath_model import FixedReservoir, MaxwellianElectrons, MaxwellianEmission, solve_crossflow_sphere

wind = FixedReservoir(
    (MaxwellianElectrons(density_m3=20e6, temperature_ev=12.0, drift_mps=400e3),),
    ion_density_m3=20e6,
    ion_speed_mps=400e3,
    ion_temperature_ev=10.0,
)
emission = MaxwellianEmission(flux_m2_s=36e-6 / elementary_charge, temperature_ev=2.2)
sheath = solve_crossflow_sphere(wind, emission)     # 半径・横流れ・太陽天頂角は既定
layer = sheath.layer
print(f"wall {layer.wall_potential_v:.3f} V, valley {layer.minimum_potential_v:.3f} V, edge {layer.edge_potential_v:.3f} V")
print(sheath.profile_at([0.0, 100.0, 1e5, 1e7]).potential_v)
```

- 遠方の風は電子が Maxwell 分布の和で、中性かつ電流 0（電子のドリフトの流束がイオンの流束に等しい）である必要があります。
- 放出の流束は表面の実面積あたりで、太陽天頂角による減衰を含めて与えます。`solar_cosine`（既定 cos 45°）は外側の幾何だけを変えます（[既定の幾何](model/steady/index.md#steady-defaults)）。
- 内層だけを解くには `solve_crossflow_layer(wind, emission)` を使います。端の条件は引数 `exterior` で選び、既定の `"nonlinear"` では壁 3.912 V、谷 −4.324 V、端 −3.603 V、`sheath.layer` と同じ `"linear"` では壁 3.787 V、谷 −4.511 V、端 −4.005 V です。
- 返る量と関数の一覧は [Python API Part 1](python-api.md#steady-connection) です。

#### Zhao モデルの計算

[examples/fixed_entry.py](../examples/fixed_entry.py) は Fortran の `fixed_entry` と同じ条件を Zhao モデルで解きます（表面電位 `3.84015185 V`、極小電位 `-0.33170306 V`）。

```bash
python examples/fixed_entry.py
```

太陽高度入力（`ZhaoParams`）でプロファイルと表面での粒子流束を計算する例です。

```python
from sheath_model import ZhaoParams, SheathSolver

params = ZhaoParams(sun_elevation_deg=60.0, electron_drift_mode="zero")
solver = SheathSolver()
profile = solver.solve_profile(params, branch="A")

eq = profile.equilibrium
fluxes = profile.fluxes(0.0)
print(f"phi_H   = {eq.surface_potential_v:.4f} V")
print(f"phi_min = {eq.minimum_potential_v:.4f} V (at z = {profile.turning_height_m:.2f} m)")
print(f"E_H     = {profile.electric_field_v_m[0]:.4f} V/m")
print(f"J_net   = {fluxes['J_net_Apm2']:.3e} A/m^2")
```

- 入口速度や放出源を直接指定したい場合は [`FixedEntryParams`](python-api.md#fixedentryparams) を使います。
- 遠方の電子分布を固定したい場合は [遠方固定モデルの計算例](python-api.md#fixed-reservoir) を参照してください（Fortran 版は [`fixed_reservoir_solver`](fortran-api.md#fixed-reservoir)）。
- コマンドラインから手軽に試すこともできます：

  ```bash
  python -m sheath_model --branch A --alpha 60 --electron-drift-mode zero --ion-drift-mode normal
  ```

---

<a id="最初に知っておくべき注意点"></a>

## 最初に知っておくべき注意点

> [!IMPORTANT]
> **背景電子のドリフトと Type A / C の棄却**
>
> `zhao_equilibrium_input`（Fortran）および `ZhaoParams`（Python）の既定値は `electron_drift_mode = 'normal'`（正の内向きドリフト $`u > 0`$）です。
>
> しかし、厳密な半無限境界（$`\phi = 0`$、$`E = 0`$）のもとでは、正ドリフトを持つ背景電子と完全反射を組み合わせた **Type A と Type C は上流近傍で** $`E^2 < 0`$ **となるため、既定設定では物理条件により棄却されます**（`branch = 'auto'` では Type B が返り、`branch = 'A'` や `'C'` を明示するとエラーになります）。
>
> 用途に応じて次のどちらかを選択してください。
> - **無ドリフトの背景電子として解く**（標準的な比較や代表プロファイル）：`electron_drift_mode = 'zero'`（`plasma_input` / `FixedEntryParams` では既定でドリフト 0）を指定します。
> - **正ドリフトを保ったまま A / C を解く**：上流の負 $`E^2`$ 帯の許容条件（`upstream_band_tolerance` または `upstream_field_floor_v_m`）を設定します。物理的な意味は [ドリフトのある A/C と上流の帯](model/zhao/upstream-band.md#ドリフトのある-ac-と上流の帯) を参照してください。

---

## テストを実行する

導入後や変更後に、Fortran・Python のテストスイートを実行して動作を確認できます。

```bash
fpm test
python -m unittest discover -s tests -v
```

テストで検証している項目とコンパイラ別の確認記録は [数値解法と検証](numerics.md#検証) にあります。

## 次に読むドキュメント

- 単位・座標・符号・エラー処理を確認する → [共通の規約](conventions.md)
- 物理仮定と方程式を理解する → [物理モデル](model/index.md)
- 実行可能なサンプルコードを探す → [実行例の一覧](examples.md#実行例の一覧)
