# sheath-model

天体表面や粒子シミュレータの上端面に形成される **プラズマシース** を解く Fortran ライブラリと Python パッケージです。

境界の電位 $`\phi_H`$、電場 $`E_H`$、粒子流束、正味電流、および高さ方向の電位・電場・密度プロファイルを計算します。既定の横流れモデルは、日照面の上の 1 次元シースを、面の上を横切る太陽風の流れを通して遠方の風へつなぎます。太陽が低い面と夜側の面は、希薄波モデルが扱います。

## できること・モデルの選び方

上流の扱いに応じて横流れ、希薄波、Zhao、遠方固定の 4 つのモデルを選べます。昼夜の計算では、局所のモデルを切り替える方法と、円を横切る磁力線を追う試験モデルを用意しています。

| 用途 | モデルと境界条件 | 得られるもの | 対応言語 | 詳細 |
| --- | --- | --- | --- | --- |
| **月の昼側のシースを太陽風までつなぐ**（既定） | **横流れモデル**：遠方の太陽風（電流 0 の Maxwell 分布と高マッハのイオン）を固定し、壁から準中性の端までの内層と、磁化された準中性の外側を、日照面の幾何（球の昼側・円板）でつなぐ | 半 Maxwell 源または法線エネルギーの bin 源（二次電子放出も指定可）による Type A / B / C の零電流解、壁・谷・端の電位、端から風までの外側の電位、壁から月半径の程度の高さまでの電位、端の電子分布 | **Fortran**・**Python**：全機能 | [横流れモデル](docs/model/steady/index.md#steady-connection) |
| **太陽が低い面・夜側の面の電位を求める** | **希薄波モデル**：イオンの法線速さが音速より遅い、または負の面。負に帯電した壁がイオンを吸い込んでできる希薄波で、未擾乱のプラズマとシースをつなぐ | 壁電位、シースの端の電位・密度、壁に届くイオンの流束、希薄波とシースの電位。<br>・零電流（浮いた壁）<br>・壁電位指定（壁電流が出力）<br>・Maxwell・κ 電子、二次電子、半 Maxwell 源・bin 源での空間電荷制限解（Type A） | **Fortran**・**Python**：全機能 | [希薄波モデル](docs/model/rarefaction/index.md#rarefaction-model) |
| **地方太陽時に沿って昼夜を解く** | 法線マッハ数と光電子の有無で横流れ・希薄波を選択（重なり帯での比較と `estimate` 補間、両側の二次電子・κ・冷イオン加速の対称化設定付き） | 各時刻の浮遊解、両モデルの比較と補間境界量、壁からの分布と外側の自己相似解 | **Fortran**・**Python** | [昼夜の切り替え](docs/model/diurnal.md) |
| **昼側から夜側、後流まで同じ磁力線を追う** | **磁力線移流と後流（試験モデル）**。風に垂直な磁場と円形断面を仮定し、移動する交点でのシース（全周有限デバイ閉包 `poisson` 対応）、後流の運動論的移流、対向イオンビーム分散と 1D Vlasov ズームインを計算 | 交点の内層と輸送モード断面（面の反射・二次電子・影・磁気ミラーも指定可）、運動論的磁力線断面、後流での電子到達閉包と冷イオンシート発展、対向流の不安定モードと非線形飽和 | **Fortran**・**Python** | [磁力線移流](docs/model/field-line.md) · [面が電子を返すとき](docs/model/surface.md) · [後流](docs/model/wake.md) |
| **準中性の上流へつなぐ標準シースを解く** | **Zhao モデル**：上流（$`z \to \infty`$）で $`\phi = 0`$、$`E = 0`$ の準中性域を仮定し、背景電子の規格化 $`N_e`$ を未知数として解く | Type A / B / C の平衡解・プロファイル・流束・解マップ。<br>・零電流（$`J_z = 0`$）<br>・境界電場指定（$`E_H`$ 指定）<br>・任意電位での静的評価 | **Fortran**：全機能（bin 放出スペクトル含む）<br>**Python**：$`J_z = 0`$（Maxwell 源・VDF 評価含む） | [物理モデル](docs/model/index.md) |
| **遠方の電子分布を固定して調べる** | **遠方固定モデル**：遠方 0 V の電子分布（複数 Maxwell・$`\kappa`$ 分布）の密度をそのまま固定する | 谷底での分岐判定（Type A / B の境界）、上端 0 V の有限箱解、電子が遠方の分布へ入れ替わる準中性の外側領域付きプロファイル（入れ替わり方は滞在時間比例・距離比例・数を保存する置換から選択、Maxwell・bin 放出源、枝の省略可）。<br>・零電流<br>・壁電位指定（壁電流が出力） | **Fortran**：全機能<br>**Python**：零電流 | [遠方固定モデル](docs/model/fixed/index.md#fixed-reservoir) |
| **PIC 等の粒子シミュレータと結合する** | **Matching Plane 結合**：計算領域の上端面（$`z = 0`$）を外側のシース（横流れモデル（既定）、希薄波モデル、Zhao モデル、遠方固定モデル）に接続する | 面の電位・電場・粒子注入／反射条件、流出電子スペクトルからの放出源構築、零電流反復・電場電流の候補選択・checkpoint | **Fortran** | [シミュレータ結合](docs/coupling.md) |

## 横流れモデルの構成と計算例

既定の横流れモデルは、尺度の違う 2 つの領域をつなぎます。壁から準中性の端までの **内層**（Debye 長の程度。下の例では約 10 m）は Poisson 方程式で解き、端から遠方の風までの **外側**（天体の半径の程度）は、磁力線に沿って動く電子と、面の上を横切る太陽風の流れで決めます。

![横流れモデルの模式図。左は横流れと磁力線の面で、日照面の風上の端から扇形に広がる外側と、日照面のすぐ上の薄い内層。右は磁力線に沿った電位で、壁から谷へ下がり、端の電位に乗ってから遠方の風の 0 V へ戻る。](docs/figures/steady_connection_schematic.png)

内層の電位の形は、風の電子温度と放出の強さで次の 3 種類（**Type A / B / C**）に分かれます。

- **Type A**：内層の中に電位の極小（谷）がある。谷を越えられない放出電子は壁へ戻る
- **Type B**：壁が最高で、端へ向けて単調に下がる。風の電子が冷たいときの形
- **Type C**：壁が最低で、端へ向けて単調に上がる。放出が弱いときの形

![横流れモデルの内層の 3 つの形。上段は電位で、Type A は壁から谷へ下がって端の電位へ戻り、Type B は壁が最高で端へ下がり、Type C は壁が最低で端へ上がる。下段は電子とイオンの密度で、壁の近くで電子とイオンの密度が違い、端で等しくなる。](docs/figures/steady_layer_types.png)

> 太陽風 20 cm⁻³・400 km/s と 2.2 eV の放出での内層の解で、上段が電位（遠方の風が 0 V）、下段が遠方の風の密度で割った密度です。Type A と C は風の電子 12 eV（線形の端の条件）、Type B は 3 eV（非線形の端の条件）で解いています。端の電位は、この先、月半径の程度の高さをかけて 0 V へ戻ります（[横流れモデル](docs/model/steady/index.md#steady-connection)）。条件ごとの形は [型マップ](docs/examples.md#steady-maps)、Zhao モデルと遠方固定モデルの図は [図と計算例](docs/examples.md) にあります。

## クイックスタート

### Python

横流れ・希薄波・Zhao・遠方固定の各モデルと、時間発展・磁場・軌道などの補助計算は、Python から共通の Fortran 共有ライブラリを呼び出します。入力条件を Python で指定し、結果を NumPy 配列で取り出せます。

Python 3.10 以上を使います。ソースからのインストールには Fortran 2008 コンパイラ（既定は gfortran）が必要です。pip がビルド用の fpm と実行用の NumPy・SciPy を導入します。

```bash
python -m pip install -e .
```

放出スペクトルがある場合は、法線エネルギーの境界と bin ごとの外向きの数流束を [BinnedEmission](docs/python-api.md#steady-spectrum) に渡せます。非線形の外側、球・円板の解に同じ入力を使えます。複数の風や放出源をまとめて解く `solve_crossflow_exteriors` と、入射・放出を固定して球や円板の幾何を変える `reproject` は、[横流れの Python API](docs/python-api.md#steady-connection) を参照してください。[OpenMP の使い方](docs/getting-started.md#crossflow-openmp) も掲載しています。

既定の横流れモデルで、太陽風（12 eV、400 km/s）の下の月の昼側を解く例です。半径・横流れ・太陽天頂角は [既定の幾何](docs/model/steady/index.md#steady-defaults) です。

```python
from scipy.constants import elementary_charge
from sheath_model import FixedReservoir, MaxwellianElectrons, MaxwellianEmission, solve_crossflow_sphere

wind = FixedReservoir((MaxwellianElectrons(density_m3=20e6, temperature_ev=12.0, drift_mps=400e3),),
                      ion_density_m3=20e6, ion_speed_mps=400e3, ion_temperature_ev=10.0)
emission = MaxwellianEmission(flux_m2_s=36e-6 / elementary_charge, temperature_ev=2.2)
layer = solve_crossflow_sphere(wind, emission).layer
print(f"wall {layer.wall_potential_v:.3f} V, valley {layer.minimum_potential_v:.3f} V, edge {layer.edge_potential_v:.3f} V")
# -> wall 3.787 V, valley -4.511 V, edge -4.005 V
```

希薄波モデルで、明暗境界の面（イオンの法線速さ 0、放出なし）を解く例です。夜側では `ion_speed_mps` を負にします。高エネルギーの電子や壁から出る二次電子を含める場合は、[夜側の計算例](docs/model/rarefaction/night.md)を参照してください。

```python
from sheath_model import MaxwellianElectrons, RarefactionWind, solve_rarefaction_sheath

wind = RarefactionWind((MaxwellianElectrons(density_m3=8.7e6, temperature_ev=12.0),), ion_speed_mps=0.0)
sheath = solve_rarefaction_sheath(wind)
print(f"wall {sheath.wall_potential_v:.2f} V, edge {sheath.edge_potential_v:.2f} V")
# -> wall -46.13 V, edge -11.91 V
```

昼夜を通して求める場合は、[地方太陽時を指定する例](docs/python-api.md#diurnal)の `solve_diurnal_cycle` を使います。各時刻の解は独立で、[OpenMP を有効にしたビルド](docs/getting-started.md#crossflow-openmp)では異なる太陽高度を並列に解けます。太陽高度を直接指定する場合は `solve_diurnal_sheath` を使います。

円のそばを通る磁力線を追う [磁力線移流の例](examples/field_line.py) では、`solve_field_line_contacts` が各交点の解と成否を返します。`transition="poisson"` で夜側の希薄域まで有限デバイ背景で閉じ、`prepare_field_line` の履歴から外側の断面を求められます。円の背後で両側から流入するイオンビームと電子の運動論は [後流の運動論と対向流](docs/model/wake.md) にまとめています。

> **v0.8.0 での変更**　浮遊電位の計算では、光電子の放出が強いと壁の前に電位の谷ができ、一部の電子が戻る解も返します。従来どおり単調解だけを求めるには、`solve_rarefaction_sheath` に Python では `monotone=True`、Fortran では `monotone=.true.` を指定します。

Zhao モデルで Type A（太陽高度 60°、無ドリフト）を解く例です（[examples/fixed_entry.py](examples/fixed_entry.py) も同じモデルの例です）。

```python
from sheath_model import ZhaoParams, SheathSolver

params = ZhaoParams(sun_elevation_deg=60.0, electron_drift_mode="zero")
profile = SheathSolver().solve_profile(params, branch="A")
eq = profile.equilibrium
print(f"phi_H = {eq.surface_potential_v:.3f} V, phi_min = {eq.minimum_potential_v:.3f} V")
# -> phi_H = 3.840 V, phi_min = -0.332 V
```

### Fortran

Fortran 2008（submodule 対応）コンパイラと [fpm](https://fpm.fortran-lang.org/) が必要です。外部依存はありません。

```bash
fpm run --example steady_sphere      # 横流れモデル（上の Python 例と同じ条件）
fpm run --example steady_cold_wind   # 冷たい風の Type B と、端から風までの外側の電位
fpm run --example rarefaction_wall   # 希薄波モデル（低い太陽、明暗境界、夜側）
fpm run --example diurnal_cycle      # 昼夜を通した浮遊解と高度分布
fpm run --example field_line         # 円と磁力線の交点、後流のイオン密度
fpm run --example fixed_entry        # Zhao モデル
```

自分の Fortran プロジェクトから使う場合は、`fpm.toml` に依存を追加して `use sheath_model` で呼び出します。

```toml
[dependencies]
sheath-model = { git = "https://github.com/Nkzono99/sheath-model.git", tag = "v0.15.0" }
```

> [!TIP]
> Zhao モデルの太陽高度入力（`zhao_equilibrium_input` / `ZhaoParams`）の既定は内向き電子ドリフトあり（`normal`）です。厳密な半無限境界では正ドリフトの Type A / C は物理条件で棄却されるため、無ドリフトで解く場合は `electron_drift_mode = 'zero'` を指定してください。詳しくは [導入と最初の計算](docs/getting-started.md#最初に知っておくべき注意点) を参照してください。

## ドキュメント一覧

目的に応じて以下のドキュメントを参照してください。

| 知りたいこと | ドキュメント |
| --- | --- |
| 環境構築、最初の計算、プロジェクトへの組み込み方 | [導入と最初の計算](docs/getting-started.md) |
| 単位、座標・符号の規約、エラー処理、解の保証範囲 | [共通の規約](docs/conventions.md) |
| 物理仮定、基礎方程式、Type A/B/C、横流れモデル・希薄波モデル・Zhao モデル・遠方固定モデル、適用範囲 | [物理モデル](docs/model/index.md) |
| 仮定が結果に効く箇所、Zhao モデルと遠方固定モデルの関係、上空の閉じ方への依存、現実の環境への読み方 | [仮定と解釈](docs/interpretation.md) |
| Fortran の全型・手続き・オプションの詳細仕様 | [Fortran API リファレンス](docs/fortran-api.md) |
| Python の全クラス・関数・CLI の詳細仕様 | [Python API リファレンス](docs/python-api.md) |
| 粒子シミュレータ（matching plane）との結合手順と責務 | [粒子シミュレータとの結合](docs/coupling.md) |
| 規格化、非線形探索、解マップ・continuation、検証内容 | [数値解法と検証](docs/numerics.md) |
| 模式図、物理モデルの頁の図、Type マップと型マップの読み方、図の再生成手順、実行例一覧 | [図と計算例](docs/examples.md) |

## ライセンス

Python ラッパーと新規の公開窓口は [MIT](LICENSE)、BEACH 由来の数値実装は [Apache-2.0](LICENSES/Apache-2.0.txt) です。
出典と改変の概要は [NOTICE](NOTICE) を参照してください。
