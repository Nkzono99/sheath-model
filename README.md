# sheath-model

電子を放出する平面境界（天体表面や粒子シミュレータの上端面）の上に形成される、**定常プラズマシース**を解くための Fortran ライブラリおよび Python パッケージです。

境界の電位 $`\phi_H`$、電場 $`E_H`$、粒子流束、正味電流、および高さ方向の電位・電場・密度プロファイルを計算します。既定の定常接続モデルは、日照面の上の 1 次元シースを、面の上を横切る太陽風の流れを通して遠方の風へつなぎます。

## できること・モデルの選び方

`sheath-model` には、上流の扱いに応じた **3 つのモデル族** と、粒子シミュレータとの結合があります。

| 用途 | モデルと境界条件 | 得られるもの | 対応言語 | 詳細 |
| --- | --- | --- | --- | --- |
| **月の昼側のシースを太陽風までつなぐ**（既定） | **定常接続モデル**：遠方の太陽風（電流 0 の Maxwell 分布と高マッハのイオン）を固定し、壁から準中性の端までの内層と、磁化された準中性の外側を、日照面の幾何（球の昼側・円板）でつなぐ | Type A / B / C の零電流解、壁・谷・端の電位、端から風までの外側の電位、壁から月半径の程度の高さまでの電位、端の電子分布 | **Fortran**・**Python**：全機能 | [定常接続モデル](docs/model/steady/index.md#steady-connection) |
| **準中性の上流へつなぐ標準シースを解く** | **Zhao モデル**：上流（$`z \to \infty`$）で $`\phi = 0`$、$`E = 0`$ の準中性域を仮定し、背景電子の規格化 $`N_e`$ を未知数として解く | Type A / B / C の平衡解・プロファイル・流束・解マップ。<br>・零電流（$`J_z = 0`$）<br>・境界電場指定（$`E_H`$ 指定）<br>・任意電位での静的評価 | **Fortran**：全機能（bin 放出スペクトル含む）<br>**Python**：$`J_z = 0`$（Maxwell 源・VDF 評価含む） | [物理モデル](docs/model/index.md) |
| **遠方の電子分布を固定して調べる** | **固定入射モデル**：遠方 0 V の電子分布（複数 Maxwell・$`\kappa`$ 分布）の密度をそのまま固定する | 谷底での分岐判定（Type A / B の境界）、上端 0 V の有限箱解、電子が遠方の分布へ入れ替わる準中性の外側領域付きプロファイル（入れ替わり方は滞在時間比例・距離比例・数を保存する置換から選択、Maxwell・bin 放出源、枝の省略可）。<br>・零電流<br>・壁電位指定（壁電流が出力） | **Fortran**：全機能<br>**Python**：零電流 | [固定入射モデル](docs/model/fixed/index.md#fixed-reservoir) |
| **PIC 等の粒子シミュレータと結合する** | **Matching Plane 結合**：計算領域の上端面（$`z = 0`$）を外側のシース（定常接続モデル（既定）、Zhao モデル、固定入射モデル）に接続する | 面の電位・電場・粒子注入／反射条件、流出電子スペクトルからの放出源構築、零電流反復・電場電流の候補選択・checkpoint | **Fortran** | [シミュレータ結合](docs/coupling.md) |

## 計算例（Type A / B / C）

電子放出の強さや入射条件により、Zhao モデルの電位プロファイルは次の 3 種類（**Type A / B / C**）に分かれます。

- **Type A**（非単調）：境界と上流の間に電位の極小（谷）$`\phi_{\min} < \min(\phi_H, 0)`$ を持つ
- **Type B**（単調減少）：正の境界電位 $`\phi_H > 0`$ から上流 0 V へ単調に下がる
- **Type C**（単調増加）：負の境界電位 $`\phi_H < 0`$ から上流 0 V へ単調に上がる

[![Type A は内部に電位の極小を持ち、Type B と C は境界から上流へ単調に変化する。上段が電位、下段が電場。](docs/figures/sheath_profiles.png)](docs/figures/sheath_profiles.pdf)

> 計算条件・CSV データ・解の Type マップは [図と計算例](docs/examples.md) を参照してください。

## クイックスタート

### Python

Python 3.10 以上が必要です（NumPy・SciPy が自動で入ります）。

```bash
python -m pip install -e .
```

既定の定常接続モデルで、太陽風（12 eV、400 km/s）の下の月の昼側を解く例です。半径・横流れ・太陽天頂角は [既定の幾何](docs/model/steady/index.md#steady-defaults) です。

```python
from scipy.constants import elementary_charge
from sheath_model import FixedReservoir, MaxwellianElectrons, MaxwellianEmission, solve_steady_sphere

wind = FixedReservoir((MaxwellianElectrons(density_m3=20e6, temperature_ev=12.0, drift_mps=400e3),),
                      ion_density_m3=20e6, ion_speed_mps=400e3, ion_temperature_ev=10.0)
emission = MaxwellianEmission(flux_m2_s=36e-6 / elementary_charge, temperature_ev=2.2)
layer = solve_steady_sphere(wind, emission).layer
print(f"wall {layer.wall_potential_v:.3f} V, valley {layer.minimum_potential_v:.3f} V, edge {layer.edge_potential_v:.3f} V")
# -> wall 3.787 V, valley -4.511 V, edge -4.005 V
```

Zhao モデルで上の図の Type A（太陽高度 60°、無ドリフト）を解く例です（[examples/fixed_entry.py](examples/fixed_entry.py) も同じモデルの例です）。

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
fpm run --example steady_sphere      # 定常接続モデル（上の Python 例と同じ条件）
fpm run --example steady_cold_wind   # 冷たい風の Type B と、端から風までの外側の電位
fpm run --example fixed_entry        # Zhao モデル
```

自分の Fortran プロジェクトから使う場合は、`fpm.toml` に依存を追加して `use sheath_model` で呼び出します。

```toml
[dependencies]
sheath-model = { git = "https://github.com/Nkzono99/sheath-model.git", tag = "v0.6.0" }
```

> [!TIP]
> Zhao モデルの太陽高度入力（`zhao_equilibrium_input` / `ZhaoParams`）の既定は内向き電子ドリフトあり（`normal`）です。厳密な半無限境界では正ドリフトの Type A / C は物理条件で棄却されるため、無ドリフトで解く場合は `electron_drift_mode = 'zero'` を指定してください。詳しくは [導入と最初の計算](docs/getting-started.md#最初に知っておくべき注意点) を参照してください。

## ドキュメント一覧

目的に応じて以下のドキュメントを参照してください。

| 知りたいこと | ドキュメント |
| --- | --- |
| 環境構築、最初の計算、プロジェクトへの組み込み方 | [導入と最初の計算](docs/getting-started.md) |
| 単位、座標・符号の規約、エラー処理、解の保証範囲 | [共通の規約](docs/conventions.md) |
| 物理仮定、基礎方程式、Type A/B/C、定常接続モデル・Zhao モデル・固定入射モデル、適用範囲 | [物理モデル](docs/model/index.md) |
| 仮定が結果に効く箇所、Zhao モデルと固定入射モデルの関係、上空の閉じ方への依存、現実の環境への読み方 | [仮定と解釈](docs/interpretation.md) |
| Fortran の全型・手続き・オプションの詳細仕様 | [Fortran API リファレンス](docs/fortran-api.md) |
| Python の全クラス・関数・CLI の詳細仕様 | [Python API リファレンス](docs/python-api.md) |
| 粒子シミュレータ（matching plane）との結合手順と責務 | [粒子シミュレータとの結合](docs/coupling.md) |
| 規格化、非線形探索、解マップ・continuation、検証内容 | [数値解法と検証](docs/numerics.md) |
| 模式図、物理モデルの頁の図、Type マップと型マップの読み方、図の再生成手順、実行例一覧 | [図と計算例](docs/examples.md) |

## ライセンス

Python 実装と新規の公開窓口は [MIT](LICENSE)、BEACH 由来の数値実装は [Apache-2.0](LICENSES/Apache-2.0.txt) です。
出典と改変の概要は [NOTICE](NOTICE) を参照してください。
