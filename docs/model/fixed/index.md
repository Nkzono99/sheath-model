# 固定入射モデル（遠方の電子分布を固定するモデル）

<a id="fixed-reservoir"></a>

Zhao モデルのように $`N_e`$ を調整するのではなく、**0 V の遠方リザーバーにおける全速度域の電子分布と密度をそのまま固定して与えるモデル** です。Fortran と Python で同じ物理を実装しています（API は [Fortran API](../../fortran-api.md#fixed-reservoir) / [Python API](../../python-api.md#fixed-reservoir)）。

- **背景電子**：法線方向のドリフト Maxwell 分布の和、または中心静止の $`\kappa`$ 分布（有限流束のため $`\kappa > 1`$）。
- **イオン**：Zhao モデルと同じ超音速流体。
- **放出電子**：正の外向き流束を持つ半 Maxwell 源または bin 源。bin 源は連続なスペクトルに再構成して使います（[3.2 節](binned-emission.md#fixed-binned-emission)）。Python の局所判定（`classify_branch`, `turning_field_difference`）は任意の `EmissionSpectrum` も受け付けます。
- **上空の扱い**：上端 0 V の有限箱か、準中性の外側領域です。外側領域では、無衝突の運動論に、電子を遠方の分布へ入れ替える緩和項を加えます。入れ替え方は、滞在時間に比例させる（既定）、距離に比例させる、各高さで電子の数を保存するように決める、の 3 つの置換則から選べます（[3.3 節](presheath.md#presheath-replacement)）。シースは常に無衝突です。
- **閉じ方**：壁で零電流を課して壁電位を決めるのが標準です。Fortran では逆に壁電位を与えて壁電流を出力にすることもできます（[3.4 節](at-wall.md#fixed-reservoir-at-wall)）。

<a id="有限箱と外側領域"></a>

## 有限箱と外側領域付きモデル

![固定入射モデルの電位の模式図。左は 0 V の上端を置いた有限箱、中央は無衝突シース内に谷のある A、右は準中性の外側領域に谷のある B_out。](../../figures/fixed_reservoir_schematic.png)

> 縦軸は電位、横方向は壁から上流への位置です。青い背景が準中性の外側領域（端が $`\tau = 0`$）を表します。中央の `A` では、外側の電位が 0 V を少し越えてから戻ります（既定の、滞在時間に比例する置換による）。距離と電位差は模式的で、計算した解は [枝の図](branches.md#presheath-branches) にあります。
