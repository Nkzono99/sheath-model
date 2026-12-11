# 壁電位を指定した解（Fortran）

<a id="fixed-reservoir-at-wall"></a>

固定入射モデルの標準の解は、壁の零電流から壁電位を決めます。ここでは逆に **壁電位** $`W`$ **を与え、壁を流れる電流** $`J`$ **と壁の電場を出力にする** 解を説明します。[有限箱](finite-column.md) と [外側領域付きモデル](presheath.md#presheath) の両方にあり、Fortran だけが提供します（`solve_finite_column_at_wall`、`solve_presheath_at_wall`）。粒子シミュレータとの結合で、面の電位・電場・電流を同時に合わせる候補を選ぶときに使います（[方式 B](../../coupling.md#combined-matching)）。

## 零電流の解との関係

どの枝でも、壁の零電流は独立な 1 本の式です。$`W`$ を与えてこの式を外すと、残りの式で解が決まり、壁電流 $`J`$ と壁の電場が結果になります。$`W`$ を零電流の根に置くと零電流解に一致し、$`J`$ は $`W`$ の前後で符号を変えます。

![壁電位を指定した外側領域付きモデルの A 解。左は壁電流で、指定した壁電位とともにほぼ直線的に増え、+1.130 V で 0 を横切る。中央は壁の電場で、1.585 V/m から 1.631 V/m へわずかに増える。右は谷と準中性域の端の電位で、どちらも壁電位とともに上がる。](../../figures/model_outer_wall_scan.png)

> 月面の既定の入力（太陽高度 60°、電子の法線ドリフト ＝ イオンの法線速度）の `A` を、壁電位 0.1〜2.5 V で解いたものです（Fortran の例 `presheath_wall_scan`。再生成は [図と計算例](../../examples.md#モデルの頁の図)）。零電流の解は $`W = +1.1296`$ V で、その前後で $`J`$ の符号が変わります。$`J`$ の傾きは 1 V あたり 0.081 µA/m²（イオン電流 0.565 µA/m² の 14%）です。壁の電場は 1.585 V/m から 1.631 V/m まで 3% しか変わりません。

$`W`$ を上げると、準中性域の端の条件を満たす谷は浅くなり（−3.61 V から −1.64 V）、谷を越えて壁に届く遠方の電子が増えます。壁と谷の間の障壁 $`W - \phi_m`$ は 3.71 V から 4.14 V へ高くなり、谷を越えて抜ける放出電子は減ります。どちらも壁へ向かう電子の正味の流束を増やすので、$`J`$ は $`W`$ とともに増えます。

## 電流の符号

$`J`$ は $`+z`$ 向き（壁から上流向き）の通常電流で、壁へ向かう電子が正です。Zhao モデルの `net_current_a_m2` と同じ符号で、結果の `current_residual_a_m2` に入ります。零電流の解ではこの成分が残差（ほぼ 0）になり、壁電位を指定した解では出力になります。

## 解く式

| 閉じ方・枝 | $`W`$ を与えたときに解く式 |
| --- | --- |
| 有限箱 `B`（$`W > 0`$） | 障壁 $`W`$ の単調解で、Poisson 一次積分の長さを $`H`$ に合わせる（上端電場が未知数） |
| 有限箱 `C`（$`W < 0`$） | 深さ $`-W`$ の単調解で、全放出が脱出する。長さを $`H`$ に合わせる |
| 有限箱 `A` | 障壁 $`W + \psi`$（$`\psi`$ は谷の深さ）。長さが $`H`$ に一致する $`\psi`$ を、谷が電子過剰である深さの区間で走査してすべて返す |
| 外側領域 `C`（$`W < 0`$） | 深さ $`-W`$ で、以降は零電流解と同じ |
| 外側領域 `A`（谷が 0 V 以下） | 谷の深さを中性・無電場の端の条件で決める |
| 外側領域 `A`（谷が正）、`B_nw`、正則な端の `B_out` | シースと外側を一緒に解く collocation から、電流の式と壁電位の未知数を外す |
| 外側領域 `B_out`（fold 端） | 折り返し領域の collocation の障壁を $`W +`$（谷の深さ）に置き換え、電流の式を外して解く |

枝の定義は [有限箱](finite-column.md) と [外側領域付きモデルの枝](branches.md#presheath-branches) にあります。

## 複数の解

同じ $`W`$ に、複数の枝や、有限箱の `A` の複数の根が共存することがあります。壁電位を指定した解は、見つかった解をすべて候補として配列で返し、選択はしません。

- 有限箱：壁電位の符号に応じた単調解（正なら `B`、負なら `C`）と、谷の深さの走査で見つかった `A` の全根（深さの昇順）。
- 外側領域付き：`branch` を省略すると（`'auto'`）、負の壁電位で `C` と `A`、0 V 以上で `A`、`B_out`、`B_nw` を試します（`B_out` は `A` が見つからないときだけ）。
- 見つからない枝は飛ばします。配列が空のときは、いずれかの枝が数値的に失敗していれば `SHEATH_NUMERICAL_FAILURE`、そうでなければ `SHEATH_NO_PHYSICAL_SOLUTION` です。
- 有限箱の `A` は谷の深さを有限個の点で走査するので、格子より狭い深さの窓にある根や、分解できないほど近い 2 根は見落とすことがあります。

## 数を保存する置換では解かない

`presheath_replacement = 'conserving'` では、`solve_presheath_at_wall` は解かずに `SHEATH_INVALID_ARGUMENT` を返します。数を保存する置換は外側領域のどこでも電流を端の値に保つので、壁電流が 0 でない解は、その電流を遠方まで運びます。これは、電流を持たない遠方の分布（数を保存する置換が入力に要求する条件）とつながりません（[数を保存する置換](replacement.md#数を保存する置換)）。

## 呼び出し

```fortran
type(fixed_reservoir_solver) :: solver
type(fixed_reservoir_input) :: input
type(presheath_result), allocatable :: solutions(:)
integer(i32) :: status
character(len=512) :: message

call solver%solve_presheath_at_wall(input, 1.5_dp, solutions, status, message, branch='A')
! solutions(1)%current_residual_a_m2 : wall current [A/m^2]
! solutions(1)%wall_field_v_m        : wall field [V/m]
```

上の図を作る完全な例は `example/presheath_wall_scan.f90` にあります。引数と結果型の成分は [Fortran API](../../fortran-api.md#fixed-reservoir-solver) を参照してください。

## 関連する頁

- 零電流の解の方程式と未知数 → [外側領域付きモデル](presheath.md#presheath)、[有限箱](finite-column.md)
- 面の電位・電場・電流を合わせる候補選択 → [粒子シミュレータとの結合（方式 B）](../../coupling.md#combined-matching)、[固定入射モデルでの結合](../../coupling.md#fixed-combined)
