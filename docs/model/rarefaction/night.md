# 夜側の電子と空間電荷制限

[希薄波モデル](index.md)では、夜側へ進むほど、未擾乱の風から見て低い電位まで届く電子が壁の電流を左右します。高エネルギーの尾をもつ κ 分布と、壁が吸収した電子に応じて出す二次電子を指定できます。放出が強いと、壁の前に電位の谷ができて二次電子の一部が戻ります。

![壁とシース端の電位差。κ=4.5 では二次電子が出ると夜側の落差が浅くなり、明暗境界から約 33° で放出数と脱出数が分かれる。](../../figures/rarefaction_night.png)

図では、明暗境界から夜側への角度を $`\theta`$ とし、イオンの壁向きの法線速さを $`-468\sin\theta`$ km/s としました。電子密度は 8.7 cm⁻³、運動温度は 12 eV、イオンは冷たい陽子です。光電子は含めていません。[図を作る例](../../examples.md#rarefaction-figures)は `python examples/plot_model_rarefaction.py --only night` で実行できます。

## 真夜中の計算例

```python
from sheath_model import KappaElectrons, RarefactionSecondaries, RarefactionWind, solve_rarefaction_sheath

wind = RarefactionWind((KappaElectrons(8.7e6, 8.0, 4.5),), ion_speed_mps=-468e3)
s = solve_rarefaction_sheath(wind, secondaries=RarefactionSecondaries(peak_yield=1.2))
print(f"{s.wall_potential_v:.3f} {s.minimum_potential_v:.3f} {s.edge_potential_v:.3f}")
# -488.457 -488.813 -391.437
print(f"{s.secondary_yield:.5f} {s.escaping_flux_m2_s / s.electron_flux_m2_s:.5f}")
# 0.99544 0.88402
```

同じ例を [Fortran](../../../example/rarefaction_wall.f90) と [Python](../../../examples/rarefaction_wall.py) で実行できます。引数は [Fortran API](../../fortran-api.md#rarefaction-model) と [Python API](../../python-api.md#rarefaction-model) にあります。

電位の基準は未擾乱のプラズマです。例では壁はシース端より 97.02 V 低く、谷より 0.356 V 高くなります。入射電子 1 個あたりの放出数は 1 を下回りますが、放出された電子の一部は谷を越えられません。**制限解になるかは、放出数だけでなく、電流がつり合う状態でシースの電場が成り立つかで決まります。**

## 風の電子と壁への入射

κ 成分は密度、コア温度 $`T_c`$ [eV]、$`\kappa>3/2`$ で指定します。運動温度 $`T`$ とエネルギー尺度 $`S`$ の関係は

```math
T_c=T\frac{\kappa-3/2}{\kappa},\qquad S=\kappa T_c .
```

したがって上の例ではコア温度が 8 eV です。各成分は法線ドリフトをもたず、[Maxwell 成分](wave.md#rarefaction-electrons)と混ぜられます。

最低電位を $`\phi_m`$、壁電位を $`W`$ とします。谷より上の電位 $`\phi`$ における κ 成分の密度は、[波の中性条件](wave.md#rarefaction-electrons)で決まる倍率 $`N`$、入力密度 $`n_0`$、正則化不完全ベータ関数 $`I_x`$ を使うと

```math
n_\kappa(\phi)=\frac{N n_0}{2}
\left(1-\frac{\phi}{S}\right)^{1/2-\kappa}
\left[1+I_x(1/2,\kappa-1/2)\right],\qquad
x=\frac{\phi-\phi_m}{S-\phi_m}.
```

かっこの第 1 項は入射、第 2 項は最低電位に届かず戻る電子です。単調解では $`\phi_m=W`$ です。

## 放出と脱出

入射エネルギー $`E`$ [eV] に対する二次電子収率に Sternglass 型の式を用います。

```math
\delta(E)=7.4\,\delta_p\,\frac{E}{E_p}
\exp\!\left(-2\sqrt{E/E_p}\right).
```

`peak_yield` は入射角分布に合わせて与えるピークの係数 $`\delta_p`$ です。係数 7.4 は丸めた値なので、$`E_p`$ での収率は $`7.4\,e^{-2}\delta_p`$ です。`peak_energy_ev` は $`E_p`$（既定 350 eV）、`temperature_ev` は壁から出る二次電子の温度（既定 3 eV）です。

障壁の高さを $`b=W-\phi_m`$ [V] とします。最低電位で運動エネルギー $`K`$ [eV] を持つ電子は、壁に $`K+b`$ [eV] で入射します。各成分について、次の重みで $`\delta(K+b)`$ を平均します。

| 成分 | 最低電位を通過する数流束のエネルギー分布（定数倍を除く） |
|---|---|
| Maxwell | $`K\exp(-K/T)`$ |
| κ | $`K(1+K/(S-\phi_m))^{-\kappa-1}`$ |

成分ごとの平均を入射数流束で重み付けした値が `secondary_yield` です。これに風の電子の吸収流束 $`\Gamma_e`$ を掛けると二次電子の放出流束になります。光電子などの放出源も指定したときは、両者の和が `emitted_flux_m2_s` です。

## 谷ができる条件と解の範囲

半 Maxwell 源ごとに温度 $`T_j`$ と放出流束 $`\Gamma_j`$ を使い、脱出流束と浮遊条件を

```math
\Gamma_{\rm esc}=\sum_j \Gamma_j\exp(-b/T_j),\qquad
\Gamma_e=\Gamma_i+\Gamma_{\rm esc}
```

とします。法線エネルギーの bin 源（`BinnedEmission` / `binned_emission`）の場合は、障壁 $`b`$ より上の各エネルギー区間の流束（障壁が横切る区間はエネルギーについて一様として按分）を足し合わせ、障壁で減速した後のスペクトルを谷より上のシースと波に渡します。`escaping_flux_m2_s` は $`\Gamma_{\rm esc}`$ です。単調解では $`b=0`$ で全ての放出電子が脱出します。空間電荷制限解では、谷で電場がゼロになる条件も満たすように $`\phi_m`$ と $`b`$ を求めます。谷より上の[シース](sheath.md)と[希薄波](wave.md)には脱出した電子だけが寄与します。

- 浮いた壁で単調解だけを求める場合は `monotone=True`（Fortran は `monotone=.true.`）とします。壁電位を指定する場合（`solve_rarefaction_at_wall`）は単調解だけを扱います。[粒子シミュレータとの結合](../../coupling.md#rarefaction-coupling)でも、半 Maxwell 放出と観測した bin 放出源（`observed_outflow_source`）のどちらでも、零電流（方式 A）を課す場合は空間電荷制限解（Type A）を扱えます。
- 既定のプロファイルは最低電位を高さ 0 とします。[昼夜の切り替え](../diurnal.md)や `wall_points` 指定（Python の `sheath.profile(..., wall_points=...)`、Fortran の `rarefaction_sheath_profile(..., wall_points=...)`）では、半 Maxwell 源・bin 源ともに壁を高さ 0 として壁と谷の間の戻り層も求められます。`wall_field_v_m` は壁面の値です。
- 解法は放出のない壁につながる解を追います。別の根の有無や安定性を判定するものではありません。谷への冷たいイオンの蓄積や逆シースは扱いません。
- この平面一次元モデルは、ウェイクへの両側からの流入、磁場、地形を含みません。壁とシース端の電位差を衛星高度での観測と比べるには、シース端と観測位置の間の電位差も必要です。
