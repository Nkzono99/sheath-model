# 仮の中性谷底での局所的な分岐判定

<a id="fixed-criterion"></a>

遠方 0 V から測った仮の電位の谷の深さを $`d > 0`$ [V] とします（谷底電位は $`-d`$）。`classify_branch` は次の手順で分岐側を診断します。

1. **零電流から脱出流束を決める**：深さ $`d`$ の谷を越えて壁へ届く入射電子流束 $`\Gamma_{e,\mathrm{in}}(d)`$ からイオン流束 $`\Gamma_i`$ を引き、零電流に必要な放出電子の脱出流束 $`\Gamma_{\mathrm{esc}}(d) = \Gamma_{e,\mathrm{in}}(d) - \Gamma_i`$ を求めます。
2. **放出障壁と中性谷底を探す**：$`\Gamma_{\mathrm{esc}}(d)`$ を与える壁〜谷間の障壁 $`B(d)`$ を放出スペクトルから逆算し、谷底で「通過する背景電子密度 ＋ 通過する放出電子密度 $`=`$ イオン密度 $`n_i(-d)`$」となる深さ $`d`$ を探します。
3. **谷底の位相空間密度比** $`R`$ **を評価する**：仮の中性谷底で法線速度 0 に到達する放出電子と背景電子の位相空間密度の比

```math
R = \frac{g_{\mathrm{em}}(v_z = 0)}{g_{\mathrm{bg}}(v_z = 0)}
```

   を計算します。境目近くで連続につながる解では、
   - $`R > 1`$：谷が壁と準中性域の間（無衝突シース内）に現れる **Type A** 側
   - $`R < 1`$：壁〜準中性域が単調になり、谷は外側へ出る **Type B** 側

## 位相空間密度比の一般形と流束で書いた形

谷底で法線速度 0 になる電子は、谷底を通る各集団のうち最も遅い電子です。位相空間密度は軌道に沿って保存されるため、分子は壁で障壁 $`B`$ をちょうど越える放出電子、分母は遠方で深さ $`d`$ をちょうど越える背景電子の位相空間密度に等しくなります：

```math
g_{\mathrm{em}}(0) = \frac{m_e}{e}\,g(B), \qquad g_{\mathrm{bg}}(0) = \frac{m_e}{e}\,h(d)
```

ここで $`g(K)`$ は [2.4 節](../zhao/emission.md#放出電子) の外向き微分数流束、$`h(E)`$ は遠方で境界向きに進む背景電子の法線エネルギーあたりの微分数流束です（どちらも [m⁻² s⁻¹ eV⁻¹]。遠方の背景電子の法線速度分布 $`f_\infty`$ とは $`h(E) = (e/m_e)\,f_\infty(\sqrt{2eE/m_e})`$ の関係）。

しきい値より上の流束をしきい値での微分数流束で割った量を、それぞれの集団の**実効温度** [eV] とします：

```math
T_{\mathrm{em,eff}} = \frac{\Gamma_{\mathrm{esc}}(d)}{g(B)}, \qquad T_{\mathrm{bg,eff}} = \frac{\Gamma_{e,\mathrm{in}}(d)}{h(d)}
```

すると分布の形によらず、$`R`$ は零電流で決まる流束比と実効温度の比の積で書けます：

```math
R = \frac{\Gamma_{\mathrm{esc}}}{\Gamma_{e,\mathrm{in}}}\cdot\frac{T_{\mathrm{bg,eff}}}{T_{\mathrm{em,eff}}}
  = \left(1 - \frac{\Gamma_i}{\Gamma_{e,\mathrm{in}}(d)}\right)\frac{T_{\mathrm{bg,eff}}}{T_{\mathrm{em,eff}}}
```

- 第 1 因子は、谷を越えて壁へ届く背景電子流束のうち、放出電子の脱出で打ち消す割合です。第 2 因子は、しきい値付近で分布がどれだけ急に減るかの比です。
- `classify_branch` は $`T_{\mathrm{em,eff}}`$ を `effective_emission_temperature_ev` として返します。放出が半 Maxwell 源なら $`T_{\mathrm{em,eff}} = T_{\mathrm{em}}`$ です。
- 放出が半 Maxwell 源なら、谷底を通る放出電子の分布は $`\Gamma_{\mathrm{esc}}`$ と $`T_{\mathrm{em}}`$ だけで決まります。このため放出の総流束 $`\Gamma_{\mathrm{out}}`$ は障壁 $`B = T_{\mathrm{em}} \ln(\Gamma_{\mathrm{out}}/\Gamma_{\mathrm{esc}})`$ だけを変え、$`\Gamma_{\mathrm{out}} \ge \Gamma_{\mathrm{esc}}(d)`$ である限り、背景電子の分布によらず $`d`$ と $`R`$ には入りません。
- $`\kappa`$ 分布の背景電子や bin 源では、この一般形で評価します。

以下では背景電子を単一の Maxwell 分布（温度 $`T_e`$、遠方の全密度 $`n_{e\infty}`$、壁向きを正とするドリフト $`v_d`$）、放出を半 Maxwell 源（温度 $`T_{\mathrm{em}}`$）とし、$`v_{\mathrm{th}} = \sqrt{2eT_e/m_e}`$、$`u = v_d/v_{\mathrm{th}}`$、$`b = \sqrt{d/T_e}`$ とおきます。

## ドリフトのない Maxwell 分布の場合

$`u = 0`$ では $`T_{\mathrm{bg,eff}} = T_e`$、$`\Gamma_{e,\mathrm{in}}(d) = n_{e\infty}\sqrt{eT_e/(2\pi m_e)}\,e^{-d/T_e}`$ なので、

```math
R = \frac{T_e}{T_{\mathrm{em}}}\left(1 - \frac{\Gamma_i}{\Gamma_{e,\mathrm{in}}(d)}\right)
```

です。このとき谷底を通る二つの集団は、どちらも法線速度 0 で最大となる片側の Maxwell 分布です（背景電子は壁向き、放出電子は遠方向き）。片側 Maxwell 分布の速度 0 での位相空間密度は密度 $`n`$ と温度 $`T`$ から $`n\sqrt{2m_e/(\pi e T)}`$ と決まるので、同じ $`R`$ を谷底の密度で書くこともできます：

```math
R = \frac{n_{\mathrm{em},m}}{n_{\mathrm{bg},m}}\left(\frac{T_e}{T_{\mathrm{em}}}\right)^{1/2},
\qquad
n_{\mathrm{bg},m} = \frac{n_{e\infty}}{2}\,e^{-d/T_e},
\qquad
n_{\mathrm{em},m} = \Gamma_{\mathrm{esc}}(d)\sqrt{\frac{\pi m_e}{2 e T_{\mathrm{em}}}}
```

$`n_{\mathrm{bg},m}`$、$`n_{\mathrm{em},m}`$ は谷底を通る背景電子と放出電子の密度で、手順 2 の中性条件 $`n_{\mathrm{bg},m} + n_{\mathrm{em},m} = n_i(-d)`$ を満たします。位相空間密度は速度 0 近くの密度を速度の広がりで割った量なので、谷底での二つの密度が同程度なら温度の低い集団の方が大きくなります。背景電子が放出電子より熱いほど $`R`$ は大きく、Type A 側になりやすくなります。

## ドリフトのある Maxwell 分布の場合

$`\Gamma_{e,\mathrm{in}}(d)`$ は [2.2 節](../zhao/background-electrons.md#背景電子) の式で $`N_e`$ を $`n_{e\infty}`$ に置き換えたもので、背景電子の実効温度は

```math
T_{\mathrm{bg,eff}} = T_e\left[1 + \sqrt{\pi}\,u\,e^{(b-u)^2}\,\mathrm{erfc}(b-u)\right]
```

です。したがって

```math
R = \frac{T_e}{T_{\mathrm{em}}}\left[1 + \sqrt{\pi}\,u\,e^{(b-u)^2}\,\mathrm{erfc}(b-u) - \frac{2\sqrt{\pi}\,\Gamma_i}{n_{e\infty} v_{\mathrm{th}}}\,e^{(b-u)^2}\right]
```

となり、$`u = 0`$ でドリフトのない場合の式に戻ります。

- 壁向きのドリフト（$`u > 0`$）では、流束に比べてしきい値ちょうどの遅い電子が少なくなるため $`T_{\mathrm{bg,eff}} > T_e`$ となり、$`R`$ が大きく Type A 側に寄ります。たとえば $`n_{e\infty} = 5`$ cm⁻³、$`T_e = 10`$ eV、イオン法線速度 100〜200 km/s の中性谷底では、$`v_d = 400`$ km/s で $`T_{\mathrm{bg,eff}} \approx 12`$ eV、1000 km/s で 14.5〜15 eV です。
- 谷底の背景電子は片側 Maxwell 分布にならず、通過密度 $`\int_0^\infty f_\infty\!\left(\sqrt{v^2 + 2ed/m_e}\right) dv`$ は初等関数で書けません。このため密度で書いた形はなく、谷の深さ $`d`$ は中性条件を数値で解いて求めます。ドリフトの有無によらず、$`R`$ が閉じた式になるのは $`d`$ を与えたときです。

<div class="sm-widget" data-widget="branch-ratio"></div>

さらに有限の電位オフセット $`\Delta\phi > 0`$ に対して、谷底より $`\Delta\phi`$ だけ高い両側の点で折り返す電子分布から $`E_{\mathrm{wall}}^2 - E_{\mathrm{up}}^2`$ を直接積分評価する関数 `turning_field_difference` も提供しています。
