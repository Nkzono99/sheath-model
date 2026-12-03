# シースモデルの Lean 検証

[物理モデル §2.4・§3.1](../docs/model.md) の半 Maxwell 放出と、固定入射モデルにおける谷底の局所判定を実数上で検証します。壁から放出されて谷を越える電子の流束を求め、谷底で放出電子と背景電子の数密度や速度ゼロでの位相空間密度を比べます。

各節の図は、規格化した軸や例の値で定理の関係を示した模式図です。モデルの定理は、衝突のない軌道に沿うエネルギーと位相空間密度の保存を前提とします。分岐に関する結論は、指定した候補谷底での局所量に限ります。[数値実装で使う式変形](#数値実装で使う式変形)では、理論式から Fortran と Python が評価する式を導きます。

## 検証の実行

[Elan](https://lean-lang.org/install/manual/) を導入し、リポジトリのルートから次を実行します。Lean と Mathlib の版はこのディレクトリで固定しています。Mathlib のキャッシュ取得は初回に必要です。

```sh
cd lean
lake exe cache get Mathlib.Analysis.SpecialFunctions.ImproperIntegrals Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
lake build
```

各節の Lean コード例は、下の共通設定を使います。モデルの証明は [Maxwellian.lean](SheathModel/Maxwellian.lean) と [NeutralValley.lean](SheathModel/NeutralValley.lean)、数値式の証明は [NumericalFormulas.lean](SheathModel/NumericalFormulas.lean) にあります。

<details>
<summary>Lean の共通設定</summary>

```lean
import SheathModel.NeutralValley
import SheathModel.NumericalFormulas

open SheathModel MeasureTheory Set
```

</details>

## 半 Maxwell 放出

$\Gamma_{\mathrm{out}}$ は総放出流束、$T$ は放出温度 [eV]、$B$ は壁から谷底までの障壁 [eV] です。放出スペクトルを $g(K)=\Gamma_{\mathrm{out}} e^{-K/T}/T$ と置きます。

### スペクトルの積分

壁から放出された電子のうち、法線運動エネルギーが障壁を越えるのに十分な電子だけが谷の向こう側へ進みます。図の橙色の面積は、零電流条件に入る放出電子の脱出流束です。

温度 $T>0$ で、障壁より上の微分数流束を積分すると $\Gamma_{\mathrm{esc}}=\Gamma_{\mathrm{out}}e^{-B/T}$ を得ます。

![放出スペクトルを障壁で分け、障壁より高エネルギー側の面積を脱出流束として示した図](figures/01-escape-flux-integral.svg)

<details>
<summary>Lean コード</summary>

```lean
example (outgoing barrier T : ℝ) (hT : 0 < T) :
    (∫ K in Ioi barrier, differentialFlux outgoing T K) = escapingFlux outgoing T barrier :=
  integral_differentialFlux outgoing barrier hT
```

</details>

<details>
<summary>数学的な導出</summary>

$\int_B^\infty e^{aK}\,dK=-e^{aB}/a$ に $a=-1/T<0$ を入れ、スペクトルの係数 $\Gamma_{\mathrm{out}}/T$ を掛けます。Lean では Mathlib の `integral_exp_mul_Ioi` を使います。

</details>

### 脱出流束を指定したときの障壁

零電流に必要な脱出流束が分かれば、その量だけ通すための障壁を逆算できます。障壁を上げると通過する電子が減るので、要求流束と脱出流束の曲線が交わる点は一つです。

$\Gamma_{\mathrm{out}},\Gamma_{\mathrm{req}},T$ が正なら、$\Gamma_{\mathrm{esc}}=\Gamma_{\mathrm{req}}$ を満たす実数の障壁は $B=T\log(\Gamma_{\mathrm{out}}/\Gamma_{\mathrm{req}})$ に一意に決まります。

![必要流束の水平線と減少する脱出流束の曲線が一つの障壁で交わる図](figures/02-unique-barrier.svg)

<details>
<summary>Lean コード</summary>

```lean
example (outgoing requiredFlux T B : ℝ)
    (hOut : 0 < outgoing) (hT : 0 < T) (hReq : 0 < requiredFlux) :
    escapingFlux outgoing T B = requiredFlux ↔
      B = emissionBarrier outgoing T requiredFlux :=
  escapingFlux_eq_iff B hOut hT hReq
```

</details>

<details>
<summary>数学的な導出</summary>

流束の等式を $e^{-B/T}=\Gamma_{\mathrm{req}}/\Gamma_{\mathrm{out}}$ に直します。右辺は $e^{-\log(\Gamma_{\mathrm{out}}/\Gamma_{\mathrm{req}})}$ に等しいため、指数関数の単射性から障壁が決まります。逆向きはその障壁を流束式へ代入します。

</details>

### 非負の障壁が存在する条件

逆算した障壁が、壁から谷までの障壁として許されるかを調べます。障壁がゼロなら放出された電子はすべて通過します。必要流束がその上限を超える場合、壁の放出だけでは必要な電子を供給できません。

同じ正値条件のもとで、$B\ge0$ の障壁が存在することと、必要な流束が総放出流束以下であることは同値です。等号では $B=0$ です。

![必要流束の範囲を正の障壁、障壁ゼロ、供給不足の三つに分けた数直線](figures/03-barrier-feasibility.svg)

<details>
<summary>Lean コード</summary>

```lean
example (outgoing requiredFlux T : ℝ)
    (hOut : 0 < outgoing) (hT : 0 < T) (hReq : 0 < requiredFlux) :
    (∃ B, 0 ≤ B ∧ escapingFlux outgoing T B = requiredFlux) ↔ requiredFlux ≤ outgoing :=
  exists_barrier_iff hOut hT hReq
```

</details>

<details>
<summary>数学的な導出</summary>

$B\ge0$ なら $e^{-B/T}\le1$ です。逆に $\Gamma_{\mathrm{req}}\le\Gamma_{\mathrm{out}}$ なら、前節の対数の引数が $1$ 以上になるため、求めた障壁は非負です。

</details>

### 実効放出温度

障壁より高エネルギー側の裾を、高さ $g(B)$ の等面積の長方形に置き換えます。長方形の幅は、障壁を越える電子がどの程度広いエネルギー範囲に分布しているかを表す尺度です。

正の必要流束を満たす障壁では、`classify_branch` が用いる $\Gamma_{\mathrm{req}}/g(B)$ は放出源の温度 $T$ に等しくなります。

![スペクトルの裾の面積を、障壁でのスペクトル値を高さとする長方形で表した図](figures/04-effective-temperature.svg)

<details>
<summary>Lean コード</summary>

```lean
example (outgoing requiredFlux T B : ℝ) (hT : 0 < T) (hReq : 0 < requiredFlux)
    (hFlux : escapingFlux outgoing T B = requiredFlux) :
    requiredFlux / differentialFlux outgoing T B = T :=
  effectiveTemperature_eq hT hReq hFlux
```

</details>

<details>
<summary>数学的な導出</summary>

スペクトルと脱出流束は同じ指数因子を含むので、$g(B)=\Gamma_{\mathrm{esc}}/T=\Gamma_{\mathrm{req}}/T$ です。

</details>

## 谷底を通過する粒子

遠方の電位を $0$、谷底の電位を $-d$ [V] とします。$v_*=\sqrt{2e/m_e}$、$w=|v_z|/v_*$ とし、位相空間密度は $w$ あたりで表します。$w^2$ は法線運動エネルギー [eV] です。電子では 1 V の電位差が 1 eV のエネルギー差に対応するので、エネルギー式にも $d$ の数値を使います。背景はドリフトのない単一の Maxwell 分布です。背景温度を $T_e$、放出温度を $T_{\mathrm{em}}$ と書きます。

### 片側 Maxwell 分布の積分

谷底にその瞬間どれだけの電子がいるかを知るには、位相空間密度を速度について積分します。通過電子が進む向きは集団ごとに決まっているので、図の片側の面積を取ります。

速度ゼロでの位相空間密度が $A$ の片側 Maxwell 分布 $A e^{-w^2/T}$ は、積分すると数密度 $A\sqrt{\pi T}/2$ を与えます。

![片側 Maxwell 曲線の下の面積が通過電子の数密度になる図](figures/05-half-maxwellian-area.svg)

<details>
<summary>Lean コード</summary>

```lean
example (A T : ℝ) (hT : 0 < T) :
    (∫ w in Ioi (0 : ℝ), halfMaxwellian A T w) = A * (Real.sqrt (Real.pi * T) / 2) :=
  integral_halfMaxwellian A hT
```

</details>

<details>
<summary>数学的な導出</summary>

半直線上のガウス積分 $\int_0^\infty e^{-b w^2}\,dw=\sqrt{\pi/b}/2$ に $b=1/T$ を代入します。Lean では Mathlib の `integral_gaussian_Ioi` を使います。

</details>

### 背景電子の谷底分布

谷へ入る背景電子は減速します。谷底で速度がゼロに近い電子にも、遠方では谷の深さに応じたエネルギーが必要です。ドリフトのない Maxwell 分布では、この条件により谷底分布の高さが下がり、速度方向の幅は元の温度で決まります。

遠方の全密度を $n_\infty$ とします。谷底を通過する背景電子の分布は片側 Maxwell 形を保ち、速度ゼロの値は $A_{\mathrm{bg}}=n_\infty e^{-d/T_e}/\sqrt{\pi T_e}$ です。

![遠方の通過しきい値と、谷底で高さが下がった片側 Maxwell 分布を並べた図](figures/06-background-phase-at-valley.svg)

<details>
<summary>Lean コード</summary>

```lean
example (nInf Te d : ℝ) (hd : 0 ≤ d) :
    passingBackgroundPhase nInf Te d =
      halfMaxwellian (nInf / Real.sqrt (Real.pi * Te) * Real.exp (-d / Te)) Te :=
  passingBackgroundPhase_eq nInf Te hd
```

</details>

<details>
<summary>数学的な導出</summary>

谷底の $w$ に対応する遠方の換算速度は $\sqrt{w^2+d}$ です。これを遠方分布に代入すると、指数部分は $e^{-(w^2+d)/T_e}=e^{-d/T_e}e^{-w^2/T_e}$ になります。

</details>

### 通過する背景電子の数密度

谷底の中性条件に入れる背景電子の数密度を求めます。深さゼロでは、遠方の全密度のうち壁に向かう半分が通過します。谷が深いほど通過に必要なエネルギーが上がり、谷底での数密度は減ります。

$T_e>0$、$d\ge0$ のとき、谷底を通過する背景電子の数密度は $n_{\mathrm{bg},m}=n_\infty e^{-d/T_e}/2$ です。

![深さゼロで遠方全密度の半分となり、その後指数関数的に減る背景電子の通過密度](figures/07-passing-background-density.svg)

<details>
<summary>Lean コード</summary>

```lean
example (nInf Te d : ℝ) (hTe : 0 < Te) (hd : 0 ≤ d) :
    (∫ w in Ioi (0 : ℝ), passingBackgroundPhase nInf Te d w) =
      nInf / 2 * Real.exp (-d / Te) :=
  passingBackgroundDensity nInf hTe hd
```

</details>

<details>
<summary>数学的な導出</summary>

片側 Maxwell 分布の積分に $A=A_{\mathrm{bg}}$ を入れると、遠方分布の規格化 $\sqrt{\pi T_e}$ が相殺されます。

</details>

### 放出電子の谷底分布

壁の総放出を増やしても、障壁が高くなって同じ流束だけを通すなら、谷底に届く電子の速度分布は重なります。図では、同じ放出温度で異なる総放出流束を比べています。

半 Maxwell 放出が必要流束 $\Gamma_{\mathrm{req}}$ を満たすと、谷底分布は片側 Maxwell 形になり、速度ゼロの値は $A_{\mathrm{em}}=2\Gamma_{\mathrm{req}}/(v_*T_{\mathrm{em}})$ です。

![壁で異なる二つの放出スペクトルが、対応する障壁を通った谷底では同じ分布になる図](figures/08-emission-phase-at-valley.svg)

<details>
<summary>Lean コード</summary>

```lean
example (outgoing requiredFlux Tem vStar B : ℝ)
    (hFlux : escapingFlux outgoing Tem B = requiredFlux) :
    passingEmissionPhase outgoing Tem vStar B =
      halfMaxwellian (2 / vStar * (requiredFlux / Tem)) Tem :=
  passingEmissionPhase_eq vStar hFlux
```

</details>

<details>
<summary>数学的な導出</summary>

壁での換算速度を $u>0$ とすると $K=u^2$ なので、エネルギーで表した流束は $g(K)\,dK=2u g(u^2)\,du$ です。速度で表した同じ流束は $v_*u F(u)\,du$ なので、壁での位相空間密度は $F(u)=2g(u^2)/v_*$ になります。

谷底の $w$ に対応する壁での法線エネルギーは $B+w^2$ です。軌道に沿って $F$ を運ぶと谷底の分布は $(2/v_*)g(B+w^2)$ になります。この分布を $w=0$ まで連続に延長し、指数関数を分けると $\Gamma_{\mathrm{out}}e^{-B/T_{\mathrm{em}}}$ を $\Gamma_{\mathrm{req}}$ に置き換えられます。

</details>

### 通過する放出電子の数密度

同じ数の電子が単位時間に通過しても、通過が速いほど、その場を占める電子は少なくなります。図では脱出流束を固定しています。放出温度を4倍にすると速度の尺度は2倍になり、通過密度は半分になります。

$T_{\mathrm{em}}>0$、$v_*>0$ のとき、放出電子の通過密度は $n_{\mathrm{em},m}=(\Gamma_{\mathrm{req}}/v_*)\sqrt{\pi/T_{\mathrm{em}}}$ です。

![同じ脱出流束の放出で、温度が4倍の分布は広がり、曲線下の面積は半分になる図](figures/09-passing-emission-density.svg)

<details>
<summary>Lean コード</summary>

```lean
example (outgoing requiredFlux Tem vStar B : ℝ) (hTem : 0 < Tem) (hv : 0 < vStar)
    (hFlux : escapingFlux outgoing Tem B = requiredFlux) :
    (∫ w in Ioi (0 : ℝ), passingEmissionPhase outgoing Tem vStar B w) =
      requiredFlux / vStar * Real.sqrt (Real.pi / Tem) :=
  passingEmissionDensity hTem hFlux hv
```

</details>

<details>
<summary>数学的な導出</summary>

片側 Maxwell 分布の積分に $A=A_{\mathrm{em}}$ を代入し、$\sqrt{\pi T_{\mathrm{em}}}=T_{\mathrm{em}}\sqrt{\pi/T_{\mathrm{em}}}$ を使います。

</details>

## 局所分岐の判定量

谷底で速度がゼロに近い電子は、谷を通過するか手前で折り返すかの境目にいます。谷底で放出電子と背景電子の位相空間密度を速度ゼロで評価し、放出電子側を分子に取った比を $R$ とします。物理モデルでは、この比を使って、分岐の境目で連続につながる解が、谷をシース内に持つ Type A 側と外側に持つ Type B 側のどちらに寄るかを診断します。

### 位相空間密度比の密度・温度表示

$R$ を数密度と温度から求めます。図の二つの集団は数密度が同じです。低温の放出電子は狭い速度幅に集まるため、曲線下の面積が同じでも速度ゼロでの高さは大きくなります。

両集団が片側 Maxwell 形で、両温度と背景密度が正なら、速度ゼロでの比は $R=(n_{\mathrm{em},m}/n_{\mathrm{bg},m})\sqrt{T_e/T_{\mathrm{em}}}$ です。

![面積が等しい放出電子と背景電子の分布を比べ、速度ゼロでの高さの比を示した図](figures/10-phase-density-ratio.svg)

<details>
<summary>Lean コード</summary>

```lean
example (Aem Abg Tem Te : ℝ) (hAbg : 0 < Abg) (hTem : 0 < Tem) (hTe : 0 < Te) :
    halfMaxwellian Aem Tem 0 / halfMaxwellian Abg Te 0 =
      ((∫ w in Ioi (0 : ℝ), halfMaxwellian Aem Tem w) /
        (∫ w in Ioi (0 : ℝ), halfMaxwellian Abg Te w)) * Real.sqrt (Te / Tem) :=
  halfMaxwellian_phaseRatio Aem hAbg hTem hTe
```

</details>

<details>
<summary>数学的な導出</summary>

各集団で $A=2n/\sqrt{\pi T}$ と書けるので、$A_{\mathrm{em}}/A_{\mathrm{bg}}$ を取ると共通係数が消え、温度の比が残ります。

</details>

### $R>1$ と等価な密度の条件

図の境界線は、谷底で速度ゼロの分布がどちらの集団で高いかを分けます。背景がより高温なら、放出電子の数密度が背景電子より小さくても $R>1$ になる範囲があります。図の破線は両集団の数密度が同じ場合です。

前節と同じ正値条件のもとで、$R>1$ は $n_{\mathrm{bg},m}<n_{\mathrm{em},m}\sqrt{T_e/T_{\mathrm{em}}}$ と同値です。

![温度で決まる係数と数密度比の平面を、Rが1になる曲線で分けた図](figures/11-ratio-threshold.svg)

<details>
<summary>Lean コード</summary>

```lean
example (Aem Abg Tem Te : ℝ) (hAbg : 0 < Abg) (hTem : 0 < Tem) (hTe : 0 < Te) :
    1 < halfMaxwellian Aem Tem 0 / halfMaxwellian Abg Te 0 ↔
      (∫ w in Ioi (0 : ℝ), halfMaxwellian Abg Te w) <
        (∫ w in Ioi (0 : ℝ), halfMaxwellian Aem Tem w) * Real.sqrt (Te / Tem) :=
  halfMaxwellian_phaseRatio_gt_one_iff Aem hAbg hTem hTe
```

</details>

<details>
<summary>数学的な導出</summary>

前節の比を使い、不等式の両辺に正の $n_{\mathrm{bg},m}$ を掛けます。

</details>

### 総放出流束に対する不変性

同じ候補谷底で壁の放出量を変えると、同じ脱出流束を通すために障壁が変わります。谷底まで届く放出電子の分布は同じなので、谷底の電荷の釣り合いと、速度ゼロでの背景電子との比較は同じになります。

候補深さ $d$ で零電流に必要な流束を $\Gamma_{\mathrm{req}}=\Gamma_{e,\mathrm{in}}(d)-\Gamma_i$ とします。背景、イオン、放出温度を固定し、この流束を満たす非負の障壁が両方の総放出流束に対して存在するなら、中性残差 $n_{\mathrm{bg},m}+n_{\mathrm{em},m}-n_i(-d)$ と $R$ は一致します。背景には固定した任意の分布を使えます。$R$ の評価には背景の位相空間密度が速度ゼロで正であることが必要です。

![総放出流束と障壁の異なる二組が、同じ谷底分布を通じて同じ中性残差とRを与える図](figures/12-invariance-at-fixed-depth.svg)

<details>
<summary>Lean コード</summary>

```lean
example (bg : ℝ → ℝ) (ni vStar T out₁ out₂ B₁ B₂ requiredFlux : ℝ)
    (h₁ : escapingFlux out₁ T B₁ = requiredFlux)
    (h₂ : escapingFlux out₂ T B₂ = requiredFlux) :
    ((∫ w in Ioi (0 : ℝ), bg w) +
        (∫ w in Ioi (0 : ℝ), passingEmissionPhase out₁ T vStar B₁ w) - ni =
      (∫ w in Ioi (0 : ℝ), bg w) +
        (∫ w in Ioi (0 : ℝ), passingEmissionPhase out₂ T vStar B₂ w) - ni) ∧
    (passingEmissionPhase out₁ T vStar B₁ 0 / bg 0 =
      passingEmissionPhase out₂ T vStar B₂ 0 / bg 0) :=
  valley_independent_of_total_emission bg ni vStar h₁ h₂
```

</details>

<details>
<summary>数学的な導出</summary>

二つの放出源の谷底分布を、同じ $\Gamma_{\mathrm{req}}$ と $T_{\mathrm{em}}$ をもつ片側 Maxwell 分布に置き換えます。分布全体が一致するので、積分した通過密度も速度ゼロの評価値も一致します。総放出流束は障壁の式と、各候補深さで必要な流束を供給できるかの判定に現れます。

</details>

## 数値実装で使う式変形

式の等価性と変数変換の定義域を実数上で検証します。浮動小数点での丸め誤差、Gauss 求積の精度、分割数の選び方は、[数値解法と検証](../docs/numerics.md) が扱います。

### 放出密度を求める平方根差の有理化

放出電子の数密度を bin ごとに足し合わせるとき、各 bin の寄与は、評価点に到達できる速度区間の幅に比例します。通過・折り返し軌道ごとに切り出した壁での法線エネルギー範囲を $[l,u]$、壁と評価点の電位差を $s=\phi_{\mathrm{wall}}-\phi$ とすると、到達可能な下端は $a=\max(l,s)$ です。狭い bin では二つの端点速度が近いため、Fortran の `root_interval` はエネルギー区間幅 $u-a$ を使って同じ速度差を評価します。 [sheath_model_emission.f90](../src/sheath_model_emission.f90)

$u\le a$ なら寄与はゼロです。$u>a$ のときは次の等式が成り立ちます。

$$
\sqrt{u-s}-\sqrt{a-s}=\frac{u-a}{\sqrt{u-s}+\sqrt{a-s}}.
$$

![壁のエネルギー区間のうち、評価点に届く部分の両端を換算速度に写した図](figures/13-bin-root-interval.svg)

<details>
<summary>Lean コード</summary>

```lean
example (lo hi shift : ℝ) :
    let a := max lo shift
    (if hi ≤ a then 0 else Real.sqrt (hi - shift) - Real.sqrt (a - shift)) =
      if hi ≤ a then 0 else
        (hi - a) / (Real.sqrt (max 0 (hi - shift)) + Real.sqrt (max 0 (a - shift))) :=
  bin_root_interval_eq lo hi shift
```

</details>

<details>
<summary>数学的な導出</summary>

到達可能な区間では $a-s\ge0$ かつ $u-s>a-s$ なので、二つの平方根の和は正です。平方根の差にその和を掛けると $(u-s)-(a-s)=u-a$ になります。Lean の定理には、Fortran の空区間の分岐と、平方根の引数をゼロ以上に制限する `max` の両方を含めています。

</details>

### 電場積分に現れる $3/2$ 乗差を区間幅で表す

放出密度の平方根の項を電位で積分すると、端点での $x^{3/2}$ の差が現れます。Fortran の `power_difference` は、電位区間が短いときにも区間幅 $h$ を式に直接残します。 [sheath_model_emission.f90](../src/sheath_model_emission.f90)

$x\ge0$、$h>0$ とし、$a=\sqrt x$、$b=\sqrt{x+h}$ とおくと、

$$
(x+h)^{3/2}-x^{3/2}=h\,\frac{a^2+ab+b^2}{a+b}.
$$

$h=0$ なら差はゼロです。

![平方根を積分して現れる3/2乗の端点差を、横軸の区間幅hで表す図](figures/14-bin-power-difference.svg)

<details>
<summary>Lean コード</summary>

```lean
example (x h : ℝ) (hx : 0 ≤ x) (hh : 0 ≤ h) :
    let a := Real.sqrt x
    let b := Real.sqrt (x + h)
    b ^ 3 - a ^ 3 = if 0 < h then h * (a * a + a * b + b * b) / (a + b) else 0 :=
  bin_power_difference_eq hx hh
```

</details>

<details>
<summary>数学的な導出</summary>

$b^3-a^3=(b-a)(a^2+ab+b^2)$ と因数分解します。さらに $b^2-a^2=h$ から $b-a=h/(b+a)$ と書けます。$h>0$ なら $b>0$ のため分母は正です。

</details>

### bin の両端で評価する $3/2$ 乗差

評価する電位区間を通して bin の両端が到達可能なとき、Poisson 一次積分への寄与には、bin の上端と下端で求めた二つの $3/2$ 乗の増分の差が入ります。Fortran の `mixed_power_difference` は、bin 幅 $w$ と電位区間幅 $h$ がそれぞれ小さいときに備え、両方の幅を陽に含む式でこの差を評価します。この節の $w$ は bin のエネルギー幅です。 [sheath_model_emission.f90](../src/sheath_model_emission.f90)

$x\ge0$、$w>0$、$h>0$ のもとで、$a=\sqrt x$、$b=\sqrt{x+w}$、$c=\sqrt{x+h}$、$d=\sqrt{x+w+h}$ とします。$p=w/(b+a)$、$q=w/(d+c)$ とおくと、

$$
(d^3-b^3)-(c^3-a^3)
=h\left(q+p-\frac{c^2p+a^2q+(c+a)qp}{(d+b)(c+a)}\right).
$$

![bin の下端と上端をそれぞれ電位区間幅hだけ移し、二つの増分を比較する図](figures/15-bin-mixed-power-difference.svg)

<details>
<summary>Lean コード</summary>

```lean
example (x w h : ℝ) (hx : 0 ≤ x) (hw : 0 < w) (hh : 0 < h) :
    let a := Real.sqrt x
    let b := Real.sqrt (x + w)
    let c := Real.sqrt (x + h)
    let d := Real.sqrt (x + w + h)
    let db := w / (b + a)
    let dd := w / (d + c)
    d ^ 3 - b ^ 3 - (c ^ 3 - a ^ 3) =
      h * (dd + db - (c * c * db + a * a * dd + (c + a) * dd * db) / ((d + b) * (c + a))) :=
  bin_mixed_power_difference_eq hx hw hh
```

</details>

<details>
<summary>数学的な導出</summary>

$d^3-b^3=h(d+b-d\,b/(d+b))$、$c^3-a^3=h(c+a-c\,a/(c+a))$ と書きます。二つの式の差を取り、$p=b-a$ と $q=d-c$ を代入します。分母のある項を通分すると、分子は $c^2p+a^2q+(c+a)qp$ になります。$p$ と $q$ は平方根差の有理化からそれぞれ $w/(b+a)$ と $w/(d+c)$ です。

</details>

### 電場差の積分に使う変数変換

谷底から電位を同じだけ上げた壁側と遠方側で、折り返す電子の寄与を比べます。$\Delta$ を電位差、$t$ をエネルギー不足量、$D(t)$ をその $t$ における放出側と背景側の換算位相空間密度の差とします。Python の `turning_field_difference` は $x=\sqrt{\Delta-t}$ を求積変数に使い、端で平方根になる重みを $2x^2$ に変えます。 [branch.py](../sheath_model/branch.py)

$\Delta\ge0$ のもとで、対象の分布が積分可能なら、共通の物理定数を掛ける前の積分は次のように書けます。

$$
\int_0^\Delta \sqrt{\Delta-t}\,D(t)\,dt
=\int_0^{\sqrt{\Delta}} 2x^2\,D\!\bigl(\max(0,\Delta-x^2)\bigr)\,dx.
$$

![エネルギー不足量と求積変数の対応、および重みが平方根から二次式に変わることを示す図](figures/16-turning-field-substitution.svg)

<details>
<summary>Lean コード</summary>

```lean
example (D : ℝ → ℝ) (offset : ℝ) (hOffset : 0 ≤ offset) :
    (∫ t in 0..offset, Real.sqrt (offset - t) * D t) =
      ∫ x in 0..Real.sqrt offset, 2 * x * x * D (max 0 (offset - x * x)) :=
  turning_field_integral_substitution D hOffset
```

</details>

<details>
<summary>数学的な導出</summary>

$t=\Delta-x^2$ とおくと $dt=-2x\,dx$ です。$t$ が $0$ から $\Delta$ に増えるとき、$x$ は $\sqrt{\Delta}$ から $0$ に減るので、積分端を入れ替えて符号を戻します。区間内では $x\ge0$ なので $\sqrt{\Delta-t}=x$、$x^2\le\Delta$ なので実装の $\max(0,\Delta-x^2)$ は厳密には $\Delta-x^2$ です。Lean では単調減少な写像の変数変換を使います。 [Mathlib の積分変数変換](https://leanprover-community.github.io/mathlib4_docs/Mathlib/MeasureTheory/Integral/IntervalIntegral/IntegrationByParts.html#intervalIntegral.integral_comp_mul_deriv_of_deriv_nonpos)

</details>

### 放出スペクトルの bin 境界を求積区間へ移す

bin 源では、壁でのエネルギー $K$ が bin 境界を横切る点で求積区間を分割します。Python は、壁から谷底までの障壁 $B$ と電位差 $\Delta$ から、その境界に対応する求積座標を求めます。この点で分割すると、一つの求積区間がスペクトルの区間境界をまたぐことを避けられます。 [branch.py](../sheath_model/branch.py)

$B-\Delta\le K_{\mathrm{edge}}\le B$ のとき、$x_{\mathrm{edge}}=\sqrt{K_{\mathrm{edge}}-(B-\Delta)}$ は $[0,\sqrt{\Delta}]$ に入り、そこで評価する壁のエネルギーは $K_{\mathrm{edge}}$ に一致します。実装は区間の内部にある境界だけを分割点として追加します。

![壁のエネルギーの bin 境界を、二次式の対応を通じて求積区間上の分割点に移す図](figures/17-turning-field-bin-edge.svg)

<details>
<summary>Lean コード</summary>

```lean
example (offset barrier edge : ℝ) (hOffset : 0 ≤ offset)
    (hLo : barrier - offset ≤ edge) (hHi : edge ≤ barrier) :
    let x := Real.sqrt (edge - (barrier - offset))
    x ∈ Icc 0 (Real.sqrt offset) ∧ barrier - max 0 (offset - x * x) = edge :=
  turning_field_bin_edge hOffset hLo hHi
```

</details>

<details>
<summary>数学的な導出</summary>

$K_{\mathrm{edge}}-(B-\Delta)$ は $0$ 以上 $\Delta$ 以下です。平方根を取ると $0\le x_{\mathrm{edge}}\le\sqrt{\Delta}$ が得られます。変数変換後の壁のエネルギーは $K=B-\Delta+x^2$ なので、$x_{\mathrm{edge}}^2=K_{\mathrm{edge}}-(B-\Delta)$ を代入すると境界のエネルギーに戻ります。

</details>
