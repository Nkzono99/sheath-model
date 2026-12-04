# シースモデルの Lean 検証

[物理モデル](../docs/model.md) の放出流束、谷底を通る粒子、固定入射モデルの型選択を実数上で検証します。壁から放出された電子が谷を越える条件から、遠方の準中性領域までつながる枝の条件へと進みます。

各節の図は、規格化した軸や例の値で定理の関係を示した模式図です。[固定入射モデルの型の排他性](#固定入射モデルの型の排他性)では一つの谷での局所判定を、[外側領域まで接続した4枝の選択](#外側領域まで接続した4枝の選択)では全ての候補深さと経路に効く排他条件と、どの枝も零電流になれない反例を扱います。[数値実装で使う式変形](#数値実装で使う式変形)では、理論式から Fortran と Python が評価する式を導きます。

## 検証の実行

[Elan](https://lean-lang.org/install/manual/) を導入し、リポジトリのルートから次を実行します。Lean と Mathlib の版はこのディレクトリで固定しています。Mathlib のキャッシュ取得は初回に必要です。

```sh
cd lean
lake exe cache get Mathlib.Analysis.SpecialFunctions.ImproperIntegrals Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
lake build
```

各節の Lean コード例は、下の共通設定を使います。放出と谷底分布は [Maxwellian.lean](SheathModel/Maxwellian.lean) と [NeutralValley.lean](SheathModel/NeutralValley.lean)、局所判定と電流収支は [BranchExclusion.lean](SheathModel/BranchExclusion.lean)、4枝の接続条件と排他性は [Presheath.lean](SheathModel/Presheath.lean) と [PresheathMaxwell.lean](SheathModel/PresheathMaxwell.lean)、数値式は [NumericalFormulas.lean](SheathModel/NumericalFormulas.lean) にあります。

<details>
<summary>Lean の共通設定</summary>

```lean
import SheathModel.NeutralValley
import SheathModel.NumericalFormulas
import SheathModel.BranchExclusion
import SheathModel.PresheathMaxwell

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

## 固定入射モデルの型の排他性

遠方の入射分布・イオン流束・壁の放出源を固定し、壁で零電流を課します。準中性の外側領域を持つモデルには、シース内に谷がある `A`、外側領域に谷がある `B_out`、正の壁から遠方へ単調に電位が下がる `B_nw`、負の壁が最低電位となる `C` があります。[物理モデル §3](../docs/model.md#fixed-reservoir)

| 比べる対象 | Lean で示すこと |
| --- | --- |
| 一つの候補谷底での `A` 側・`B` 側 | $R$ が除外帯の外なら、十分小さい同一電位差で壁側と遠方側の電場の強弱が一意に決まる |
| 同じ谷の有限区間 | 単一の無ドリフト Maxwell 背景と半 Maxwell 放出では、両端で多い集団が同じなら、区間の途中でも電場の強弱が保たれる |
| 同じ入力での `C` と `B_nw` | `C` が零電流なら、どの `B_nw` 候補でも壁の電流残差が正になり、同時に解になることはない |

これらの局所判定や2枝の比較から、全入力での4枝の選択は決まりません。外側領域の接続条件まで課すと、同じ入力で**4枝すべてに解がない**場合があります。証明と成立範囲は[次節](#外側領域まで接続した4枝の選択)にまとめました。壁電位を指定して電流を出力にする問題では、同じ壁電位に複数の枝が共存する場合があります。[壁電位を指定した解](../docs/model.md#fixed-reservoir-at-wall)

### 谷のすぐ上ではどちら側の電場が強いか

谷底から壁側と遠方側へ進み、どちらも谷底より $\Delta$ [V] だけ高い点で比べます。谷をあと少しで越えられずに折り返す電子が多い側ほど、谷底のすぐ上で電場が強くなります。$R>1+\tau$ なら壁側が強い `A` 側、$R<1-\tau$ なら遠方側が強い `B` 側です。

`B` 側とは `classify_branch` が返す局所判定で、境界から連続につながる谷のある枝では `B_out` に対応します。たとえば `A` 側では、この範囲で壁側の電場はゼロになれないため、無電場の接合点を持てるのは谷の遠方側だけです。そこで実際に中性と無電場が同時に成り立つかは、外側領域との接続条件で決まります。[枝の解釈](../docs/interpretation.md#分岐の量)

$d>0$ を遠方からの谷の深さ、$B>0$ を壁からの障壁とし、両側で比べられる範囲に $0<L\le\min(d,B)$ を取ります。電子のエネルギーを eV で表すとき、$t$ は谷を越えるのに足りない法線エネルギーです。$p(t)$ は壁でのエネルギー $B-t$ に対応する放出電子の換算位相空間密度、$q(t)$ は遠方でのエネルギー $d-t$ に対応する背景電子の同じ量です。$R=p(0)/q(0)$ とし、$q(0)>0$、$p-q$ が $[0,L]$ で連続と仮定します。

$$
F(\Delta)=\int_0^\Delta \sqrt{\Delta-t}\,[p(t)-q(t)]\,dt,\qquad
E_{\rm wall}^2-E_{\rm up}^2=\frac{4e}{\varepsilon_0}F(\Delta).
$$

許容幅 $\tau\ge0$ に対して $|R-1|>\tau$ なら、ある $0<r\le L$ が存在し、**すべての** $0<\Delta\le r$ で $F(\Delta)$ は $R-1$ と同符号です。図の2点は `classify_branch` の回帰テストと同じ入力で、右図は `turning_field_difference` で評価しました。左図の灰色は $\tau=0.025$ とした場合の除外帯です。[局所判定と電場差の実装](../sheath_model/branch.py)・[計算条件](../tests/test_branch_models.py)

![左は背景電子温度4 eVでRが0.885、5 eVで1.069となる例。右は谷の両側の電場二乗差で、前者は負、後者は正になる。](figures/18-local-branch-exclusion.svg)

<details>
<summary>Lean コード</summary>

```lean
example {p q : ℝ → ℝ} {L τ : ℝ} (hL : 0 < L)
    (hc : ContinuousOn (fun t => p t - q t) (Icc 0 L))
    (hq : 0 < q 0) (hτ : 0 ≤ τ) (hAway : τ < |p 0 / q 0 - 1|) :
    (1 + τ < p 0 / q 0 ∧ ∃ r ∈ Ioc 0 L, ∀ Δ ∈ Ioc 0 r, 0 < turningFieldIntegral p q Δ) ∨
    (p 0 / q 0 < 1 - τ ∧ ∃ r ∈ Ioc 0 L, ∀ Δ ∈ Ioc 0 r, turningFieldIntegral p q Δ < 0) :=
  local_branch_exclusion hL hc hq hτ hAway
```

</details>

<details>
<summary>数学的な導出</summary>

$D(t)=p(t)-q(t)$ と置くと、$D(0)=q(0)(R-1)$ です。帯の外では $D(0)\ne0$ なので、連続性より $|D(t)-D(0)|<|D(0)|$ を満たす谷底からの区間が取れます。その区間内では $D(t)$ の符号が一定です。重み $\sqrt{\Delta-t}$ は $0<t<\Delta$ で正なので積分も同符号になり、正の係数 $4e/\varepsilon_0$ を掛けても符号は保たれます。$\Delta=0$ では両側とも同じ谷底に戻り、電場差がゼロになります。[実装の積分への変数変換](#電場差の積分に使う変数変換)

</details>

### Maxwell 分布なら区間の両端で判定できる

谷底からどこまで同じ側の電場が強いと言えるでしょうか。背景が単一の無ドリフト Maxwell 分布で、放出が半 Maxwell 分布なら、折り返す電子の位相空間密度を $t=0$ と $t=L$ で比べるだけで十分な場合があります。両端とも放出電子の方が多ければ、すべての $0<\Delta\le L$ で壁側の電場が強くなります。両端とも背景電子の方が多ければ遠方側が強くなります。

図は $T_{\rm em}=2.2$ eV、$T_e=7$ eV の候補谷底です。谷の両側を比べられる電位差は最大 $0.708$ V で、電子の不足エネルギーに換算すると $L\simeq0.708$ eV です。比は $2.15$ から $2.68$ へ増え、全区間で壁側の電場が強いと判定できます。

![左は不足エネルギーに対する放出・背景電子の位相空間密度、右はその比。両端で比が1を超え、途中でも1を横切らない。](figures/19-maxwell-branch-interval.svg)

<details>
<summary>Lean コード</summary>

```lean
example {p q Tp Tq L : ℝ} (hp : 0 < p) (hStart : q < p)
    (hEnd : maxwellTurningPhase q Tq L < maxwellTurningPhase p Tp L) :
    ∀ Δ ∈ Ioc 0 L,
      0 < turningFieldIntegral (maxwellTurningPhase p Tp) (maxwellTurningPhase q Tq) Δ :=
  maxwell_field_order_on_interval hp hStart hEnd
```

</details>

<details>
<summary>数学的な導出</summary>

温度 $T>0$ の Maxwell 分布では、障壁を越えるのに必要なエネルギーから $t$ だけ下げると、位相空間密度は谷底での値の $e^{t/T}$ 倍になります。そのため比は

$$
\frac{p(t)}{q(t)}
=R\exp\!\left[t\left(\frac{1}{T_{\rm em}}-\frac{1}{T_e}\right)\right].
$$

指数の傾きは一定なので比は単調です。両端で同じ側が厳密に大きければ区間の途中で逆転せず、正の重みで積分した $F(\Delta)$ も同符号です。Lean コードの第1引数の分布には、両端で大きい方を指定します。両端で大小関係が逆なら、この十分条件だけでは有限区間全体の電場差は決まりません。

</details>

### 同じ流束では負の壁の C と谷のない B_nw は両立しない

`C` の負の壁は、遠方から入る遅い電子を押し返します。放出電子はすべて脱出し、この二つの効果を含めて電流が釣り合います。`B_nw` では遠方からの電子がすべて壁に届き、外側領域から戻る電子も加わります。同じ放出源が壁から出せる電子の総数は変わらないため、`C` で釣り合った入力を使うと `B_nw` では電子が壁に余分に届きます。

遠方の全入射流束を $\Gamma_0$、イオン流束を $\Gamma_i$、総放出流束を $S$ とします。深さ $d_C>0$ の `C` が零電流なら、$S<\Gamma_0-\Gamma_i$ です。`B_nw` の零電流には逆向きの $S\ge\Gamma_0-\Gamma_i$ が必要です。図の例では入射とイオンの差は $0.55$ µA/m² 相当で、全放出の $0.30$ µA/m² を使っても補えません。これは同じ入力を使う任意の候補に効く排他条件です。[2枝の電流収支](../sheath_model/presheath.py)

![左の橙色の面積がCの負の壁に届かない背景電子の流束。右では谷がない場合の入射とイオンの差が総放出を上回る。](figures/20-c-excludes-no-well.svg)

<details>
<summary>Lean コード</summary>

```lean
example {h : ℝ → ℝ} {d incident ion source back transmitted : ℝ}
    (hd : 0 < d) (hc : ContinuousOn h (Icc 0 d)) (hFlux : ∀ E ∈ Ioo 0 d, 0 < h E)
    (hC : incident - (∫ E in 0..d, h E) - ion = source)
    (hBack : 0 ≤ back) (hTrans : transmitted ≤ source) :
    source < incident - ion ∧ 0 < incident + back - transmitted - ion :=
  c_excludes_no_well hd hc hFlux hC hBack hTrans
```

</details>

<details>
<summary>数学的な導出</summary>

入射の微分数流束 $h(E)$ が $[0,d_C]$ で連続、内部で正なら、`C` で押し返される流束 $I=\int_0^{d_C}h(E)\,dE$ は正です。`C` の零電流条件 $\Gamma_0-I-\Gamma_i=S$ より、$\Gamma_0-\Gamma_i-S=I>0$ となります。

`B_nw` の電流残差は、素電荷を掛ける前の数流束で $\Gamma_0+\Gamma_{\rm back}-\Gamma_{\rm trans}-\Gamma_i$ です。$\Gamma_{\rm trans}$ は壁から無衝突シースを抜ける放出流束、$\Gamma_{\rm back}$ は外側領域から戻る流束です。前者は $S$ 以下、後者は非負なので、残差は少なくとも $I>0$ です。$d_C=0$ で失われる流束がゼロとなる境界は、この定理の外です。

上端を 0 V に固定した有限箱でも、単調な正の壁の `B` には同じ議論が使えます。$\Gamma_{\rm back}=0$ とし、$\Gamma_{\rm trans}$ を壁から箱の上端まで通過する放出流束とすれば、同じ入力で零電流の `C` と `B` は両立しません。箱の高さに合う電位プロファイルの存在は長さの条件で決まります。[有限箱の実装](../sheath_model/finite_column.py)

</details>

## 外側領域まで接続した4枝の選択

**「遠方が中性で入射電子流束がイオン流束を上回れば、4枝のうちちょうど1枝が零電流の大域解を持つ」という命題には反例があります。** 以下では、個々の谷の深さを仮定して符号を調べるところから進んで、同じ入力に対するすべての深さと外側経路を対象にします。対象は `solve_presheath` の非退化な `A`・`B_out`・`B_nw`・`C` です。[物理モデル §3.3](../docs/model.md#有限箱と外側領域)・[接続条件の実装](../sheath_model/presheath.py)・[外側の折り返し軌道](../sheath_model/_outer_well.py)

`Matches i k x` は、固定入力 `i` に対し、形 `k` を持つ候補 `x` が電流・Poisson 一次積分・外側領域の接続式を満たすという命題です。候補ごとに壁電位 $W$、接合電位 $b$、最低電位 $-d$、光学距離に沿う経路を自由に取ります。`HasBranch i k` はそのような候補の存在、`UniqueBranch i` は候補を持つ**枝の種類**がちょうど一つであることを表します。同じ枝に属するプロファイルの個数は別の問題です。[4枝の定義](SheathModel/Presheath.lean)・[Maxwell 入力での証明](SheathModel/PresheathMaxwell.lean)

| 枝 | 壁での零電流と、外側への接続で課す条件 |
| --- | --- |
| `A` | 谷を越える入射・放出流束で零電流。谷から負の接合電位まで Poisson 一次積分が再びゼロになり、中性の外側経路が遠方へ上がる |
| `C` | 負の壁が最低電位で放出は全て脱出。負の接合点から壁までは実電場、外側は中性のまま遠方へ上がる |
| `B_out` | 外側で折り返して戻る流束を壁電流に加える。接合点は中性曲線の折り返しで、谷の向こう側にも遠方まで上がる中性経路が必要 |
| `B_nw` | 遠方からの入射は全て通過。正の接合電位から遠方 0 V へ単調に下がり、外側で戻る電子も壁電流に入る |

<details>
<summary>経路と接続方程式</summary>

数流束を法線エネルギー $E$ で、密度を換算速度 $v$ で積分します。外側の光学距離 $\tau$ を長さ $\ell$ だけ進んだとき、分布値は $L(p,q,\ell)=e^{-\ell}p+(1-e^{-\ell})q$ に移ります。$p$ は入ってきた分布、$q$ はその向き・エネルギーでの置換先です。外側で折り返す電子には $L$ を往路と復路に1回ずつ適用します。負のエネルギーでの置換先および `B_out` の向きの混合も定義に含めています。

`B_out` では $s\in[0,1]$ に対し、局所電位を $\phi(s)=-d+(d+b)s^2$、光学距離を未知関数 $\tau(s)$ とします。$s=0$ が谷、$s=1$ が接合点で、$\tau(1)=0$、$\tau'(1)=0$、途中の各点で $n_e=n_i$ です。接合点で戻る電子の遠方エネルギーは $-b<E<d$。`B_nw` では同じ式に $d=0$ を入れ、$s\to0^+$ で $\tau\to\infty$ とします。負電位から遠方へ上がる別の経路では $\phi\to0$ を課します。

シース側では無電場点 $a$ からの $\int_a^\phi(n_e-n_i)\,du$ が内点で正、準中性接合点で電場と電荷がゼロになる条件を課します。この形式化は電位を独立変数とする接続方程式です。以下の非存在証明にはその必要条件だけで矛盾が生じます。接続方程式の根から空間座標 $z$ 上のプロファイルを再構成する存在定理や、数値求積の誤差限界は扱っていません。

</details>

### 異なる深さの A と C を電流から比較する

同じ入力で両方の候補を考えます。`C` では放出電子がすべて逃げ、`A` では一部が壁へ戻ります。`A` が零電流になるには、壁へ届く背景電子もその分だけ減る必要があります。したがって反射される放出流束が正なら **$d_A>d_C$** です。この必要条件は入射や放出のスペクトルの形に依りません。

![入射流束と深さの関係。Aで打ち消すべき流束が小さくなると、電流が釣り合う深さはCより大きくなる。](figures/21-depth-order.svg)

<details>
<summary>Lean コード</summary>

```lean
open SheathModel.Presheath

example {i : Input} (hi : Admissible i) {a c : Trial}
    (ha : Matches i .A a) (hc : Matches i .C c)
    (reflected : 0 < ∫ E in 0..a.wall+a.depth, i.emission E) : c.depth < a.depth :=
  inner_valley_deeper_than_c hi ha hc reflected
```

</details>

<details>
<summary>数学的な導出</summary>

全入射のうち深さ $d$ を越える流束を $G(d)$、全放出を $S$、`A` で戻る流束を $I>0$ とすると、$G(d_C)=\Gamma_i+S$、$G(d_A)=\Gamma_i+S-I$ です。入射スペクトルが非負なので $G$ は単調非増加です。$d_A\le d_C$ なら $G(d_A)\ge G(d_C)$ となって矛盾します。図の2点は電流の条件を示しており、両方の大域解の存在を仮定した数値例ではありません。

</details>

### 負電位で外側領域が中性になれない条件

ここからは、単一の無ドリフト Maxwell 背景、半 Maxwell 放出、冷たいイオン流体を取ります。遠方からの全入射流束を $G_0$、背景電子温度を $T_e$ [eV] とし、次の無次元量を使います。以降の電位・法線エネルギー・深さは $T_e$ で規格化した値です。

$$
j=\Gamma_i/G_0,\qquad S=\Gamma_{\rm out}/G_0,\qquad
\theta=T_{\rm em}/T_e,\qquad K=\frac{m_i u_i^2}{2eT_e}.
$$

背景の微分流束を $q(E)=e^{-E}$、壁から遠方エネルギー $E$ に出る放出電子の微分流束を $p_W(E)=(S/\theta)e^{-(W+E)/\theta}$ と表せます。$\theta\le1$ で谷のしきい値において $p_W(d)\le q(d)$ なら、谷を越えたすべてのエネルギーで放出側は背景以下です。外側を遠方へ進んで電子が背景に置き換わっても、背景分布を上回る電子は供給されません。

このとき深さ $y=-\phi>0$ での電子密度は $n_\infty e^{-y}$ 以下です。一方、$2K\ge1$ なら冷イオンの密度 $n_\infty/\sqrt{1+y/K}$ はその上限より厳密に大きくなります。**負電位の側から中性の外側領域を接続することはできません。**

![遠方ではどちらも密度1。負電位に入ると電子密度の上限がイオン密度より速く減り、どの正の深さでも中性になれない。](figures/22-global-neutrality.svg)

<details>
<summary>Lean コード</summary>

```lean
example {j S θ K τ₀ y : ℝ} {x : Trial} (hθ : 0 < θ) (ht : θ ≤ 1)
    (hk : 1 ≤ 2*K) (hτ : 0 ≤ τ₀)
    (he : differentialFlux S θ (x.wall+x.depth) ≤ background x.depth) :
    ¬ FarMatch (maxwellInput j S θ K) x τ₀ y :=
  no_far_match_of_edge_bound hθ ht hk hτ he
```

</details>

<details>
<summary>数学的な導出</summary>

$E\ge d$ では $p_W(E)=p_W(d)e^{(d-E)/\theta}\le q(d)e^{d-E}=q(E)$ です。反射された背景電子では無ドリフトのため内向き・外向きの分布が等しく、置換しても同じ値です。通過電子では置換後の分布は $p_W(E)$ と $q(E)$ の加重平均なので、いずれも $q(E)$ 以下です。両向きの分布を積分すると $n_e/n_\infty\le e^{-y}$ になります。$2K\ge1$ なら $\sqrt{1+y/K}\le1+y<e^y$ なので、この上限は $n_i/n_\infty$ より小さくなります。

</details>

### 解があれば B_nw だけになる範囲

**$0<j<1$、$1-j<\theta\le1$、$2K\ge1$ なら、零電流の大域解が取り得る型は `B_nw` だけです。** `A`・`C` には負電位の接合点があり、`B_out` には負電位の谷があります。3枝とも、零電流を課すとそこで電子が不足します。`B_out` の接合電位 $b$ が正になる場合にも、谷の向こう側の中性条件を使えば排除できます。

![イオン流束比が1/2の例。温度比が1/2を超えて1以下の領域では解があればB_nwだけ、さらに総放出が1/2未満なら4枝とも解なし。](figures/23-global-branch-region.svg)

緑の点は、次の反例と同じ入射条件で放出だけを増やした **数値例** です。$T_e=1$ eV、$n_\infty=5$ cm⁻³、$j=0.5$、$\theta=0.75$、$K=1836/(16\pi)$、$S=2$ とすると、`solve_presheath` は `B_nw` の壁電位 $0.992341$ V、接合電位 $0.241451$ V を返しました。求積次数 48・遠方光学距離 12 と、次数 96・距離 16 でこの6桁が一致し、壁電流残差の絶対値はどちらも $eG_0$ の $1.2\times10^{-13}$ 未満です。ほかの3枝の排除は Lean の定理、緑の点の存在を支持するのはこの数値計算です。

<details>
<summary>Lean コード</summary>

```lean
example {j S θ K : ℝ} (hθ : 0 < θ) (ht : θ ≤ 1) (hj : 1-j < θ)
    (hk : 1 ≤ 2*K) {k : Branch} (h : HasBranch (maxwellInput j S θ K) k) :
    k = .B_nw := only_no_well hθ ht hj hk h
```

</details>

<details>
<summary>数学的な導出</summary>

任意の候補深さ $d$ を取ります。`A`・`C` の零電流は $\theta p_W(d)=q(d)-j$ です。$q(d)\le1$、$1-j<\theta\le1$ より $(1-\theta)q(d)<j$ なので、$p_W(d)<q(d)$ になります。

`B_out` では外側で折り返して壁へ戻る流束を加える必要があります。仮に $p_W(d)\ge q(d)$ とすると、$E\le d$ では温度比から逆向きに $p_W(E)\ge q(E)$ が成り立ちます。負の $E$ でも置換先 $q(\max(0,E))$ は $q(E)$ 以下です。したがって往路・復路とも置換で分布を増やせず、戻り流束は $\int_{-b}^{d}p_W(E)\,dE$ 以下です。これを零電流式に代入すると $\theta p_W(d)\le q(d)-j$ が必要になり、先ほどと同じ不等式から仮定に矛盾します。この議論は折り返す光学距離の具体値に依存しません。

以上より3枝すべてで $p_W(d)<q(d)$ となり、直前の中性条件に反します。残る `B_nw` の存在は、正電位の外側領域の接続問題です。

</details>

### 正の入射余剰があっても4枝とも存在しない反例

上の温度範囲で **$0<S<1-j$** とします。`B_nw` では、谷がないため遠方からの電子流束 $1$ がすべて壁へ届きます。戻り電子は壁向きの流束を増やし、壁が供給できる放出流束は最大でも $S$ です。零電流に必要な $1\le j+S$ と両立しません。この不等式が厳密に成り立つ領域では、型の境界から離しても4枝とも存在しません。

具体例は $j=1/2,\ S=1/4,\ \theta=3/4,\ K=1836/(16\pi)\simeq36.5$ です。遠方中性でイオン・電子の質量比を 1836 とし、無ドリフト Maxwell 分布の流束に対して $j=1/2$ になるイオン速度を使った値です。`C` の壁を $d_C=\ln(4/3)$ の深さに置くと、$e^{-d_C}=3/4=j+S$ で壁電流はちょうどゼロになります。それでも負電位の接合点で電子密度が足りず、大域解にはなりません。この電流の根、遠方中性、流束の正値性・積分可能性も Lean で検証しています。

![反例での谷なしの壁の流束収支。背景電子1に対しイオンと総放出で0.75しか打ち消せず、少なくとも0.25が残る。](figures/24-global-counterexample.svg)

<details>
<summary>Lean コード</summary>

```lean
example {j S θ K : ℝ} (hs : 0 ≤ S) (hw : S < 1-j) (hθ : 0 < θ)
    (ht : θ ≤ 1) (hj : 1-j < θ) (hk : 1 ≤ 2*K) :
    ∀ k, ¬ HasBranch (maxwellInput j S θ K) k :=
  no_branch_of_weak_emission hs hw hθ ht hj hk

example :
    let i := maxwellInput (1/2) (1/4) (3/4) (1836/(16*Real.pi))
    Admissible i ∧ i.ionFlux < tail i.inward 0 ∧
      tail i.inward (Real.log (4/3)) = i.ionFlux + tail i.emission 0 ∧ ¬ UniqueBranch i :=
  counterexample_to_universal_selection
```

</details>

<details>
<summary>数学的な導出と適用範囲</summary>

`B_nw` の壁電流残差は規格化すると $1+\Gamma_{\rm back}-\Gamma_{\rm trans}-j$ です。往復の置換は非負の分布の加重平均であり $\Gamma_{\rm back}\ge0$。$W>b$ より $\Gamma_{\rm trans}\le S$ なので、残差の下限 $1-S-j$ は正です。反例の値では下限は $1/4$。他の3枝は前の定理で排除されます。

ここで否定されたのは「すべての入力でちょうど1枝が存在する」という主張です。証明した温度範囲外やドリフト・複数の背景成分・bin 放出を含む一般の入力で、**解があるときに異なる2枝が共存できるか**は未解決です。動的安定性と有限箱の高さを指定する問題も別に扱います。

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
