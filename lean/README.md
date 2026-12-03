# シースモデルの Lean 検証

[物理モデル §2.4・§3.1](../docs/model.md) の半 Maxwell 放出と、固定入射モデルにおける谷底の局所判定を実数上で検証します。衝突のない軌道に沿うエネルギーと位相空間密度の保存を前提に、積分、流束条件、密度比の帰結を証明します。分岐に関する結論は指定した候補谷底での局所量に限ります。

## 検証の実行

[Elan](https://lean-lang.org/install/manual/) を導入し、リポジトリのルートから次を実行します。Lean と Mathlib の版はこのディレクトリで固定しています。Mathlib のキャッシュ取得は初回に必要です。

```sh
cd lean
lake exe cache get Mathlib.Analysis.SpecialFunctions.ImproperIntegrals Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
lake build
```

以下の Lean コードはこの import と open を共通に使います。証明本体は [Maxwellian.lean](SheathModel/Maxwellian.lean) と [NeutralValley.lean](SheathModel/NeutralValley.lean) にあります。数値実装との対応は [branch.py](../sheath_model/branch.py) で確認できます。

```lean
import SheathModel.NeutralValley

open SheathModel MeasureTheory Set
```

## 半 Maxwell 放出

$\Gamma_{\mathrm{out}}$ は総放出流束、$T$ は放出温度 [eV]、$B$ は壁から谷底までの障壁 [eV] です。放出スペクトルを $g(K)=\Gamma_{\mathrm{out}} e^{-K/T}/T$ と置きます。

### スペクトルの積分

温度 $T>0$ で、障壁より上の微分数流束を積分すると脱出流束 $\Gamma_{\mathrm{esc}}=\Gamma_{\mathrm{out}}e^{-B/T}$ を得ます。

```lean
example (outgoing barrier T : ℝ) (hT : 0 < T) :
    (∫ K in Ioi barrier, differentialFlux outgoing T K) = escapingFlux outgoing T barrier :=
  integral_differentialFlux outgoing barrier hT
```

<details>
<summary>導出</summary>

$\int_B^\infty e^{aK}\,dK=-e^{aB}/a$ に $a=-1/T<0$ を入れ、スペクトルの係数 $\Gamma_{\mathrm{out}}/T$ を掛けます。Lean では Mathlib の `integral_exp_mul_Ioi` を使います。

</details>

### 脱出流束を指定したときの障壁

$\Gamma_{\mathrm{out}},\Gamma_{\mathrm{req}},T$ が正なら、$\Gamma_{\mathrm{esc}}=\Gamma_{\mathrm{req}}$ を満たす実数の障壁は $B=T\log(\Gamma_{\mathrm{out}}/\Gamma_{\mathrm{req}})$ に一意に決まります。

```lean
example (outgoing requiredFlux T B : ℝ)
    (hOut : 0 < outgoing) (hT : 0 < T) (hReq : 0 < requiredFlux) :
    escapingFlux outgoing T B = requiredFlux ↔
      B = emissionBarrier outgoing T requiredFlux :=
  escapingFlux_eq_iff B hOut hT hReq
```

<details>
<summary>導出</summary>

流束の等式を $e^{-B/T}=\Gamma_{\mathrm{req}}/\Gamma_{\mathrm{out}}$ に直します。右辺は $e^{-\log(\Gamma_{\mathrm{out}}/\Gamma_{\mathrm{req}})}$ に等しいため、指数関数の単射性から障壁が決まります。逆向きはその障壁を流束式へ代入します。

</details>

### 非負の障壁が存在する条件

同じ正値条件のもとで、$B\ge0$ の障壁が存在することと、必要な流束が総放出流束以下であることは同値です。等号では $B=0$ です。

```lean
example (outgoing requiredFlux T : ℝ)
    (hOut : 0 < outgoing) (hT : 0 < T) (hReq : 0 < requiredFlux) :
    (∃ B, 0 ≤ B ∧ escapingFlux outgoing T B = requiredFlux) ↔ requiredFlux ≤ outgoing :=
  exists_barrier_iff hOut hT hReq
```

<details>
<summary>導出</summary>

$B\ge0$ なら $e^{-B/T}\le1$ です。逆に $\Gamma_{\mathrm{req}}\le\Gamma_{\mathrm{out}}$ なら、前節の対数の引数が $1$ 以上になるため、求めた障壁は非負です。

</details>

### 実効放出温度

正の必要流束を満たす障壁では、`classify_branch` が用いる $\Gamma_{\mathrm{req}}/g(B)$ は放出源の温度 $T$ に等しくなります。

```lean
example (outgoing requiredFlux T B : ℝ) (hT : 0 < T) (hReq : 0 < requiredFlux)
    (hFlux : escapingFlux outgoing T B = requiredFlux) :
    requiredFlux / differentialFlux outgoing T B = T :=
  effectiveTemperature_eq hT hReq hFlux
```

<details>
<summary>導出</summary>

スペクトルと脱出流束は同じ指数因子を含むので、$g(B)=\Gamma_{\mathrm{esc}}/T=\Gamma_{\mathrm{req}}/T$ です。

</details>

## 谷底を通過する粒子

遠方の電位を $0$、谷底の電位を $-d$ [V] とします。$v_*=\sqrt{2e/m_e}$、$w=|v_z|/v_*$ とし、位相空間密度は $w$ あたりで表します。$w^2$ は法線運動エネルギー [eV] です。電子では 1 V の電位差が 1 eV のエネルギー差に対応するので、エネルギー式にも $d$ の数値を使います。背景はドリフトのない単一の Maxwell 分布です。背景温度を $T_e$、放出温度を $T_{\mathrm{em}}$ と書きます。

### 片側 Maxwell 分布の積分

速度ゼロでの位相空間密度が $A$ の片側 Maxwell 分布 $A e^{-w^2/T}$ は、積分すると数密度 $A\sqrt{\pi T}/2$ を与えます。

```lean
example (A T : ℝ) (hT : 0 < T) :
    (∫ w in Ioi (0 : ℝ), halfMaxwellian A T w) = A * (Real.sqrt (Real.pi * T) / 2) :=
  integral_halfMaxwellian A hT
```

<details>
<summary>導出</summary>

半直線上のガウス積分 $\int_0^\infty e^{-b w^2}\,dw=\sqrt{\pi/b}/2$ に $b=1/T$ を代入します。Lean では Mathlib の `integral_gaussian_Ioi` を使います。

</details>

### 背景電子の谷底分布

遠方の全密度を $n_\infty$ とします。谷底を通過する背景電子の分布は片側 Maxwell 形を保ち、速度ゼロの値は $A_{\mathrm{bg}}=n_\infty e^{-d/T_e}/\sqrt{\pi T_e}$ です。

```lean
example (nInf Te d : ℝ) (hd : 0 ≤ d) :
    passingBackgroundPhase nInf Te d =
      halfMaxwellian (nInf / Real.sqrt (Real.pi * Te) * Real.exp (-d / Te)) Te :=
  passingBackgroundPhase_eq nInf Te hd
```

<details>
<summary>導出</summary>

谷底の $w$ に対応する遠方の換算速度は $\sqrt{w^2+d}$ です。これを遠方分布に代入すると、指数部分は $e^{-(w^2+d)/T_e}=e^{-d/T_e}e^{-w^2/T_e}$ になります。

</details>

### 通過する背景電子の数密度

$T_e>0$、$d\ge0$ のとき、谷底を通過する背景電子の数密度は $n_{\mathrm{bg},m}=n_\infty e^{-d/T_e}/2$ です。

```lean
example (nInf Te d : ℝ) (hTe : 0 < Te) (hd : 0 ≤ d) :
    (∫ w in Ioi (0 : ℝ), passingBackgroundPhase nInf Te d w) =
      nInf / 2 * Real.exp (-d / Te) :=
  passingBackgroundDensity nInf hTe hd
```

<details>
<summary>導出</summary>

片側 Maxwell 分布の積分に $A=A_{\mathrm{bg}}$ を入れると、遠方分布の規格化 $\sqrt{\pi T_e}$ が相殺されます。

</details>

### 放出電子の谷底分布

半 Maxwell 放出が必要流束 $\Gamma_{\mathrm{req}}$ を満たすと、谷底分布は片側 Maxwell 形になり、速度ゼロの値は $A_{\mathrm{em}}=2\Gamma_{\mathrm{req}}/(v_*T_{\mathrm{em}})$ です。

```lean
example (outgoing requiredFlux Tem vStar B : ℝ)
    (hFlux : escapingFlux outgoing Tem B = requiredFlux) :
    passingEmissionPhase outgoing Tem vStar B =
      halfMaxwellian (2 / vStar * (requiredFlux / Tem)) Tem :=
  passingEmissionPhase_eq vStar hFlux
```

<details>
<summary>導出</summary>

壁での換算速度を $u>0$ とすると $K=u^2$ なので、エネルギーで表した流束は $g(K)\,dK=2u g(u^2)\,du$ です。速度で表した同じ流束は $v_*u F(u)\,du$ なので、壁での位相空間密度は $F(u)=2g(u^2)/v_*$ になります。

谷底の $w$ に対応する壁での法線エネルギーは $B+w^2$ です。軌道に沿って $F$ を運ぶと谷底の分布は $(2/v_*)g(B+w^2)$ になります。この分布を $w=0$ まで連続に延長し、指数関数を分けると $\Gamma_{\mathrm{out}}e^{-B/T_{\mathrm{em}}}$ を $\Gamma_{\mathrm{req}}$ に置き換えられます。

</details>

### 通過する放出電子の数密度

$T_{\mathrm{em}}>0$、$v_*>0$ のとき、放出電子の通過密度は $n_{\mathrm{em},m}=(\Gamma_{\mathrm{req}}/v_*)\sqrt{\pi/T_{\mathrm{em}}}$ です。

```lean
example (outgoing requiredFlux Tem vStar B : ℝ) (hTem : 0 < Tem) (hv : 0 < vStar)
    (hFlux : escapingFlux outgoing Tem B = requiredFlux) :
    (∫ w in Ioi (0 : ℝ), passingEmissionPhase outgoing Tem vStar B w) =
      requiredFlux / vStar * Real.sqrt (Real.pi / Tem) :=
  passingEmissionDensity hTem hFlux hv
```

<details>
<summary>導出</summary>

片側 Maxwell 分布の積分に $A=A_{\mathrm{em}}$ を代入し、$\sqrt{\pi T_{\mathrm{em}}}=T_{\mathrm{em}}\sqrt{\pi/T_{\mathrm{em}}}$ を使います。

</details>

## 局所分岐の判定量

### 位相空間密度比の密度・温度表示

両集団が片側 Maxwell 形で、両温度と背景密度が正なら、速度ゼロでの比は $R=(n_{\mathrm{em},m}/n_{\mathrm{bg},m})\sqrt{T_e/T_{\mathrm{em}}}$ です。

```lean
example (Aem Abg Tem Te : ℝ) (hAbg : 0 < Abg) (hTem : 0 < Tem) (hTe : 0 < Te) :
    halfMaxwellian Aem Tem 0 / halfMaxwellian Abg Te 0 =
      ((∫ w in Ioi (0 : ℝ), halfMaxwellian Aem Tem w) /
        (∫ w in Ioi (0 : ℝ), halfMaxwellian Abg Te w)) * Real.sqrt (Te / Tem) :=
  halfMaxwellian_phaseRatio Aem hAbg hTem hTe
```

<details>
<summary>導出</summary>

各集団で $A=2n/\sqrt{\pi T}$ と書けるので、$A_{\mathrm{em}}/A_{\mathrm{bg}}$ を取ると共通係数が消え、温度の比が残ります。

</details>

### $R>1$ と等価な密度の条件

$R>1$ は $n_{\mathrm{bg},m}<n_{\mathrm{em},m}\sqrt{T_e/T_{\mathrm{em}}}$ と同値です。例えば両集団の数密度が同じ正値なら、放出電子の方が低温のときに $R>1$ です。

```lean
example (Aem Abg Tem Te : ℝ) (hAbg : 0 < Abg) (hTem : 0 < Tem) (hTe : 0 < Te) :
    1 < halfMaxwellian Aem Tem 0 / halfMaxwellian Abg Te 0 ↔
      (∫ w in Ioi (0 : ℝ), halfMaxwellian Abg Te w) <
        (∫ w in Ioi (0 : ℝ), halfMaxwellian Aem Tem w) * Real.sqrt (Te / Tem) :=
  halfMaxwellian_phaseRatio_gt_one_iff Aem hAbg hTem hTe
```

<details>
<summary>導出</summary>

前節の比を使い、不等式の両辺に正の $n_{\mathrm{bg},m}$ を掛けます。

</details>

### 総放出流束に対する不変性

候補深さ $d$ で零電流に必要な流束は $\Gamma_{\mathrm{req}}=\Gamma_{e,\mathrm{in}}(d)-\Gamma_i$ です。背景、イオン、放出温度を固定し、この流束を満たす非負の障壁がそれぞれ存在するなら、総放出流束を変えても中性残差 $n_{\mathrm{bg},m}+n_{\mathrm{em},m}-n_i(-d)$ と $R$ は同じです。両方の総放出流束で許容される候補深さで、固定した任意の背景分布に対して成り立ちます。$R$ の評価には背景の位相空間密度が速度ゼロで正であることが必要です。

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

<details>
<summary>導出</summary>

二つの放出源の谷底分布を、同じ $\Gamma_{\mathrm{req}}$ と $T_{\mathrm{em}}$ をもつ片側 Maxwell 分布に置き換えます。分布全体が一致するので、積分した通過密度も速度ゼロの評価値も一致します。総放出流束は障壁の式と、各候補深さで必要な流束を供給できるかの判定に現れます。

</details>
