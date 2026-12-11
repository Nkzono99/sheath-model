# 物理解の判定条件

<a id="物理解の判定"></a>

代数方程式が収束しただけでは解として採用しません。3 つの閉じ方と静的評価は共通の判定処理を使い、次の **4 条件すべて** を満たす根だけを物理解として返します。

1. **イオンの到達**：経路上の最大電位がイオン臨界電位 $`\phi_{\mathrm{crit}}`$ 以下であること。
2. **全域で実数の電場**（$`E^2 \ge 0`$）：電位経路に沿った Poisson 一次積分が非負であること。

```math
E^2(\phi) = \begin{cases}
-\frac{2}{\varepsilon_0}\int_{\phi_m}^{\phi} \rho(\phi')\,d\phi' & (\text{Type A: lower / upper}) \\
\frac{2}{\varepsilon_0}\int_{\phi}^{0} \rho(\phi')\,d\phi' & (\text{Type B / C})
\end{cases}
```

   Type A は上流端（$`\phi = 0`$）で $`E^2(0) = 0`$（接続条件）も必要です。
3. **Type B の上流漸近条件**：Type B の上流近傍（$`\phi \to 0^+`$）では $`\rho/e = C\sqrt{\phi} + \cdots`$ と展開され、$`C > 0`$ だと上流のごく近傍で $`E^2 < 0`$ になります。有限点の評価で見逃さないよう、解析係数 $`C \le 0`$ を検査します。
   - **Maxwell 源**：

```math
C = \frac{N_e e^{-u^2}}{\sqrt{\pi T_e}} - \frac{N_{\mathrm{em}} e^{-\phi_H / T_{\mathrm{em}}}}{\sqrt{\pi T_{\mathrm{em}}}}
```

   - **bin 源**：後半の放出電子項を $`2(2 g_{\mathrm{left}} - g_{\mathrm{right}}) / v_*`$ に置き換えます（$`\phi_H`$ が bin 端に一致するときは左右の微分数流束を区別します）。
4. **正ドリフトの Type A / C**：次節の条件付き受理を有効にしない限り、$`u > 0`$ の Type A と Type C は棄却します。

判定は有限個の経路点での数値評価と漸近式に基づいており、任意のパラメータに対する存在定理ではありません。物理条件で棄却された場合は `SHEATH_NO_PHYSICAL_SOLUTION`、数値探索や積分の失敗は `SHEATH_NUMERICAL_FAILURE` になります。

---
