# イオン流体

<a id="イオン"></a>

イオンは粒子数流束 $`n_i u_i = n_{i\infty} u_{i\infty}`$ を保存する 1 次元流体として扱います。上流の法線運動エネルギー $`K = m_i u_{i\infty}^2 / (2e)`$ [eV]、圧力エネルギー $`\alpha =`$ `ion_pressure_factor` $`\times T_i`$ [eV]、密度比 $`r = n_i / n_{i\infty}`$ とすると、連続の式と圧力項を含む運動方程式の積分は（Sana & Mishra 2026, Eq. 17 に従い圧力係数を一定として）

```math
K\left(\frac{1}{r^2} - 1\right) + \alpha \ln r + \phi = 0
```

となります。

- **超音速入口条件**：上流で $`2K > \alpha`$（イオン入口速度がイオン熱音速より速い）を満たす必要があります。解には上流 $`r = 1`$（$`\phi = 0`$）から連続につながる超音速側の枝を用います。
- **冷たいイオンの極限**（$`T_i = 0`$）：$`\alpha = 0`$ となり、冷たいビームの式 $`r = (1 - \phi/K)^{-1/2}`$ に一致します。
- **イオンが越えられる最大電位（臨界電位）**：

```math
\phi_{\mathrm{crit}} = \begin{cases}
K - \frac{\alpha}{2} - \frac{\alpha}{2}\ln\!\left(\frac{2K}{\alpha}\right) & (\alpha > 0) \\
K & (\alpha = 0)
\end{cases}
```

- **VDF に関する注意**：このモデルは密度の流体閉じ方であり、温かいイオン（$`T_i > 0`$）の速度分布は定義しません。Python の `SheathProfile.vdf` でイオン VDF を取得できるのは冷たいイオンのみです。
- 密度比 $`r`$ と臨界電位 $`\phi_{\mathrm{crit}}`$ は、Fortran・Python ともに公開関数 `ion_density_ratio` / `ion_critical_potential` で直接評価できます（[Fortran API](../../fortran-api.md#補助関数と定数) / [Python API](../../python-api.md#補助関数とコマンドライン)）。

---
