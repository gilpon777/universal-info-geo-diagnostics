# v187: ChatGPT・Claude v184–v186査読の検証

BOSSは注入・幾何のみ。ACT κ未開封、Planck BOSS κ再測定なし。NSA Planck（開封済み）の低l・高l相関のみ実マップ使用。有意度・p値換算なし。凍結v4・13件不変。実行マニフェスト `v187_manifest.json`。

## 1. 公式対近似フットプリント（150スタック×3 seed）

- 公式（和集合）t中心帯 平均 -19.66 ± seed sd 0.13 ×10⁻⁴（seed別 [-19.62, -19.56, -19.81]）
- 近似（v183）t中心帯 平均 -18.72 ± 0.09（seed別 [-18.62, -18.78, -18.76]）
- v184の20スタック値 −20.56/−17.81 との比較は上記。

## 2. 4系統別対照（所属系統のフットプリント内から抽出）

- ACT253 構成 {'CMASS North': 72, 'CMASS South': 99, 'LOWZ North': 22, 'LOWZ South': 60}
- ACT253 t 別系統 [-19.19, -18.45, -16.90, -14.45, -1.07, 8.24, 3.82] / 和集合 [-19.62, -18.76, -17.18, -14.68, -1.16, 8.30, 3.95] ×10⁻⁴
- ACT253 棄却率 別系統 0.744（系統別 {'CMASS North': 0.846, 'CMASS South': 0.568, 'LOWZ North': 0.873, 'LOWZ South': 0.488}）
- Planck673 構成 {'CMASS North': 362, 'CMASS South': 75, 'LOWZ North': 188, 'LOWZ South': 48}（注入tのみ）
- Planck673 t 別系統 [-26.10, -25.26, -23.24, -20.28, -4.76, 6.92, 3.31] / 和集合 [-26.73, -25.87, -23.85, -20.88, -5.30, 6.50, 3.01] ×10⁻⁴
- ACT253 CMASS North: n=72 t中心 -14.76（和集合 -10.36）
- ACT253 CMASS South: n=99 t中心 -27.66（和集合 -30.55）
- ACT253 LOWZ North: n=22 t中心 -1.05（和集合 -1.26）
- ACT253 LOWZ South: n=60 t中心 -18.75（和集合 -21.04）

## 3. MANGLE .ply（部分除外）

- acceptance_boss_geometry: 33072 polygons、候補内側率 0.9916、ボイド中心内側率 1.0000
- excl_centerpost: 3003 polygons、候補内側率 0.0003、ボイド中心内側率 0.0024
- excl_bright_object: 425 polygons、候補内側率 0.0021、ボイド中心内側率 0.0008
- excl_badfield_postprocess: 3511 polygons、候補内側率 0.0003、ボイド中心内側率 0.0008
- excl_collision_priority: 125672 polygons、候補内側率 0.0093、ボイド中心内側率 0.0073
- excl_allsky_bright_star: 170041 polygons、候補内側率 0.0009、ボイド中心内側率 0.0000
- 未解析: badfield unphot 1,292,937 polygons（452MB）。452MB text, 1.29M polygons; parsing+pairing in this round infeasible within runtime/memory budget. Parsed set is therefore a partial exclusion (acceptance upper bound). Note some .ply header counts exceed parsed polygon lines (e.g. allsky bright star header 2340757 vs 170041 parsed); parsed counts reported per file. pymangle not used.
- 候補受入率（部分マスク） 0.9787、画素被覆率中央値 1.000
- ACT253 t中心 占有画素 -19.62 / MANGLE棄却 -19.15 / 被覆率重み -20.26 ×10⁻⁴
- 壁帯漏れ（対照スタック帯4–6）占有 [-1.26, -1.12, -1.09] / MANGLE棄却 [-1.45, -1.20, -1.20] / 被覆率重み [-1.01, -1.00, -1.06] ×10⁻⁴

## 4. 交差共分散の上限（v184形式SEからの換算、近似）

- Var_real≈0.0548、Var_ctrl_mean≈0.000414、交差項最大（ρ=1）0.0095（分散の17.3%）
- SE範囲 ρ=±1: [0.214, 0.254]、ρ=0.1/0.3でSE変化 0.9%/2.6%
- C_d=C_real+C_ctrl-2C_cross; v184 two covariances set C_cross=0 implicitly. Control-mean variance is ~1/150 of single-stack variance, so even rho=1 bounds SE shift; realistic rho<<1 (controls spread over footprint, shared modes mainly low-l). Formal SE remains not a determined measurement error.

## 5. 低l寄与のパーセンタイル（位相ランダム化、記述）

- pr3_mv: 観測 2≤l<10 -4.0 ×10⁻⁴、sim sd 130.2、|sim|≤|観測| 割合 0.017（n=20000）。l<2寄与 0.8 は別項。
- pr4_mv: 観測 2≤l<10 -0.8 ×10⁻⁴、sim sd 121.9、|sim|≤|観測| 割合 0.004（n=20000）。l<2寄与 1.1 は別項。
- PR3/PR4は同一データで独立2例ではない。有意度に換算しない。

## 6. PR3/PR4 高l（l≥10）相関

- マップ相関（共通マスク） 0.917
- band0ボイド値相関 全441 0.934 / S11 0.948 / 残り 0.896
- 群差band0 {'pr3_mv': 104.70307921259342, 'pr4_mv': 97.49259179352768}
- PR3/PR4 same underlying data (2018-like); high correlation is expected and is not independent replication.

## 7. 1.45倍機構の直接前向き計算

- 内側帯0–3 比 [1.443, 1.449, 1.455, 1.494]（v183観測 [1.434, 1.435, 1.438, 1.472]、pref×θ層別予測 1.386）
- direct forward includes profile/theta/smoothing/neighbour overlap; Monte Carlo over 150 stacks.

## 注意

- BOSS: injection/geometry only; ACT kappa not opened; Planck BOSS kappa not re-measured
- geometric uniform = uniform in NSIDE256 occupancy pixels (per-system or union as labelled)
- MANGLE exclusion set partial (see not_parsed); acceptance upper bound
- coverage-fraction per NSIDE256 pixel from 60k candidates is sparse (only 7 pixels with >=5 candidates); coverage-weighted t is weight-noise dominated and not reliable - mangle-rejection t is the usable comparison
- official-vs-approx centre diff at 150 stacks is ~0.94 x1e-4 (~5%), smaller than v184 20-stack diff 2.74 (~15%): 20-stack comparison was noise-inflated
- t = injection expected diff (real-control), not a test statistic
- low-l percentile descriptive under phase randomization; no significance conversion
- PR3/PR4 same data; correlation not independent replication
- 実行時間 1034秒。
