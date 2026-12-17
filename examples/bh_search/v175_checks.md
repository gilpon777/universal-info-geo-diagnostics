# v175: Claude v173–v174・ChatGPT v173–v174-A査読の検証

共有なし。κ有意度・p値は出さない（形式SE・回転・ブロック分布は記述的参考値、多重性未補正）。凍結規則v4・13件ラベル不変。BOSSのκは読んでいない。

## 1. gate（v173再現）
- pr3_mv: band0平均 S7/S11/残り = 196.7/248.2/146.7×10⁻⁴、S11−残り 101.5×10⁻⁴（v173丸め値との最大差 0.04）。
- pr4_mv: band0平均 S7/S11/残り = 187.0/236.7/139.0×10⁻⁴、S11−残り 97.7×10⁻⁴（v173丸め値との最大差 0.05）。

## 2. dat / mf / dat−mf 分解（band0 S11−残り、×10⁻⁴）

| マップ | dat | mf | dat−mf | 線形性残差max（S7） |
|---|---|---|---|---|
| pr3_mv | 101.2 | -0.3 | 101.5 | 1.88e-12 |
| pr4_mv | 98.9 | 1.1 | 97.7 | 1.82e-12 |
| pr4_tt | 82.9 | -2.9 | 85.8 | 2.27e-12 |
| pr4_pp | 14.3 | 15.3 | -1.0 | 7.05e-12 |
mfはレンズ再構成の平均場で独立な空信号ではない。分解は診断用で、dat−mfが測定量。

## 3. θ・アパーチャー（ChatGPT最優先）

### θ三分位内 S11−残り（band0、×10⁻⁴）

| 三分位 | n（S11/残り） | θ中央値 S11/残り（°） | PR3差 | PR4差 |
|---|---|---|---|---|
| 0 | 82（52/30） | 2.95/2.94 | 194.2 | 191.1 |
| 1 | 81（46/35） | 4.24/4.37 | 38.9 | 47.2 |
| 2 | 81（22/59） | 6.29/8.25 | 89.2 | 56.1 |
- 共通θ支持 [2.23, 8.77]°: S11 120件・残り 100件、PR3差 109.8、PR4差 103.8×10⁻⁴。
- pr3_mv 共変量回帰 group係数: groupのみ 101.5、+θ,z,|b|,境界距離 97.0（形式SE 46.3）、+logθ版 95.4×10⁻⁴。
- pr4_mv 共変量回帰 group係数: groupのみ 97.7、+θ,z,|b|,境界距離 89.3（形式SE 45.8）、+logθ版 85.7×10⁻⁴。
- マッチド比較（貪欲NN、置換なし）: 120ペア、標準化距離中央値 1.10。ペア差平均 PR3 99.9、PR4 95.4×10⁻⁴。
  θの標準化平均差はマッチ前 -0.78 → 後 -0.74（他共変量はJSON）。S11全120件を残り124件から120件と組にするため重なりが乏しく、バランスはほとんど改善しない。マッチド差はθ調整の証拠としては弱い。

### 固定角度アパーチャー S11−残り（×10⁻⁴）

| 半径 | PR3 | PR4 |
|---|---|---|
| 0.125θ（従来） | 101.5 | 97.7 |
| 0.375° | 93.8 | 94.8 |
| 0.475° | 78.8 | 81.8 |
| 0.5° | 78.0 | 81.6 |
| 0.66° | 58.6 | 63.9 |
| 0.75° | 43.0 | 50.8 |
- forward beam（同一テンプレート、pref=S7中央値固定、0.5°FWHM）: θ=3.80° disc平均 -3.28、θ=5.28° -3.29、θ・アパーチャーのみによる予測差 0.01×10⁻⁴（観測PR3 101.5×10⁻⁴、これだけで説明するのに必要なテンプレート振幅比 10162.9）。
- 定数場ではアパーチャー差は0。二次場 κ=c·r² では差/単位c = -0.105、観測を説明する c = -967×10⁻⁴/deg²（負＝中心ピーク型）。

## 4. B3 自己/他ボイド分解（A=1同時注入、band0群平均×10⁻⁴）

| 成分 | S11 | 残り | S11−残り |
|---|---|---|---|
| 入力（解析・未平滑） | -3.59 | -3.66 | 0.07 |
| 自己（演算子適用） | -3.57 | -3.64 | 0.08 |
| 他ボイド | -0.87 | -2.86 | 1.98 |
| 合計 | -4.44 | -6.50 | 2.06 |
- S11: total/input 1.24、self/input 0.99、other/input 0.24。
- remainder: total/input 1.78、self/input 1.00、other/input 0.78。
- 訂正: v173の1.24/1.78は total/input であり、パイプライン回収率ではない。
- 厳密な単独注入12件 vs 平坦空自己演算子: 差平均 0.00、sd 0.00、範囲 [0.00, 0.00]×10⁻⁴。
- Claude期待値確認: A=1合計注入のS11−残り 2.06×10⁻⁴、観測/これ = 49.2（テンプレート形状・振幅差解釈の留保つき、JSON参照）。

## 5. 較正（記述のみ）
- 経度回転 pr3_mv: 差分布 平均 2.1、sd 39.8、範囲 [-91.2, 110.7]×10⁻⁴、観測 101.5×10⁻⁴、|差|≥|観測| のシフト割合（記述） 0.01。有限件数 S11 [108, 120]、残り [99, 124]。
- 経度回転 pr4_mv: 差分布 平均 5.4、sd 37.2、範囲 [-97.9, 78.4]×10⁻⁴、観測 97.7×10⁻⁴、|差|≥|観測| のシフト割合（記述） 0.01。有限件数 S11 [108, 120]、残り [99, 124]。
- ブロックブートストラップ NSIDE2（占有ブロック13、B=2000）pr3_mv: 差 平均 101.5 sd 37.9、調整後group係数 平均 102.6 sd 43.9×10⁻⁴。
- ブロックブートストラップ NSIDE2（占有ブロック13、B=2000）pr4_mv: 差 平均 96.7 sd 42.5、調整後group係数 平均 94.8 sd 50.4×10⁻⁴。
- ブロックブートストラップ NSIDE4（占有ブロック37、B=2000）pr3_mv: 差 平均 99.9 sd 40.2、調整後group係数 平均 97.2 sd 46.7×10⁻⁴。
- ブロックブートストラップ NSIDE4（占有ブロック37、B=2000）pr4_mv: 差 平均 96.2 sd 41.6、調整後group係数 平均 89.7 sd 47.5×10⁻⁴。
回転シフトは互いに相関しマスク相対位置も変わる。ブロックはブロック内相関のみ。どちらもp値・σには変換しない。

## 6. ACT照合（S7内ACT中心有効サブセット）
- n=44（S11 15/残り 29）。ACT alm非有限モード 3個を0置換。フィルター未forward。
- act_band0: S11−残り 117.8×10⁻⁴（n 15/29）。
- act_fixed_radius_0p5deg: S11−残り 136.9×10⁻⁴（n 15/29）。
- pr3_mv_band0_same_subset: S11−残り 164.5×10⁻⁴（n 15/29）。
- pr3_mv_fixed_radius_0p5deg_same_subset: S11−残り 172.7×10⁻⁴（n 15/29）。
- pr4_mv_band0_same_subset: S11−残り 151.5×10⁻⁴（n 15/29）。
- pr4_mv_fixed_radius_0p5deg_same_subset: S11−残り 171.4×10⁻⁴（n 15/29）。
サブセットは小さく構成もS7全体と異なる。群差の独立確認とは言わない。

## 7. コード修正
- input_sha256にPR3 MV・PR4 MV/TT/PPのdat+mf双方、マスク、ACT alm/mask4096/mask npz/filter、ボイドカタログ、Roman ASDF、v174 JSONを記録（JSON）。
- native NSIDE256 pr3_mv: 入力lmax767差 105.0、lmax1024差 105.1×10⁻⁴（差 0.0）。
- native NSIDE256 pr4_mv: 入力lmax767差 100.4、lmax1024差 105.0×10⁻⁴（差 4.6）。

## 8. Roman（v174）訂正とσスケーリング
- 訂正: v174 FIM本計算・主S/N表は1%シナリオ（実測下限と混同上限で挟んだ参考値）であり、実測σのFIMではない。
- static_1epoch（非零1/7）: errprop_lower σ=0.322% 固有値倍率 9.64 r_eff 1.0000; assumed_1pct σ=1.000% 固有値倍率 1.00 r_eff 1.0000; confusion_upper σ=9.442% 固有値倍率 0.01 r_eff 1.0000。
- stack_10h（非零3/7）: errprop_lower σ=0.322% 固有値倍率 9.64 r_eff 1.0004; assumed_1pct σ=1.000% 固有値倍率 1.00 r_eff 1.0004; confusion_upper σ=9.442% 固有値倍率 0.01 r_eff 1.0004。
- season_72d_12min（非零5/7）: errprop_lower σ=0.322% 固有値倍率 9.64 r_eff 2.1560; assumed_1pct σ=1.000% 固有値倍率 1.00 r_eff 2.1560; confusion_upper σ=9.442% 固有値倍率 0.01 r_eff 2.1560。
- 一様σ変更では固有値全体が (0.01/σ)² 倍になるだけで、正規化シェア・r_eff・ランク/零空間次元は不変。r_eff不変は実測σによる独立確認ではない。

| σシナリオ | M3 u0=0.5/1.0 S/N | M10 | M30 |
|---|---|---|---|
| errprop_lower | 1548.8/173.5 | 529.6/54.2 | 184.0/18.3 |
| assumed_1pct | 498.8/55.9 | 170.6/17.5 | 59.3/5.9 |
| confusion_upper | 52.8/5.9 | 18.1/1.8 | 6.3/0.6 |
- toy u0max（S/N=5、M3）: 下限σ 2.33、1% 1.86、上限σ 1.06（格子内: False/True/True）。イベント率は未モデル化で、Claudeのイベント数倍率0.5–1.35は採用しない。
- toy u0max（S/N=5、M10）: 下限σ 1.84、1% 1.41、上限σ 0.78（格子内: True/True/True）。イベント率は未モデル化で、Claudeのイベント数倍率0.5–1.35は採用しない。
- toy u0max（S/N=5、M30）: 下限σ 1.42、1% 1.05、上限σ 0.55（格子内: True/True/True）。イベント率は未モデル化で、Claudeのイベント数倍率0.5–1.35は採用しない。
- ASDF dq/dq2: dq==0割合 0.9739、dq2==0割合 1.0000、両方0 0.9739、dq==0かつdq2≠0 0.0000。フラグ意味は定義出典未確認のため主張しない（v174はdq==0のみ使用、dq2未使用）。
- 次の一手は同一視野・同一星の複数エポック差分測光（混雑度/背景別の実効σ）と人工星注入。v175では未実施。

## 読み
- θ・アパーチャー: θ三分位内のPR3差は 194.2/38.9/89.2×10⁻⁴、共変量調整後group係数 97.0、マッチドペア差 99.9、固定半径0.5°差 78.0×10⁻⁴。同一テンプレートのforward beamではθ・アパーチャーのみで 0.01×10⁻⁴しか出ず、観測101.5×10⁻⁴には振幅比10163相当が必要。つまり「同じものを違う大きさで測った」効果は、テンプレート形状の範囲では群差の主因にならない。ただし実マップの中心付近構造がテンプレートより急峻なら話は別で、二次場換算の曲率規模がその目安になる。
- dat/mf/TT/PP: dat−mf差はPR3 MV 101.5、PR4 MV 97.7、TT 85.8、PP -1.0×10⁻⁴、mf単独差はPR3 -0.3、PR4 MV 1.1×10⁻⁴でほぼ0。群差は平均場mfではなくdat側に乗っている。ただしdat自体が再構成出力なので、空側の揺らぎと再構成入力側系統の切り分けにはならない。PP差 -1.0×10⁻⁴は小さいが、PPの形式SE（差）は 89×10⁻⁴と大きく、0ともMV/TT級の差とも両立する。PPで群差が消えたとは言えない。絶対水準はTT/MVで+190〜+360×10⁻⁴、PPで約0であり、大スケールオフセットは温度側に乗る。
- B3: A=1信号で期待される群差は合計 2.06×10⁻⁴で観測の約1/49。レンズ信号そのもの（このテンプレート）では群差は説明できない。自己/他分解でv173回収比の解釈は訂正済み。
- ACTサブセット（n=44）の差は上記の通りで、件数が少なくフィルターも未forwardのため、Planck側との一致/不一致どちらも群差の独立判定には使えない。
- 回転・ブロック分布は誤差規模の目安にはなるが、相関シフト・ブロック外相関・適応的標本選択・多重性のため有意度には変換しない。残る候補はκマップ大スケール構造の揺らぎ（標本構成と結びついた形）と再構成段階系統で、切り分けはシミュレーション零分布（ACT 400 sims等）か新規標本の事前固定設計が要る。
- Roman: 1%シナリオ表記に訂正。σが下限〜上限で動いても零空間・r_effは不変で、測光だけでは質量が決まらない結論は変わらない。実効σの確定には複数エポック差分測光が要る。

## 注意
- formal SEs assume independent voids; spatial overlap/correlation not included
- S7/S11 are adaptive exploratory samples, not pre-registered; multiplicity uncorrected; no significance or p-value claimed
- mf is the lensing mean field; dat/mf decomposition is diagnostic only and mf is not an independent sky signal
- PR4 here is 2018-like (NPIPE) MV/TT/PP, not noise-independent of PR3 and not the main GMV product
- rotation shifts are correlated and change centre positions relative to the mask footprint; not a simulation null
- block bootstrap captures only correlations within block size; longer-range structure not captured
- ACT filter not forward-modelled; ACT subset composition differs from S7; not independent confirmation
- flat-sky Gaussian self operator approximates harmonic smoothing/pixelisation; validated on exact isolated subset only
- template amplitude ratios are scale comparisons under the assumed template shape, not fitted amplitudes
- Roman u0max values are toy interpolations; event rate unmodelled; no event-count factor endorsed
- BOSS kappa not read; frozen rules v4 and 13 labels unchanged
- 実行時間 173秒。
