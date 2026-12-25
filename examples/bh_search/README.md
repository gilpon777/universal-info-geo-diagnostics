> **初見の方はまず [SUMMARY.md](SUMMARY.md) をお読みください。** 研究全体の纏めと目次があります。

# 天の川銀河のブラックホール探索 — 観測検証の実例集

情報幾何診断フレームワーク (universal-info-geo-diagnostics v3) と
公開アーカイブデータを、天の川銀河内のブラックホール (BH) 探索という
一つの問いに適用した実例集。「どのチャンネルで、どこまで見えるか」を
数値で示し、**null (不検出) は感度の上限として返す**ことを全編の
作法とした。観測計画の事前検証と、既存データの再走査の雛形として
使えることを意図している。

## コード一覧

| ファイル | 問い | 入力 |
|---|---|---|
| `code/bh_search.py` | 休眠 BH 候補の追観測 (視線速度) は何夜・どの位相に配るべきか | v3 FIM、Gaia BH1 型の軌道モデル |
| `code/gamma_scan.py` | ガンマ線で静かな BH はどこまで見えるか | Fermi-LAT 級の感度 |
| `code/wavelength_sweep.py` | 波長を変えると検出限界はどう動くか | A0620-00 (1.06 kpc) の実測フラックス |
| `code/wavelength_bh.py` | BH 連星の SED 成分はどのバンドで切り分けられるか | v3 FIM、22 バンド×5 成分 |
| `code/xray_scan.py` | X 線カタログ走査は既知 BH を回収できるか | BlackCAT 73 件 × eRASS1 実カタログ |
| `code/residual_scan.py` | 星の「位置のエラー」の尾に既知 BH はいるか | Gaia DR3 実カタログ (RUWE) |
| `code/image_points.py` 他 | 集約画像 1 枚に点抽出を当てると何が測れるか | DECaPS2 実画像 × Gaia DR3 |

全テスト (`code/test_*.py`) 通過済み。数値は `results/numbers/`、
報告書は `results/reports/`、図は `results/figures/`。

## 結果の表

### 1. 波長掃引 — 静かな BH (A0620-00 型) の検出限界距離

| バンド | チャンネル | 限界距離 |
|---|---|---|
| ガンマ線 (Fermi-LAT) | 降着の光 | 173 pc |
| X 線 (eROSITA) | 降着の光 | 703 pc |
| 紫外 (GALEX 級) | 伴星+円盤 | 581 pc |
| 可視 (Gaia 位置測定) | 伴星の力学 | 8,000 pc |
| 近赤外 | 伴星の力学 | 15,000 pc |
| 中間赤外 (WISE) | 伴星 (暗い) | 1,836 pc |
| サブミリ (ALMA) | ジェットの裾 | 1,676 pc |
| 電波 (VLA 級) | ジェット | 2,370 pc |

窓は 3 つ: X 線 (降着)、可視・近赤外 (伴星の力学)、電波 (ジェット)。

### 2. ガンマ線の限界 (銀河面 / 高銀緯)

| 状態 | 光度 (erg/s) | 限界距離 |
|---|---|---|
| アウトバースト中のマイクロクエーサー | 3×10³⁶ | 28.9 / 91.4 kpc |
| 静穏時の降着連星 | 3×10³² | 289 / 914 pc |
| 孤立 BH・ISM 降着 (楽観) | 10³⁰ | 17 / 53 pc |
| 孤立 BH・ISM 降着 (典型) | 10²⁸ | 1.7 / 5.3 pc |
| 休眠 (Gaia BH 型) | 0 | 0 — 原理的に見えない |

### 3. 追観測の配分 (FIM 貪欲 vs 一様配置、視線速度 σ_K)

| 夜数 N | 貪欲 | 一様 | ランダム | 利得 |
|---|---|---|---|---|
| 4 | 0.18 km/s | 1.12 | 26.4 | 6.3× |
| 6 | 0.16 | 0.59 | 9.8 | 3.7× |
| 8 | 0.12 | 0.28 | 5.0 | 2.2× |

貪欲は近点通過の位相に観測を集める。N=6 で質量関数が約 1% まで締まる。

### 4. 波長選択 BH 版 (v3、SED 成分分解)

| | 静穏時 (A0620 型) | ハード状態 (GX 339-4 型) |
|---|---|---|
| Scaled r_eff | 3.29 / 6 | 3.06 / 6 |
| 貪欲の順位 | 550nm → 2.2µm → 150MHz → NUV → X 0.5keV | 440nm → 150MHz → 900nm → 3.6µm → X 0.5keV |
| 伴星 σ (ln 振幅) | 0.029 | 0.162 |
| 円盤 σ | 0.089 | 0.046 |
| 輝点 σ | 0.232 | 0.356 |
| ジェット σ | 0.061 | 0.053 |
| コロナ σ | 0.146 | 0.145 |

最強の縮退は両状態とも円盤×輝点 (−0.75 / −0.79): 光学の余分な光は
測光だけでは分けられず、変動という別の観測が要る。方向 SNR が 1 を
超えるのは 6 方向中 3 つ — 同種のバンド追加では直らない方向がある。

### 5. X 線実カタログ走査 (eRASS1 パッチ、既知 BH での検証)

- パッチ内源 5,117 → 明るい点源 58 に既知 BH 7 件中 2 件を回収
  (MAXI J1631-479: 7.6×10⁻¹²、4U 1630-472: 4.3×10⁻¹² erg/cm²/s、
  分離 < 0.5″)
- GX 339-4 はカタログにある (5.48×10⁻¹⁰) が「拡がった源」フラグで
  点源リストから漏れる — カタログ走査の落とし穴として記録
- 未照合の明るい源は SIMBAD で全て既知の中性子星 LMXB と同定。
  例外 1 件: 1RXS J170855.6-440653 はコンパクト天体の種別が
  未分類で BlackCAT にもない
- 静穏時 BH は 10⁻¹³–10⁻¹⁴ の桁でカットの下。休眠 BH は X 線では
  原理的にゼロ — X 線走査の役割は活動中の掘り起こしと確認

### 6. 残差走査の試行 (Gaia DR3、BH1 のいる空、RUWE>5)

| 項目 | 値 |
|---|---|
| 候補数 (1 kpc 以内、G<17) | 293 |
| Gaia BH1 の RUWE 順位 | 179 位 (RUWE 7.638) |
| 軌道解 (NSS) 付き | 13 件のみ、BH1 はその中で 6 位 |
| 揺れの代理指標 (AEN/視差) での BH1 順位 | 235 位 (使い物にならない) |

RUWE は候補の「山」を作る指標で、BH を直接指す指標ではない。
質量は軌道解と追観測から来る (表 3 の仕事)。

### 7. 集約画像 1 枚の点抽出 (DECaPS2、バーデの窓、約 20 arcmin²)

| 項目 | 値 |
|---|---|
| 抽出点 | 3,284 (うち 98% が Gaia の実星と一致) |
| 位置の床 (明るい星、Gaia との散らばり) | 約 66 mas (全点では約 97 mas) |
| 回収率 | G<18: 97%、G18–19: 72%、G19–20: 12% |

BH1 の揺れ (約 2.7 mas) は床の約 1/25 — 集約画像の点同士の差分では
拾えない。回収率の崖は画像ではなく素朴な抽出器の限界 (混雑場では
背景推定が星明かりに汚染される)。公式パイプラインの同時 PSF
フィットとの差がここに出る。

### 8. 文献との照合 (齟齬の確認)

| 比較対象 | 文献の値 | 本実例集 |
|---|---|---|
| DECaPS2 公式の位置精度 (Gaia 照合) | 中心部 約100 mas / 外側 約18 mas | 実測 66–97 mas (中心部寄りの視野) — 同じ帯 |
| VVV の高精度処理 (HST 級手法) | 単一露出 約12 mas、固有運動 <1 mas/yr | 「正しい処理では床は下がる」方向と一致 |
| DECaPS2 の深さ | 単一露出 r 23.5 等、33.2 億天体 | 回収率の崖は抽出器側、と整合 |

## 動かし方

- 必要: Python 3、numpy、scipy、matplotlib
- `bh_search.py` と `wavelength_bh.py` は v3 フレームワーク
  (`universal_info_geo_diagnostics_v3.py`、本リポジトリ本体) を使う。
  環境変数 `INFO_GEO_DIAG_DIR` で場所を指定できる
- データ (`data/`): BlackCAT (VizieR J/A+A/587/A61)、eRASS1
  (J/A+A/682/A34)、Gaia DR3 (I/355) の抽出。`image_points.py` の
  入力画像は DECaPS2 ビューワの FITS カットアウト
  (RA 270.70, Dec −29.80, r バンド、取得 URL は報告書に記載)

## 限界 (正直なところ)

- 限界距離と SED テンプレートは桁の目安・代理モデル。順位と
  チャンネルの構造はその揺れでは動かないが、絶対値は較正用ではない
- FIM 診断は基準点の近傍の局所評価。状態が変われば順位は動く
  (表 4 で 2 状態を併記した理由)
- 点抽出器は意図的に素朴な実装で、混雑場の本番処理
  (同時 PSF フィット) の代替にはならない。測ったのは
  「公開データ＋素朴な道具での床」であって方法の天井ではない

## English summary

Worked examples applying an information-geometric diagnostics
framework (Fisher information, greedy observation-point selection)
plus archival-data trials to one question: how would you search for
black holes in the Milky Way, and what can each channel actually
see? Headline results: follow-up radial-velocity epochs chosen by
greedy Fisher selection beat uniform placement by 2–6× in σ_K;
a wavelength-selection version of the same framework decomposes a
BH binary SED into companion/disk/hot-spot/jet/corona and shows the
disk–hot-spot degeneracy (−0.75) is the photometric bottleneck;
real-catalog trials recover known BHs in eRASS1 X-ray data (with a
documented extended-flag pitfall), place Gaia BH1 at rank 179/293
by RUWE alone but #6 among the 13 stars with orbital solutions,
and measure a ~66 mas astrometric floor for point extraction from
a single consolidated DECaPS2 image — about 25× larger than
Gaia BH1's wobble, consistent with the survey's own published
astrometric performance. Nulls are reported as sensitivity upper
limits throughout.

Author: Kenichi Nakatani. License: see the repository root LICENSE.

---

# ファイル索引（2026-11-28 追加）

このフォルダの全ファイルの案内。ファイル自体は移動していない（固定記録と
外部からの参照リンクを壊さないため）。状態の記号: ◎ = 現行の正本、
○ = 現行の補助、記 = 記録（経緯の保存）、旧 = 旧版（後継あり）。
返信の帯は50単位（v1〜v50／v51〜v100／v101〜v150）で整理する（2026-12-11）。

## まずここ — DR4 当日の正本

| ファイル | 内容 | 状態 |
|---|---|---|
| `dr4_freeze_index_v4.md` | 第3回固定の索引（15ファイル、ハッシュ付き） | ◎ |
| `dr4_consolidated_rules.md` | 統合規則（凍結版） | ◎ |
| `dr4_apply_rules_v4.py` | 参照実装 v4（DR4 の入力はこれに適用する） | ◎ |
| `dr4_test_vectors_v4.json` | テストベクトル v4 | ◎ |
| `dr4_dryrun_v4.py` / `dr4_dryrun_v4_report.md` / `dr4_dryrun_v4_results.json` | ドライラン v4（130判定）とその報告・結果 | ◎ |
| `dr4_fixation_record3.md` / `dr4_fixation_record3_addendum.md` | 第3回固定の記録と追補 | 記 |

## 固定の経緯（第1回〜第3回）

| ファイル | 内容 | 状態 |
|---|---|---|
| `dr4_freeze.md` / `dr4_freeze.sha256` / `dr4_freeze.sha256.txt` | 固定の宣言とハッシュ | 記 |
| `dr4_freeze_index.md` / `dr4_freeze_index_v3.md` | 索引の旧版（v4 が現行） | 旧 |
| `dr4_fixation_record.md` / `dr4_fixation_record2.md` | 第1回・第2回固定の記録 | 記 |
| `dr4_freeze_supplement.md`〜`dr4_freeze_supplement8.md`（各 `.sha256` 共） | 追記1〜8（固定後の追加記録） | 記 |
| `dr4_freeze_supplement8_draft.md` / `dr4_freeze_supplement8_revised.md` | 追記8の下書きと改訂版 | 記 |
| `go_sign_record.md` | 段階ごとの実施許可の記録 | 記 |
| `muse_notice_2026-11-19_fixation.md` | 固定に関する通知文 | 記 |

## 判定コードと検証（DR4 判定まわり）

| ファイル | 内容 | 状態 |
|---|---|---|
| `dr4_apply_rules.py` / `_v2.py` / `_v3.py` | 参照実装の旧版（v4 が現行） | 旧 |
| `dr4_m1m2_table.py` / `.json` / `.md`、`_v2.md` / `_v3.md` / `_v4.md` / `_v4_claude.md` | M1・M2 表の生成と各版（v4 が現行） | ○ |
| `dr4_m1_reversal_check.py`、`_before_v14.txt` / `_after_v14.txt` | M1 反転境界の検査と前後の出力 | ○ |
| `dr4_dryrun.md` / `dr4_dryrun_v3.py` | ドライランの旧版 | 旧 |
| `dr4_dryrun_v4_extra.py` / `dr4_dryrun_v4_extra_results.json` | 余裕の監視＋色境界警告（記録のみ） | ○ |
| `dr4_input_adapter.py` | 入力アダプタ（Claude 作成、非凍結の補助。型の変換と減光だけの欠損写像） | ○ |
| `dr4_colour_boundary_warnings.json` | 色境界警告の記録（warnings/errors/missing） | ○ |
| `dr4_extra_execution_log_2026-11-27.txt` | 追加検証の実行ログ | 記 |
| `dr4_rule_check.py` / `.json` / `_v2.py` / `_v2.json` | 規則の自己検査（旧） | 旧 |
| `dr4_beta_scan.py` / `2.py` / `3.py` / `3.json` / `3.md` / `4.py` / `4.json` / `4.md`、`dr4_beta_scan.md` | β 走査の一連（探索的な検証） | 記 |
| `dr4_v2_adversarial.py` | v2 時点の敵対的テスト | 記 |
| `dr4_triple_search.py`、`triple_search_summary.json`、`triple_solutions_*.csv`、`triple_stability_check.md`、`triple_stability_escan.py` | 階層三重系の探索と安定性 | ○ |
| `failsafe_check.md` / `extinction_anchor_check.md` | フェイルセーフと減光アンカーの検査記録 | 記 |
| `dr4_consolidated_rules_draft.md` | 統合規則の下書き（凍結版が正本） | 旧 |

## 色調補正の検証（2026-11-25〜）

| ファイル | 内容 | 状態 |
|---|---|---|
| `colour_correction_candidates_2026-11-25.md` | 補正候補 A・B・C・D の初回メモ（B は後に誤りと判明） | 記 |
| `colour_correction_comparison_2026-11-27.md` | A と B′ の比較（末尾に訂正あり） | ○ |
| `colour_correction_audit.py` / `.json` | 監査 v1（判定入力の更新漏れあり、v2 が後継） | 旧 |
| `colour_correction_audit2.py` / `.json` | 監査 v2（完全な B′、折れ点走査） | 旧 |
| `colour_correction_audit3.py` / `.json` | 監査 v3（減光3方式の比較、境界を解いた区間分割の安定性） | 旧 |
| `colour_correction_audit4.py` / `.json` | 監査 v4（「TGE 一貫」の実態は混合 — v26 で訂正） | 旧 |
| `colour_correction_audit5.py` / `.json` | 監査 v5（経路を分離した G・T・M、アンカー統一後の M1、margin_cand を含む区間記録、実行ハッシュ付き） | 旧 |
| `extinction_discrepancy_12_memo.md` | #12 の減光3推定（GSP／MSC／TGE）の不一致の調査メモ | ○ |

## Muse 返信 — v1〜v50

| ファイル | 内容 | 状態 |
|---|---|---|
| `muse_reply_2026-11-15.md` / `_v2.md`、`muse_reply_2026-11-16.md` / `_v2.md` / `_v3.md` | 初期の返信（固定の準備期） | 記 |
| `muse_opinion_2026-11-15.md` | Muse の考察（11/15） | 記 |
| `muse_reply_2026-11-17_v4.md` / `_v4_addendum.md` / `_v5.md` | 第8ラウンド前後の裁定（表 v4 の確定など） | 記 |
| `muse_reply_2026-11-19_v6.md` / `_v7.md` | ChatGPT 第7〜9回への裁定 | 記 |
| `muse_reply_2026-11-20_v8.md` / `_v9.md` / `_v10.md` | GW 重みの二重計上の解消など | 記 |
| `muse_verification_2026-11-19_claude_code.md` | Claude のコードの検証記録 | 記 |

| `muse_reply_2026-11-20_v11.md` | ChatGPT 第12回への裁定 | 記 |
| `muse_reply_2026-11-21_v12.md` / `_v13.md` / `_v14.md` | 第13・14回への裁定（GW 帯域の訂正を含む） | 記 |
| `muse_reply_2026-11-22_v15.md` | Claude v11 への返信（量ごとの統合案） | 記 |
| `muse_reply_2026-11-22_v16.md` / `_v17.md` | 第15・16回への裁定、K′ 入力データの配置 | 記 |
| `muse_reply_2026-11-23_v18.md` | Claude v12 への返信（重み散布の再現、脆さの主因の更新） | 記 |
| `muse_reply_2026-11-25_v19.md` | 本人の判断3件の記録（統合パッケージ不採用など） | 記 |
| `muse_reply_2026-11-26_v20.md` | 第18回への裁定（候補 B の誤りの発見と B′ への訂正） | 記 |

| `muse_reply_2026-11-27_v21.md` | 第19回への実施（監査の初版） | 記 |
| `muse_reply_2026-11-27_v22.md` | 第20回への実施（幅の分解、#8 の臨界減光） | 記 |
| `muse_reply_2026-11-28_v23.md` | 第21回への裁定（「測光軸は不変」の訂正、完全 B′ の再計算） | 記 |
| `muse_reply_2026-11-28_v24.md` | 第22回への実施（#12 の減光3方式比較、境界の直接検査） | 記 |
| `muse_retrospective_v20_v24_2026-11-29.md` | Muse の振り返り（v20〜v24 の誤りの台帳と改善） | 記 |
| `muse_reply_2026-11-29_v25.md` | 第23回への裁定（方式名の正確化、TGE 一貫の全体再計算、#12 の3推定） | 記 |
| `muse_reply_2026-11-29_v26.md` | 第24回への裁定（「TGE 一貫」の言い過ぎを訂正、#12 は TGE 基準と再確定、アンカー統一） | 記 |
| `muse_reply_2026-12-01_v27.md` | 第25回への裁定（#13 和集合の分解、玩具モデル v2、JSON の衛生、三重系の多パラメータ感度） | 記 |
| `muse_reply_2026-12-01_v28.md` | 第26回への裁定（玩具モデルの比較基準を訂正、最大で約0.26等に） | 記 |
| `muse_reply_2026-12-01_v29.md` | 第27回への裁定（玩具モデルの定義域を確定、最大値 0.263 等は維持） | 記 |
| `muse_reply_2026-12-01_v30.md` | 第28回への裁定（最終確認、玩具モデルを確定版に） | 記 |
| `muse_retrospective_addendum_2026-12-01.md` | 振り返り追補（v25〜v29 の誤り台帳の再点検） | 記 |
| `colour_correction_audit9.py` / `.json` / `_log.txt` | 監査 v9（格子に q=1 を明示、解析値と分離記録。色軌跡の定義域は v10 で修正） | 旧 |
| `colour_correction_audit8.py` / `.json` / `_log.txt` | 監査 v8（定義域の修正、q=1 の解析値との照合、実行ログ） | 旧 |
| `colour_correction_audit7.py` / `.json` | 監査 v7（#12 玩具モデル v3、ChatGPT の独立値と照合） | 旧 |
| `colour_correction_audit6.py` / `.json` | 監査 v6（#13 の枝別再計算、帯域別フラックス合成、厳密 JSON、三重系 MC） | 旧 |
| `dr4_day_runbook_2026-12-02.md` | DR4 当日の手順書（取得項目・判定の流れ・失敗しやすい点） | 記 |
| `muse_consideration_2026-11-30.md` | DR4 前々日の考察（検証の確定事項と残る弱さ） | 記 |

| `muse_reply_2026-12-01_v31.md` | 第29回への裁定（色軌跡の定義域、依存関係の分離、監査 v10） | 記 |
| `muse_reply_2026-12-01_v32.md` | 第30回への裁定（延長色の感度検査、玩具モデルの確定） | 記 |
| `muse_reply_2026-12-01_v33.md` | 第31回への裁定（言い過ぎの訂正と境界の測定、監査 v12） | 記 |
| `muse_reply_2026-12-01_v34.md` | 第32回への裁定（境界の形状依存と確定範囲、監査 v13） | 記 |
| `muse_reply_2026-12-01_v35.md` | 第33回への裁定（反例の再現と結論の限定、監査 v14） | 記 |
| `muse_reply_2026-12-01_v36.md` | 第34回への裁定（実測系列の採用と軌跡の訂正、監査 v15） | 記 |
| `muse_reply_2026-12-01_v37.md` | 第35回補足への回答（観測量ベースの探索経路、監査 v16） | 記 |
| `muse_reply_2026-12-01_v38.md` | 第35・36回への裁定（γ 外挿の感度表、換算の同一視の撤回、監査 v17） | 記 |
| `muse_reply_2026-12-01_v39.md` | 第37回への裁定（γ の両側の校正範囲、解の分類、監査 v18） | 記 |
| `muse_reply_2026-12-01_v40.md` | 第38回への裁定（γ の物理的許容範囲、信頼性分類、根検出の強化、監査 v19） | 記 |
| `colour_correction_audit19.py` / `.json` / `_log.txt` | 監査 v19（信頼性分類。根検出は v20 で改訂） | 旧 |
| `colour_correction_audit18.py` / `.json` / `_log.txt` | 監査 v18（γ 校正範囲つき。信頼性分類は v19 で改訂） | 旧 |
| `colour_correction_audit17.py` / `.json` / `_log.txt` | 監査 v17（必要色の γ 仮定依存。解の分類と青側の範囲外は v18 で補正） | 旧 |
| `colour_correction_audit16.py` / `.json` / `_log.txt` | 監査 v16（観測量ベース。必要色の γ 外挿と換算の同一視は v17 で修正） | 旧 |
| `colour_correction_audit15.py` / `.json` / `_log.txt` | 監査 v15（P&M 公式表の実測系列モデル、段型の境界極限） | 旧 |
| `colour_correction_audit14.py` / `.json` / `_log.txt` | 監査 v14（シグモイド族の走査、最悪形状の上限。軌跡は v15 で実測系列に差し替え） | 旧 |
| `colour_correction_audit13.py` / `.json` / `_log.txt` | 監査 v13（高密度格子、延長形状4種。確定範囲の一般化は v14 で限定し直し） | 旧 |
| `colour_correction_audit12.py` / `.json` / `_log.txt` | 監査 v12（延長色の境界 C*≒11.6、ΔE(q) プロファイル） | 旧 |
| `colour_correction_audit11.py` / `.json` / `_log.txt` | 監査 v11（延長色6段階の感度、γ の根拠を明記） | 旧 |
| `colour_correction_audit10.py` / `.json` / `_log.txt` | 監査 v10（3枠の走査、ms_locus への分離で単独実行可能） | 旧 |
| `ms_locus.py` | 主系列の色軌跡の共通モジュール（副作用なし） | ○ |

| `muse_reply_2026-12-01_v41.md` | 第39回への裁定（根検出の完成、帯域別減光の実装案、監査 v20） | 記 |
| `colour_correction_audit20.py` / `.json` / `_log.txt` | 監査 v20（根検出器。NaN 置き換えによる人工的な根 9.64 を含む → v21 で訂正） | 旧 |
| `colour_correction_audit21.py` / `.json` / `_log.txt` | 監査 v21（区間ごとの探索。近接二根を接点と誤認する欠陥あり → v22 で訂正） | 旧 |
| `colour_correction_audit22.py` / `.json` / `_log.txt` | 監査 v22（極値の左右探索。統合バグと接点の誤判定あり → v23 で訂正） | 旧 |
| `colour_correction_audit23.py` / `.json` / `_log.txt` | 監査 v23（統合の修正。固定閾値が小振幅関数で誤判定 → v24 で訂正） | 旧 |
| `colour_correction_audit24.py` / `.json` / `_log.txt` | 監査 v24（格子根は厳密なゼロだけ。符号判定の積がアンダーフロー → v25 で訂正） | 旧 |
| `colour_correction_audit25.py` / `.json` / `_log.txt` | 監査 v25（符号判定を値の比較に、テストは位置・区間・残差まで、25 件）。1区間内の3根を取りこぼす → v26 で訂正 | 旧 |
| `colour_correction_audit26.py` / `.json` / `_log.txt` | 監査 v26（細分化の再設計、来歴の追加、30 件）。非有限の探査点を捨てる → v27 で訂正 | 旧 |
| `colour_correction_audit27.py` / `.json` / `_log.txt` | 監査 v27（非有限をまたがない探索、36 件）。格子点 NaN で境界セルが脱落 → v28 で訂正 | 旧 |
| `colour_correction_audit28.py` / `.json` / `_log.txt` | 監査 v28（全セル処理、未解決範囲の記録、比較の拡張、41 件）。未解決区間が重複 → v29 で訂正 | 旧 |
| `colour_correction_audit29.py` / `.json` / `_log.txt` | 監査 v29（未解決区間を領域と履歴に分離、比較に物理的属性、45 件） | 旧 |
| `colour_correction_audit30.py` / `.json` / `_log.txt` | 監査 v30（近接2根の検出感度を実測、検出器は不変、45 件） | 旧 |
| `colour_correction_audit31.py` / `.json` / `_log.txt` | 監査 v31（感度 v2: 同一性照合・配置20点・境界の二分探索、45 件） | ◎ |
| `muse_considerations_summary_2026-12-01.md` | 考察の整理（v19〜v41 と Claude v13・v14 の現在地、判断待ちの一覧） | 記 |
| `muse_reply_2026-12-01_v42.md` | Claude v13・v14 への回答（型の事故の検証、追補2の実施） | 記 |
| `muse_reply_2026-12-01_v43.md` | ChatGPT 第40回への回答（監査 v21、人工的な根 9.64 の訂正） | 記 |
| `muse_reply_2026-12-01_v44.md` | ChatGPT 第41回への回答（監査 v22、近接二根の誤分類の訂正） | 記 |
| `muse_reply_2026-12-01_v45.md` | ChatGPT 第42回への回答（監査 v23） | 記 |
| `muse_reply_2026-12-01_v46.md` | ChatGPT 第43回への回答（監査 v24） | 記 |
| `muse_reply_2026-12-02_v47.md` | ChatGPT 第44回への回答（監査 v25） | 記 |
| `muse_reply_2026-12-02_v48.md` | ChatGPT 第45回への回答（監査 v26） | 記 |
| `muse_reply_2026-12-02_v49.md` | ChatGPT 第46回への回答（監査 v27） | 記 |
| `muse_reply_2026-12-02_v50.md` | ChatGPT 第47回への回答（監査 v28） | 記 |
| `dr4_day_runbook_addendum2_2026-12-01.md` | 手順書の追補2（アダプタ・煙テスト・入力不正0の基準） | 記 |
| `dr4_result_record_template_2026-12-02.md` | DR4 結果記録の雛形（空、ハッシュ記録済み） | 記 |

## Muse 返信 — v51〜v100

| ファイル | 内容 | 状態 |
|---|---|---|
| `muse_reply_2026-12-02_v51.md` | ChatGPT 第48回への回答（監査 v29） | 記 |
| `muse_reply_2026-12-02_v52.md` | ChatGPT 第49回への回答（監査 v30、検出感度の実測） | 記 |
| `muse_reply_2026-12-02_v53.md` | ChatGPT 第50回への回答（監査 v31、感度 v2） | 記 |
| `muse_reply_2026-12-02_v54.md` | ChatGPT 第51回への回答（DR4 本番の追加確認、追補3） | 記 |
| `muse_reply_2026-12-02_v55.md` | Claude v15 への回答（追補4、ドラフト事前確認） | 記 |
| `dr4_day_runbook_addendum4_2026-12-02.md` | 手順書追補4（対応付け・GSP 3ライブラリ・ドラフト確認、記録専用） | 記 |
| `dr4_draft_datamodel_check_2026-12-02.md` | ドラフト・データモデル事前確認メモ | 記 |
| `claude_review_v15_2026-12-02.md` | Claude 回答 v15（ESA 公開情報との照合、確認点7件） | 記 |
| `muse_reply_2026-12-02_v56.md` | ChatGPT の v55 査読への回答（追補5、列対応表） | 記 |
| `dr4_day_runbook_addendum5_2026-12-02.md` | 手順書追補5（入力品質管理：対応付け状態・f 3段階確認） | 記 |
| `dr4_column_table_2026-12-02.md` | DR4 列対応表（ドラフト由来、今夜実物と照合） | 記 |
| `muse_reply_2026-12-02_v57.md` | DR4 当夜の取得データ受け渡し（判定は未実施） | 記 |
| `dr4_retrieval_summary_2026-12-02.json` ほか取得データ *_13.json | DR4 当夜の取得データ（三者照合用、取得途中） | 記 |
| `muse_reply_2026-12-02_v58.md` | ChatGPT の DR4 生データ査読への裁定（検証コード verify_v58.py 付き） | 記 |
| `dr4_solutions_flat_2026-12-02.csv` ほか平坦化 CSV 3点と `dr4_flat_data_note_2026-12-02.md` | 取得データを検証しやすい形にした CSV（ChatGPT の照合用、v2） | 記 |
| `muse_reply_2026-12-02_v59.md` | ChatGPT の独立調査・CSV 査読への裁定（検証コード verify_v59.py 付き） | 記 |
| `dr4_day_runbook_addendum3_2026-12-02.md` | 手順書追補3（記録専用の追加確認） | 記 |
| `muse_reply_2026-12-03_v60.md` | DR4 判定結果と全天母集団との重ね合わせ | 記 |
| `dr4_inputs_results_2026-12-03.json` / `build_dr4_inputs.py` | DR4 判定の入力・来歴・結果（組立コード付き） | 記 |
| `dr4_allsky_overlay_check_2026-12-03.md` | 全天母集団との重ね合わせ検証（f の裾：>3 は119件、>7.58 は27件） | 記 |
| `dr4_sky_map_2026-12-03.png` / `make_sky_map.py` | 判定結果の天球図 | 記 |
| `dr4_morning_retry_2026-12-03.md` / `triple_dr4_recheck.py` | 今朝の再取得メモ（429 で全件失敗）と三重系窓の DR4 再計算 | 記 |

| `muse_reply_2026-12-03_v61.md` | ChatGPT 独立監査への裁定（共分散・件数・光心・減光状態・#9） | 記 |
| `dr4_extinction_state_note_2026-12-03.md` | 減光データの状態表示（今朝の判定は全件 GSP_ONLY_PROVISIONAL） | 記 |
| `muse_reply_2026-12-03_v62.md` | ChatGPT v61 監査への裁定（件数解消・相関列取得・減光状態の実装） | 記 |
| `dr4_inputs_results_2026-12-03_v2.json` | 判定結果 v2（extinction_state を全件に追加） | 記 |
| `dr4_correlations_13_2026-12-03.csv` | 13 件・18 行の相関ベクトル（bit_index 付き） | 記 |
| `triple_dr4_mass_scan.py` / `triple_dr4_mass_scan_results.json` | #9 安定窓の質量走査（再現可能な形、Y0 の必要緩和 0.22 倍） | 記 |
| `muse_reply_2026-12-03_v63.md` | 完全共分散 MC の実施報告（ラベル全件不変） | 記 |
| `dr4_fullcov_mc_2026-12-03.py` / `.json` / `dr4_fullcov_mc_note_2026-12-03.md` | 完全共分散 MC の再現スクリプト・結果・実施メモ | 記 |
| `dr4_result_summary_2026-12-03.md` | DR4 判定結果の公開用まとめ（本人の承認済み） | ◎ |
| `muse_reply_2026-12-03_v64.md` | ChatGPT v63 監査への裁定（正定値性の訂正、再現性 v2） | 記 |
| `dr4_fullcov_mc_v2_2026-12-03.py` / `.json` | 完全共分散 MC v2（入力ハッシュ・固有値監査・2 seed・ラベル再確認） | 記 |
| `muse_reply_2026-12-03_v65.md` | ChatGPT v64 追加監査への裁定（共通モジュール化、BH1 点値の切り分け） | 記 |
| `dr4_fullcov_common.py` / `dr4_fullcov_mc_v3_2026-12-03.py` / `.json` | 完全共分散 MC v3（共通モジュール版、キーの完全照合つき） | 記 |
| `bh1_point_difference.py` / `bh1_point_difference_2026-12-03.json` | BH1 の点値の差の切り分け（入力の差と未説明残差の分離、v66 で選択方法を明示化） | 記 |
| `muse_reply_2026-12-03_v66.md` | ChatGPT v65 追加監査への裁定（比較対象の確認、未説明残差への改称） | 記 |
| `muse_reply_2026-12-03_v67.md` | ChatGPT v66 追加監査への裁定（パス修正とフラット構成での再現、無次元固有値監査） | 記 |
| `bh1_point_difference_runlog_2026-12-03.txt` | BH1 差分解を GitHub と同じフラット構成で実行したログ（v68 で環境・ハッシュ・終了コードつきに更新） | 記 |
| `muse_reply_2026-12-03_v68.md` | ChatGPT v67 追加監査への裁定（ログ強化、補正後再検査、BH1 残差の切り分け） | 記 |
| `fetch_bh_allsky.py` | bh テーブル全行の比を調べる取得スクリプト（アーカイブ混雑で未達、再試行待ち） | 記 |
| `muse_reply_2026-12-03_v69.md` | ChatGPT v68 追加査読への裁定（2件の誤りを撤回）と伸びしろの提案 | 記 |
| `fetch_bh1_full.py` | BH1 の bh 完全行（bit_index・correlations 含む）を取得するスクリプト（混雑で未達、再試行待ち） | 記 |
| `muse_reply_2026-12-03_v70.md` | ChatGPT v69 追加研究提案への裁定（離心率の突合せ、二段階体系への同意） | 記 |
| `check_v70_items.py` | bh 26件の ID 一覧とエポック製品の提供状況を確認するスクリプト（混雑で未達） | 記 |

| `gemini_v71_ext_2026-12-03.md` | Gemini 拡張案 v71-Ext（RTI・LSS-Engine・S_split の提案、Drive 経由） | 記 |
| `muse_reply_2026-12-03_v71.md` | Gemini 拡張案への裁定（RTI と S_split を計算、#4 の表現を訂正） | 記 |
| `rti_results_2026-12-03.json` | RTI（D²）と S_split の計算結果（v72 で注記を拡充、値は不変） | 記 |
| `muse_reply_2026-12-03_v72.md` | ChatGPT の v71 追加査読への裁定（相互再現の確認、3方向表、#1 の読み更新） | 記 |
| `rti_compute.py` / `rti_compute_results_2026-12-03.json` | RTI の再現可能な実装と再現結果（9件一致、v74 で solve 化・条件数を記録） | 記 |
| `rti_unit_invariance_2026-12-04.py` / `.json` | v82 の単位不変性テスト（日→年で D² 不変、最大相対差 1.97e-16）。v82 への後追い添付（2026-12-04） | 記 |
| `crosscheck_periods_3way.py` / `crosscheck_periods_3way_2026-12-03.json` | 3方向周期整合性（z スコア、v74 で識別情報と入力ハッシュを追加） | 記 |
| `gemini_reply_summary_2026-12-03_v71.md` | Gemini の v71 裁定への要約・応答（Drive 経由） | 記 |
| `muse_reply_2026-12-03_v73.md` | Gemini 要約への応答（v72 の #1 読み更新を共有） | 記 |
| `muse_reply_2026-12-03_v74.md` | ChatGPT 追補への裁定（安定性・識別情報の実装、#9 表現の訂正） | 記 |
| `muse_reply_2026-12-03_v75.md` | 提案：曲率を主対象にする枠組み（ChatGPT 発案＋Muse 検証メモ、計算は未実行） | 記 |
| `muse_reply_2026-12-04_v76.md` | ChatGPT の v75 独立検討への裁定（用語の精密化、曲率変化の軸を記録） | 記 |
| `muse_reply_2026-12-04_v77.md` | 台帳 v1 と γ 実現可能性の設計の共有 | 記 |
| `curvature_trace_ledger_v1.md` | 曲率痕跡の台帳 v1（5チャンネル、既存数値のみ） | 記 |
| `gamma_feasibility_design.md` | γ チャンネルの実現可能性の設計（測定は未実行、v79 で変換演算子等の追記） | 記 |
| `muse_reply_2026-12-04_v78.md` | BH1 残差の切り分け結果と v76 追補への裁定 | 記 |
| `bh1_residual_investigation.py` / `bh1_residual_investigation_2026-12-04.json` / `bh1_residual_investigation_note_2026-12-04.md` | BH1 未説明残差の切り分け (1)(2)：要素の取り違え・定義の問題を除外（v79 で8通り完備・誤差比較を訂正） | 記 |
| `curvature_trace_ledger_v1_1.md` | 台帳 v1.1（チャンネル間共分散の列と加速度の位置づけを追加） | 記 |
| `muse_reply_2026-12-04_v79.md` | ChatGPT の v78 査読への裁定（誤差比較の訂正、γ 設計の追記） | 記 |

| `claude_review_v8_original_2026-11-17.md` | Claude v8（原文） | 記 |
| `claude_review_v9_2026-11-20.md` / `v10_2026-11-20.md` / `v11_2026-11-21.md` / `v12_2026-11-22.md` | Claude v9〜v12 | 記 |
| `claude_review_v13_2026-12-01.md` / `claude_review_v14_2026-12-01.md` | Claude v13・v14（DR4 前日の確認事項、v56〜の裁定対象） | 記 |
| `claude_blind_rules_check.py` / `claude_label_stability.py` / `claude_weight_check.py` | Claude v12 付属の検証コード | 記 |

| `muse_reply_2026-12-04_v80.md` | Gemini の v72-Summary への裁定（#1 のうなり解釈を安定性で棄却、Ridge 正則化の無影響を確認） | 記 |

| `muse_reply_2026-12-04_v81.md` | ChatGPT の v80 査読への裁定（MA2001 完全基準、RTI 無次元化） | 記 |
| `triple_ma_check_num1.py` / `triple_ma_check_num1_2026-12-04.json` | #1 の仮説三重系構成への MA2001 走査 v1（**式の誤適用あり**、履歴として保持。訂正は v2） | 記 |
| `muse_reply_2026-12-04_v82.md` | ChatGPT の v81 追補への裁定（MA2001 訂正、RTI 追加検証、LSS 計画） | 記 |
| `muse_reply_2026-12-04_v83.md` | Gemini v83-Ext への裁定（エイリアス検証、LSS 方式の確認） | 記 |
| `muse_reply_2026-12-04_v84.md` | ChatGPT v82-A への裁定（LIA 公式整合性の実装、MA2001 の帯別表示） | 記 |
| `muse_reply_2026-12-04_v85.md` | Gemini v84-Ext への裁定（光心補正式の反例、φ_dev の実装） | 記 |
| `muse_reply_2026-12-04_v86.md` | ChatGPT v84-A への裁定（再現記録の完全化、LIA 記録の構造化） | 記 |
| `muse_reply_2026-12-04_v87.md` | ChatGPT 査読への裁定（φ_dev 白色化の訂正、表現の限定） | 記 |
| `muse_reply_2026-12-04_v88.md` | Gemini v85-Ext への裁定（既裁定の再提示への回答） | 記 |
| `muse_reply_2026-12-04_v89.md` | ChatGPT v88-A への裁定（BH1 ノートの訂正、LIA 状態の分離） | 記 |
| `muse_reply_2026-12-04_v90.md` | Gemini v86-Ext への裁定（主軸角と偏差方向の区別） | 記 |
| `triple_ma_check_num1_v2.py` / `triple_ma_check_num1_v2_2026-12-04.json` | MA2001 の正しい形（近日点形＋傾斜拡張形）での #1 再評価。結論は維持 | 記 |
| `lss_implementation_plan.md` | LSS 注入回収の実装計画（設計段階） | 記 |
| `rti_runlog_2026-12-04.txt` | RTI 再実行ログ（入力ハッシュ・平置き配置での再現確認を含む） | 記 |

| `muse_reply_2026-12-04_v91.md` | 全天走査の設計の提案（中谷発） | 記 |
| `allsky_scan_design.md` | 全天走査の設計（段1〜段4、未実施） | ◎ 設計の正本 |
| `muse_reply_2026-12-04_v92.md` | Gemini v87-Ext への裁定（再提示への対応方針を明記） | 記 |
| `muse_reply_2026-12-04_v93.md` | ChatGPT v91-A への裁定（設計の訂正と反映） | 記 |
| `muse_reply_2026-12-04_v94.md` | ChatGPT v93-A への裁定（本文修正＋3提案採用）と Gemini v88-Ext への回答。段0 実行結果の追記あり | 記 |
| `muse_reply_2026-12-04_v95.md` | 全天走査の段0 実施報告 | 記 |
| `muse_reply_2026-12-04_v96.md` | ChatGPT v95-A への裁定（段0 検証の拡張）と Gemini v89-Ext への回答 | 記 |
| `muse_reply_2026-12-04_v97.md` | ChatGPT v96-A への裁定（独立取得の主張の撤回）と Gemini v90-Ext への回答 | 記 |
| `muse_reply_2026-12-04_v98.md` | ChatGPT v97-A への裁定（相関の対応づけ検証）と Gemini v91-Ext への回答 | 記 |
| `muse_reply_2026-12-04_v99.md` | ChatGPT v98-A への裁定（意味の分離・行列検証・ガードテスト）と Gemini v92-Ext への回答 | 記 |
| `muse_reply_2026-12-05_v100.md` | ChatGPT v99-A への裁定（部分行列の分離・下限処理の影響）と Gemini v93-Ext への回答 | 記 |

## Muse 返信 — v101〜v150（進行中）

| ファイル | 内容 | 状態 |
|---|---|---|
| `muse_reply_2026-12-05_v101.md` | ChatGPT v100-A への裁定（残件の2層化・解種の記録・半長軸サンプルの統一）と Gemini v94-Ext への回答 | 記 |
| `muse_reply_2026-12-05_v102.md` | ChatGPT v101-A への裁定（run_mc 統一・回帰・版管理）と Gemini v95-Ext への回答 | 記 |
| `muse_reply_2026-12-05_v103.md` | ChatGPT v102-A への裁定（SB1 状態分離・閾値固定・版履歴）と Gemini v96-Ext への回答 | 記 |
| `muse_reply_2026-12-06_v104.md` | ChatGPT v103-A への裁定（ガード接続・異常系テスト）と Gemini v97-Ext への回答 | 記 |
| `muse_reply_2026-12-06_v105.md` | 公式 BH テーブル突き合わせ（26件リスト取得） | 記 |
| `fetch_bh26_list.py` | 公式 BH 候補テーブル全行の取得スクリプト | コード |
| `bh26_crossmatch_2026-12-06.json` | 公式126行と13件の突き合わせ列挙（JSON） | データ |
| `bh26_crossmatch_2026-12-06.csv` | 同上（CSV） | データ |
| `muse_reply_2026-12-06_v106.md` | 二様式の信憑性テスト結果 | 記 |
| `bh126_two_mode_scan.py` | 公式126件への二様式走査スクリプト | コード |
| `bh126_two_mode_scan_2026-12-06.json` | 126件の判定・感度・集計 | データ |
| `fetch_bh126_inputs.py` | 126件分の入力取得スクリプト | コード |
| `muse_reply_2026-12-06_v107.md` | ChatGPT v106-A への裁定 | 記 |
| `analyze_f_mismatch.py` | 公式 f と plug-in の比の分解スクリプト | コード |
| `bh126_f_mismatch_2026-12-06.json` | 信頼度1・26件の比の列挙 | データ |
| `bh_two_body_orbit_all.json` | 公式 BH テーブル全行（取得原文） | データ |
| `nss_two_body_orbit_126.json` | 126件の NSS 軌道（取得原文） | データ |
| `gaia_source_126.json` | 126件の gaia_source（取得原文） | データ |
| `ap_xp_126.json` | 126件の ap_xp（取得原文） | データ |
| `bh126_official_fm.json` | 公式 f・M2（取得原文） | データ |
| `muse_reply_2026-12-07_v108.md` | ChatGPT v107-A への裁定 | 記 |
| `analyze_fullcov_126.py` | 126件の完全共分散 MC スクリプト | コード |
| `bh126_fullcov_2026-12-07.json` | 完全共分散の区間と公式値の包含 | データ |
| `bh26_elements.json` | 信頼度1・26件の軌道要素（取得原文） | データ |
| `muse_reply_2026-12-08_v109.md` | ChatGPT v108-A への裁定 | 記 |
| `muse_reply_2026-12-08_v110.md` | ChatGPT v109-A への裁定と #1 エポック窓関数 | 記 |
| `test_fullcov_guards.py` / `fullcov_guard_tests_2026-12-08.json` | 完全共分散ガードの合成テスト | コード/データ |
| `epoch_window_num1.py` / `fetch_num1_epoch_flags_aip_post.py` | #1 エポック窓関数と AIP 取得 | コード |
| `epoch_window_num1.json` / `nss_epoch_flags_num1.json` / `nss_epoch_flags_num1_aip_post.json` / `sso_offset_calib.json` | #1 エポック結果と時刻較正 | データ |

| `muse_reply_2026-12-08_v111.md` | ChatGPT v110-A への裁定 | 記 |
| `muse_reply_2026-12-08_v112.md` | ChatGPT v111-A への裁定 | 記 |
| `muse_reply_2026-12-09_v113.md` | ChatGPT v112-A への裁定 | 記 |
| `muse_reply_2026-12-09_v114.md` | ChatGPT v113-A への裁定 | 記 |
| `muse_reply_2026-12-09_v115.md` | ChatGPT v114-A への裁定 | 記 |
| `muse_reply_2026-12-10_v116.md` | ChatGPT v115-A への裁定 | 記 |
| `muse_reply_2026-12-10_v117.md` | γ 測定と座標訂正 | 記 |
| `gamma_measurement_spec.md` / `gamma_stage1_report.md` | γ 測定の仕様と報告 | 記 |
| `gamma_stage1.py` / `gamma_stage1_checks.py` | γ 測定と検証チェック | コード |
| `gamma_stage1_numbers.json` / `gamma_stage1_checks.json` | γ 測定の数値 | データ |
| `curvature_trace_ledger_v1_2.md` | 曲率痕跡の台帳 v1.2 | 記 |
| `muse_reply_2026-12-10_v118.md` | ISW 座標訂正と再測定 | 記 |
| `isw_corrected_report.md` / `isw_corrected_numbers.json` | ISW 再測定の報告と数値 | 記 |
| `isw_stack_corrected.py` | ISW 再測定コード | コード |
| `curvature_trace_ledger_v1_3.md` | 曲率痕跡の台帳 v1.3 | 記 |
| `muse_reply_2026-12-11_v119.md` | ChatGPT v118-A への裁定 | 記 |
| `v119_checks.py` / `v119_checks.json` | v118-A 検証コードと数値 | コード |
| `muse_reply_2026-12-11_v120.md` | ChatGPT v119-A への裁定（ISW 対照3種類） | 記 |
| `v120_isw_controls.py` / `v120_isw_controls.json` | ISW 対照3種類の比較（各1000回、全抽選値） | コード/データ |
| `muse_reply_2026-12-11_v121.md` | 座標取り違え残件の再測定（κ対照）とISWマスク解像度依存性 | 記 |
| `coordinate_mixup_blast_radius_2026-12-11.md` | 座標取り違え影響範囲監査 | 記 |
| `kappa_controls_corrected.py` | κ対照A v2・局所シフト対照の正位置再測定 | コード |
| `kappa_stage2_controlA2_corrected.json` / `kappa_stage1b_shifted_corrected.json` | 正位置対照の数値（共分散C含む） | データ |
| `v121_isw_mask_resolution.py` / `v121_isw_mask_resolution.json` | ISWマスク解像度依存性（NSIDE32/128、各1000回） | コード/データ |
| `muse_reply_2026-12-11_v122.md` | Claude考察への裁定（矩形|b|>20°再実行・ΛCDM期待信号） | 記 |
| `claude_reply_2026-12-11_v120.md` | Claude考察（v120への）の転載 | 記 |
| `v122_claude_response.py` / `v122_claude_response.json` | 矩形|b|>20°対照とISW期待信号の見積もり | コード/データ |
| `muse_reply_2026-12-11_v123.md` | ChatGPT査読v121–v122への裁定（緩和内訳・ISW境界条件） | 記 |
| `v123_chatgpt_response.py` / `v123_chatgpt_response.json` | 離隔緩和の感度とISW期待値の尾接続版 | コード/データ |
| `muse_reply_2026-12-11_v124.md` | ChatGPT査読v120–v123への裁定（LOS収束・層別対照） | 記 |
| `v124_chatgpt_response.py` / `v124_chatgpt_response.json` | 視線積分拡張・ボイドごと分布・層別対照 | コード/データ |
| `muse_reply_2026-12-11_v125.md` | ChatGPT・Claude両査読への裁定（層別対照修正・補償シェル） | 記 |
| `claude_reply_2026-12-11_v122-v123.md` / `claude_reply_2026-12-11_v124.md` | Claude考察の転載 | 記 |
| `v125_response.py` / `v125_response.json` | 同一境界層別対照・分布分析・滑らかな補償シェル | コード/データ |
| `muse_reply_2026-12-11_v126.md` | κ・γ・ISW共通モデルの設計（結合振幅の試算） | 記 |
| `common_model_design_calc.py` | 共通モデルの設計試算 | コード |
| `muse_reply_2026-12-11_v127.md` | ChatGPT v126査読への裁定（κ直接計算・Δχ²・ISW符号診断） | 記 |
| `v127_kappa_template.py` / `v127_kappa_template.json` | 同一プロファイルからのκテンプレート直接計算 | コード/データ |
| `overlay_streams_voids.py` / `overlay_streams_voids.json` / `overlay_streams_voids.png` | ボイド441件と恒星ストリーム候補21件の重ね図 | コード/データ/図 |
| `muse_reply_2026-12-11_v128.md` | ChatGPT v127査読への裁定（κ補償型統一・bias感度・ストリーム対照） | 記 |
| `v128_response.py` / `v128_response.json` | κ補償型テンプレート・bias感度・収束・ストリーム回転対照 | コード/データ |
| `muse_reply_2026-12-12_v129.md` | 角半径定義の感度表とChatGPT v128査読への裁定 | 記 |
| `v128_theta_sensitivity.py` / `v128_theta_sensitivity.json` | θ現行定義と共動定義の差分計算 | コード/データ |
| `muse_reply_2026-12-12_v130.md` | ボイド形成の訂正・境界スキャン、前景選択効果の検証 | 記 |
| `void_formation_boundary_scan.py` / `void_formation_boundary_scan.json` | 初期振幅×スペクトルの境界スキャン | コード/データ |
| `void_formation_pm_correction_audit.json` | PM重力項係数誤りの訂正監査 | データ |
| `v130_foreground_selection_results.md` / `v130_foreground_selection_results.json` / `v130_foreground_selection.py` | 前景選択効果の検証結果 | 記/データ/コード |
| `muse_reply_2026-12-13_v131.md` | ChatGPT v130-A・Claude v121-v130への検証 | 記 |
| `v131_void_connectivity.py` / `v131_void_connectivity.json` | 連結性・CIC補間・収束の検証 | コード/データ |
| `v131_theta_stack_check.py` / `v131_theta_stack_check.json` / `v131_theta_stack_check.md` | 共動θでのκ・γ・ISW再計算 | コード/データ/記 |
| `claude_reply_2026-12-13_v121-v130.md` | Claude考察 v121-v130 | 記 |
| `muse_reply_2026-12-13_v132.md` | CIC補間での境界スキャン測り直し | 記 |
| `v132_boundary_scan_cic.py` / `v132_boundary_scan_cic.json` | CIC境界スキャン12条件 | コード/データ |
| `muse_reply_2026-12-13_v133.md` | CIC半格子ずれ修正、対照中心の共動θ測り直し | 記 |
| `v133_cic_fix_check.py` / `v133_cic_fix_check.json` | 修正CICの確認計算 | コード/データ |
| `v133_control_centres_comoving.py` / `v133_control_centres_comoving.json` / `v133_control_centres_comoving.md` | κ・γ対照中心の共動θ測り直し | コード/データ/記 |
| `claude_reply_2026-12-13_v131.md` | Claude考察 v131 | 記 |
| `muse_reply_2026-12-13_v134.md` | フットプリント条件付き回転対照 | 記 |
| `v134_footprint_rotation.py` / `v134_footprint_rotation.json` / `v134_footprint_rotation.md` | 回転対照7,200通り列挙 | コード/データ/記 |
| `muse_reply_2026-12-13_v135.md` | CIC再現性の回復、κ対照中心の開口依存 | 記 |
| `v135_pm_sim_corrected.py` / `v135_cic_reproducible.json` | 修正済みCIC本体と再生成JSON | コード/データ |
| `v135_kappa_aperture.py` / `v135_kappa_aperture.json` / `v135_kappa_aperture.md` | κ対照中心の開口依存 | コード/データ/記 |
| `claude_reply_2026-12-13_v132-v134.md` | Claude考察 v132-v134 | 記 |
| `muse_reply_2026-12-13_v136.md` | 修正CIC境界スキャン、κ対照の誤差・緯度層別・解像度 | 記 |
| `corrected_boundary_scan_2026-12-13.py` / `corrected_boundary_scan_2026-12-13.json` / `corrected_boundary_scan_2026-12-13.md` | 修正CIC境界スキャン12条件 | コード/データ/記 |
| `v136_periodic_connectivity.py` / `v136_periodic_connectivity.json` | 周期境界連結成分 | コード/データ |
| `v136_kappa_checks.py` / `v136_kappa_checks.json` / `v136_kappa_checks.md` | κ対照の誤差・緯度層別・解像度 | コード/データ/記 |
| `muse_reply_2026-12-14_v137.md` | κ層別対照・黄道緯度・開口共分散GLS | 記 |
| `v137_kappa_stratified.py` / `v137_kappa_stratified.json` / `v137_kappa_stratified.md` | κ層別対照等の検証 | コード/データ/記 |
| `claude_reply_2026-12-13_v136.md` | Claude考察 v136 | 記 |
| `muse_reply_2026-12-14_v138.md` | 周期境界連結成分の12条件評価 | 記 |
| `v138_periodic_12cond.py` / `v138_periodic_12cond.json` / `v138_periodic_12cond.md` | 12条件×近傍の周期連結成分 | コード/データ/記 |
| `muse_reply_2026-12-14_v139.md` | NSIDE256全開口・2次元層別・2×2要因分解 | 記 |
| `v139_kappa_checks.py` / `v139_kappa_checks.json` / `v139_kappa_checks.md` | κ検証3件 | コード/データ/記 |
| `claude_reply_2026-12-14_v137.md` | Claude考察 v137 | 記 |
| `muse_reply_2026-12-14_v140.md` | 近傍オフセット対照、2次元区画の母集団監査 | 記 |
| `v140_kappa_local.py` / `v140_kappa_local.json` / `v140_kappa_local.md` | 近傍対照等の検証 | コード/データ/記 |
| `claude_reply_2026-12-14_v138-v139.md` | Claude考察 v138-v139 | 記 |
| `muse_reply_2026-12-14_v141.md` | 重なりのない近傍オフセット対照 | 記 |
| `v141_kappa_offset.py` / `v141_kappa_offset.json` / `v141_kappa_offset.md` | 近傍オフセットΔ感度 | コード/データ/記 |
| `claude_reply_2026-12-14_v140.md` | Claude考察 v140 | 記 |
| `muse_reply_2026-12-14_v142.md` | 3.6θ非重複・全対照方式の差ベクトル | 記 |
| `v142_kappa_checks.py` / `v142_kappa_checks.json` / `v142_kappa_checks.md` | κ検証2件 | コード/データ/記 |
| `claude_reply_2026-12-14_v141.md` | Claude考察 v141 | 記 |
| `muse_reply_2026-12-14_v143.md` | 近傍中心の観測領域内外分割、最大ボイド除外 | 記 |
| `v143_kappa_checks.py` / `v143_kappa_checks.json` / `v143_kappa_checks.md` | κ検証3件 | コード/データ/記 |
| `claude_reply_2026-12-14_v142.md` | Claude考察 v142 | 記 |
| `muse_reply_2026-12-14_v144.md` | ローマン・マイクロレンズ走査と既存研究との比較 | 記 |
| `roman_microlens_scan.py` / `roman_microlens_scan.json` / `roman_microlens_scan.md` | ローマン走査 | コード/データ/記 |
| `muse_reply_2026-12-14_v145.md` | 同一集合ペア比較、頑健平均 | 記 |
| `v145_kappa_checks.py` / `v145_kappa_checks.json` / `v145_kappa_checks.md` | κ検証2件 | コード/データ/記 |
| `claude_reply_2026-12-14_v143.md` | Claude考察 v143 | 記 |
| `muse_reply_2026-12-14_v146.md` | κ頑健推定量の全開口、ローマンFIM列追加 | 記 |
| `v146_checks.py` / `v146_checks.json` / `v146_checks.md` | 検証2件 | コード/データ/記 |
| `claude_reply_2026-12-14_v144-v145.md` | Claude考察 v144-v145 | 記 |
| `muse_reply_2026-12-14_v147.md` | 層別対照×頑健推定量、視差精度表 | 記 |
| `v147_checks.py` / `v147_checks.json` / `v147_checks.md` | 検証2件 | コード/データ/記 |
| `claude_reply_2026-12-14_v146.md` | Claude考察 v146 | 記 |
| `muse_reply_2026-12-14_v148.md` | 半径方向κプロファイル | 記 |
| `v148_radial_profile.py` / `v148_radial_profile.json` / `v148_radial_profile.md` | 半径方向プロファイル | コード/データ/記 |
| `muse_reply_2026-12-14_v149.md` | 解像度統一の半径方向プロファイル | 記 |
| `v149_radial_unified.py` / `v149_radial_unified.json` / `v149_radial_unified.md` | 解像度統一プロファイル | コード/データ/記 |
| `muse_reply_2026-12-15_v150.md` | 注入テスト、位置・θペア保持対照 | 記 |
| `v150_checks.py` / `v150_checks.json` / `v150_checks.md` | 検証2件 | コード/データ/記 |
| `claude_reply_2026-12-14_v147.md` | Claude考察 v147 | 記 |

### 返信 v151–v200

| ファイル | 内容 | 種別 |
|---|---|---|
| `muse_reply_2026-12-15_v151.md` | 厳密画素プロファイル、帯共分散とGLS | 記 |
| `v151_checks.py` / `v151_checks.json` / `v151_checks.md` | 検証 | コード/データ/記 |
| `claude_reply_2026-12-15_v148-v150.md` | Claude考察 v148-v150 | 記 |
| `muse_reply_2026-12-15_v152.md` | 中心帯細分、プロファイル注入、ペア保持厳密版 | 記 |
| `v152_checks.py` / `v152_checks.json` / `v152_checks.md` | 検証3件 | コード/データ/記 |
| `claude_reply_2026-12-15_v151.md` | Claude考察 v151 | 記 |
| `muse_reply_2026-12-15_v153.md` | NSIDE収束、対照付き同時注入 | 記 |
| `v153_checks.py` / `v153_checks.json` / `v153_checks.md` | 検証2件 | コード/データ/記 |
| `claude_reply_2026-12-15_v152.md` | Claude考察 v152 | 記 |
| `muse_reply_2026-12-15_v154.md` | NSIDE1024、注入重なり分解 | 記 |
| `v154_checks.py` / `v154_checks.json` / `v154_checks.md` | 検証2件 | コード/データ/記 |
| `muse_reply_2026-12-15_v155.md` | 最近傍距離重み付け、lmax統一 | 記 |
| `v155_checks.py` / `v155_checks.json` / `v155_checks.md` | 検証2件 | コード/データ/記 |
| `claude_reply_2026-12-15_v153-v154.md` | Claude考察 v153-v154 | 記 |
| `muse_reply_2026-12-15_v156.md` | 漏れバランス、最内帯除外A、環境量E(x) | 記 |
| `v156_checks.py` / `v156_checks.json` / `v156_checks.md` | 検証3件 | コード/データ/記 |
| `claude_reply_2026-12-15_v155.md` | Claude考察 v155 | 記 |
| `muse_reply_2026-12-15_v157.md` | Aの回転零分布、decile修正 | 記 |
| `v157_checks.py` / `v157_checks.json` / `v157_checks.md` | 検証3件 | コード/データ/記 |
| `claude_reply_2026-12-15_v156.md` | Claude考察 v156 | 記 |
| `muse_reply_2026-12-15_v158.md` | 離散範囲外修正、中心・外側A分離 | 記 |
| `v158_checks.py` / `v158_checks.json` / `v158_checks.md` | 検証2件 | コード/データ/記 |
| `muse_reply_2026-12-15_v159.md` | Aと背景の縮退 | 記 |
| `v159_checks.py` / `v159_checks.json` / `v159_checks.md` | 縮退の数値化 | コード/データ/記 |
| `muse_reply_2026-12-15_v160.md` | 固有共分散で再計算 | 記 |
| `v160_checks.py` / `v160_checks.json` / `v160_checks.md` | 修正版 | コード/データ/記 |
| `muse_reply_2026-12-16_v161.md` | 共分散モデルの妥当性 | 記 |
| `v161_checks.py` / `v161_checks.json` / `v161_checks.md` | 検証3件 | コード/データ/記 |
| `v161_csep_caveat.md` | v161補足: 分離モデルの留保 | 記 |
| `muse_reply_2026-12-16_v162.md` | ACT DR6 / Planck PR4 の重なりとA | 記 |
| `v162_checks.py` / `v162_checks.json` / `v162_checks.md` | 検証 | コード/データ/記 |
| `claude_reply_2026-12-15_v157.md` | Claude考察 v157 | 記 |
| `muse_reply_2026-12-16_v163.md` | BOSSボイドとACTの重なり実測 | 記 |
| `v163_checks.py` / `v163_checks.json` / `v163_checks.md` | 重なり件数 | コード/データ/記 |
| `muse_reply_2026-12-16_v164.md` | PR3/PR4共通マスク再測定 | 記 |
| `v164_checks.py` / `v164_checks.json` / `v164_checks.md` | PR3/PR4共通マスク再測定 | コード/データ/記 |
| `muse_reply_2026-12-16_v165.md` | ACTサブセット共有構造 | 記 |
| `v165_checks.py` / `v165_checks.json` / `v165_checks.md` | ACTサブセット共有構造 | コード/データ/記 |
| `muse_reply_2026-12-16_v166.md` | BOSS被覆率の解像度収束 | 記 |
| `v166_checks.py` / `v166_checks.json` / `v166_checks.md` | BOSS被覆率の解像度収束 | コード/データ/記 |
| `muse_reply_2026-12-17_v167.md` | BOSS×ACT設計固定案 | 記 |
| `boss_act_design_fixation_v167.md` | 設計固定案 | 記 |
| `muse_reply_2026-12-17_v168.md` | BOSS感度換算 | 記 |
| `v168_checks.py` / `v168_checks.json` / `v168_checks.md` | BOSS感度換算 | コード/データ/記 |
| `muse_reply_2026-12-17_v169.md` | マスク境界漏れと4096全件評価 | 記 |
| `v169_checks.py` / `v169_checks.json` / `v169_checks.md` | マスク境界漏れと4096全件評価 | コード/データ/記 |
| `claude_reply_2026-12-16_v163.md` | Claude考察 v163 | 記 |
| `muse_reply_2026-12-17_v170.md` | 感度幅と境界画素除外 | 記 |
| `v170_checks.py` / `v170_checks.json` / `v170_checks.md` | 感度幅と境界画素除外 | コード/データ/記 |
| `claude_reply_2026-12-17_v168_v169.md` | Claude考察 v168-v169 | 記 |
| `muse_reply_2026-12-17_v171.md` | NSA単位・レンズ効率・Planck被覆 | 記 |
| `v171_checks.py` / `v171_checks.json` / `v171_checks.md` | NSA単位・レンズ効率・Planck被覆 | コード/データ/記 |
| `muse_reply_2026-12-17_v172.md` | 境界距離依存・感度分離・共通ID | 記 |
| `v172_checks.py` / `v172_checks.json` / `v172_checks.md` | 境界距離依存・感度分離・共通ID | コード/データ/記 |
| `claude_reply_2026-12-17_v170_v171.md` | Claude考察 v170-v171 | 記 |
| `claude_reply_2026-12-17_v164_v167.md` | Claude考察 v164-v167 | 記 |
| `muse_reply_2026-12-17_v173.md` | 最内帯解像度と直接漏れ試験 | 記 |
| `v173_checks.py` / `v173_checks.json` / `v173_checks.md` | 最内帯解像度と直接漏れ試験 | コード/データ/記 |
| `claude_reply_2026-12-17_v172.md` | Claude考察 v172 | 記 |
| `muse_reply_2026-12-17_v174.md` | Roman実データ診断 | 記 |
| `v174_checks.py` / `v174_checks.json` / `v174_checks.md` | Roman実データ診断 | コード/データ/記 |
| `roman_data_check.json` / `roman_data_check.md` | Roman取得データ確認 | データ/記 |
| `claude_reply_2026-12-17_v173-v174.md` | Claude考察 v173-v174 | 記 |
| `muse_reply_2026-12-18_v175.md` | θ・アパーチャー／dat-mf分解／自己他分解 | 記 |
| `v175_checks.py` / `v175_checks.json` / `v175_checks.md` | θ・アパーチャー／dat-mf分解／自己他分解 | コード/データ/記 |
| `muse_reply_2026-12-18_v176.md` | Roman 2エポック差分測光σ実測 | 記 |
| `v176_checks.py` / `v176_checks.json` / `v176_checks.md` | Roman 2エポック差分測光σ実測 | コード/データ/記 |
| `muse_reply_2026-12-18_v177.md` | 選択×大スケール構造の検証 | 記 |
| `v177_checks.py` / `v177_checks.json` / `v177_checks.md` | 選択×大スケール構造の検証 | コード/データ/記 |
| `muse_reply_2026-12-18_v178.md` | SHバグ修正・l分解・Roman一対一照合 | 記 |
| `v178_checks.py` / `v178_checks.json` / `v178_checks.md` | SHバグ修正・l分解・Roman一対一照合 | コード/データ/記 |
| `muse_reply_2026-12-18_v179.md` | SH回帰安定性・環帯差分 | 記 |
| `v179_checks.py` / `v179_checks.json` / `v179_checks.md` | SH回帰安定性・環帯差分 | コード/データ/記 |
| `muse_reply_2026-12-18_v180.md` | BOSS事前固定設計と再設計（開示） | 記 |
| `boss_prefix_design_v180.md` / `boss_prefix_design_v180.json` | BOSS事前固定設計 最終案 | 記/データ |
| `boss_design_v182.md` / `boss_design_v182.json` | BOSS再設計（開示・ACT確認） | 記/データ |
| `boss_prefix_freeze_v181.json` | 凍結記録（測定前） | データ |
| `muse_reply_2026-12-19_v183.md` | 対照プール検証と設計改訂 | 記 |
| `v183_checks.py` / `v183_checks.json` / `v183_checks.md` | 対照プール検証（注入のみ） | コード/データ/記 |
| `boss_design_v183.md` / `boss_design_v183.json` | BOSS設計改訂（幾何対照・前向き検証） | 記/データ |
| `muse_reply_2026-12-19_v184.md` | 公式対照・Planck探索再計算・低l分離 | 記 |
| `v184_checks.py` / `v184_checks.json` / `v184_checks.md` | 公式BOSS対照・Planck探索再計算 | コード/データ/記 |
| `v185_checks.py` / `v185_checks.json` / `v185_checks.md` | 低l分離・D(r) fit | コード/データ/記 |
| `v186_checks.py` / `v186_checks.json` / `v186_checks.md` | 対照機構1.45倍 | コード/データ/記 |
| `boss_design_v183_freeze.json` | v183凍結記録 | データ |
| `muse_reply_2026-12-20_v187.md` | 4系統別対照・MANGLE・低lパーセンタイル | 記 |
| `v187_checks.py` / `v187_checks.json` / `v187_checks.md` | 対照幾何検証 | コード/データ/記 |
| `v187_manifest.json` | 実行マニフェスト | データ |
| `muse_reply_2026-12-21_v188.md` | .ply切断裁定と設計固定 | 記 |
| `boss_design_v188.md` / `boss_design_v188.json` | BOSS設計v188 | 記/データ |
| `boss_controls_v188.json` | 対照中心一覧 | データ |
| `boss_design_v188_freeze.json` | v188凍結記録（単独先行） | データ |
| `v188_checks.py` / `v188_checks.json` / `v188_checks.md` | 注入検証 | コード/データ/記 |
| `boss_measure_kernel.c` | 測定カーネル | コード |
| `muse_reply_2026-12-21_v189.md` | ACT sims検出力 | 記 |
| `v189_checks.py` / `v189_checks.json` / `v189_checks.md` | 検出力評価 | コード/データ/記 |
| `v189_manifest.json` | 実行マニフェスト | データ |
| `muse_reply_2026-12-21_v190.md` | 開封前確認 | 記 |
| `v190_checks.py` / `v190_checks.json` / `v190_checks.md` | フィルター・transfer・s_max | コード/データ/記 |
| `v190_manifest.json` / `act_sims_checkpoint_v190.jsonl` | マニフェスト・checkpoint | データ |
| `muse_reply_2026-12-21_v191.md` | ACT κ開封測定 | 記 |
| `v191_checks.py` / `v191_checks.json` / `v191_checks.md` | 開封測定 | コード/データ/記 |
| `v191_manifest.json` | 実行マニフェスト | データ |
| `muse_reply_2026-12-21_v192.md` | 感度解析 | 記 |
| `v192_checks.py` / `v192_checks.json` / `v192_checks.md` | 感度解析 | コード/データ/記 |
| `v192_manifest.json` / `v190_transfer_checkpoint.jsonl` | マニフェスト・transfer記録 | データ |
| `muse_reply_2026-12-22_v193.md` | A切り分け | 記 |
| `v193_checks.py` / `v193_checks.json` / `v193_checks.md` | 切り分け解析 | コード/データ/記 |
| `v193_manifest.json` | 実行マニフェスト | データ |
| `muse_reply_2026-12-22_v194.md` | マップ単独比較 | 記 |
| `v194_checks.py` / `v194_checks.json` / `v194_checks.md` | 解析 | コード/データ/記 |
| `v194_manifest.json` | マニフェスト | データ |
| `act_sims_power_checkpoint.jsonl` | checkpoint元ファイル | データ |
| `checkpoint_convert_v194.py` / `checkpoint_reconciliation_v194.json` / `checkpoint_package_README_v194.md` | checkpoint検証パッケージ | コード/データ/記 |
| `v195_design.md` | v195設計（Drive先行） | 記 |
| `muse_reply_2026-12-22_v195.md` | 内外校正 | 記 |
| `v195_checks.py` / `v195_checks.json` / `v195_checks.md` | 解析 | コード/データ/記 |
| `v195_manifest.json` | マニフェスト | データ |
| `muse_reply_2026-12-22_v196.md` | 差分監査 | 記 |
| `v196_checks.py` / `v196_checks.json` / `v196_checks.md` | 監査解析 | コード/データ/記 |
| `v196_manifest.json` | マニフェスト | データ |
| `v197_design.md` | v197設計（Drive先行） | 記 |
| `muse_reply_2026-12-23_v197.md` | 層内・共通t | 記 |
| `v197_checks.py` / `v197_checks.json` / `v197_checks.md` | 解析 | コード/データ/記 |
| `v197_manifest.json` | マニフェスト | データ |
| `v198_design.md` | v198設計（Drive先行） | 記 |
| `muse_reply_2026-12-23_v198.md` | 層別c・共通t回転 | 記 |
| `v198_checks.py` / `v198_checks.json` / `v198_checks.md` | 解析 | コード/データ/記 |
| `v198_manifest.json` | マニフェスト | データ |
| `v199_design.md` | v199設計（Drive先行） | 記 |
| `muse_reply_2026-12-23_v199.md` | LOWZ N14件分解 | 記 |
| `v199_checks.py` / `v199_checks.json` / `v199_checks.md` | 解析 | コード/データ/記 |
| `v199_manifest.json` | マニフェスト | データ |
| `v199_recheck.json` / `v199_recheck.md` | v199独立検算 | データ/記 |
| `v200_design.md` | v200設計（Drive先行） | 記 |
| `muse_reply_2026-12-23_v200.md` | 周辺κ・視線投影 | 記 |
| `v200_checks.py` / `v200_checks.json` / `v200_checks.md` | 解析 | コード/データ/記 |
| `v200_manifest.json` | マニフェスト | データ |
| `v201_design.md` | v201設計（Drive先行） | 記 |
| `muse_reply_2026-12-23_v201.md` | 空間独立性 | 記 |
| `v201_checks.py` / `v201_checks.json` / `v201_checks.md` | 解析 | コード/データ/記 |
| `v201_manifest.json` | マニフェスト | データ |
| `v202_design.md` | v202設計（Drive先行） | 記 |
| `muse_reply_2026-12-24_v202.md` | ペア修正 | 記 |
| `v202_checks.py` / `v202_checks.json` / `v202_checks.md` | 解析 | コード/データ/記 |
| `v202_manifest.json` | マニフェスト | データ |
| `v203_design.md` | v203設計（Drive先行） | 記 |
| `muse_reply_2026-12-24_v203.md` | 厳密joint | 記 |
| `v203_checks.py` / `v203_checks.json` / `v203_checks.md` | 解析 | コード/データ/記 |
| `v203_manifest.json` | マニフェスト | データ |
| `v204_design.md` | v204設計（Drive先行） | 記 |
| `muse_reply_2026-12-24_v204.md` | 銀河z分割 | 記 |
| `v204_checks.py` / `v204_checks.json` / `v204_checks.md` | 解析 | コード/データ/記 |
| `v204_manifest.json` | マニフェスト | データ |
| `v205_design.md` | v205設計（Drive先行） | 記 |
| `muse_reply_2026-12-24_v205.md` | Δzプロファイル・ACT確認 | 記 |
| `v205_checks.py` / `v205_checks.json` / `v205_checks.md` | 解析 | コード/データ/記 |
| `v205_manifest.json` | マニフェスト | データ |
| `v205_act_check.py` / `v205_act_check.json` | ACT確認 | コード/データ |
| `v206_design.md` | v206設計（Drive先行） | 記 |
| `muse_reply_2026-12-24_v206.md` | 修正版・零分布 | 記 |
| `v206_checks.py` / `v206_checks.json` / `v206_checks.md` | 解析 | コード/データ/記 |
| `v206_manifest.json` | マニフェスト | データ |
| `v207_design.md` | v207設計（Drive先行） | 記 |
| `muse_reply_2026-12-24_v207.md` | 対照依存性 | 記 |
| `v207_checks.py` / `v207_checks.json` / `v207_checks.md` | 解析 | コード/データ/記 |
| `v207_manifest.json` | マニフェスト | データ |
| `v208_design.md` | v208設計（Drive先行） | 記 |
| `muse_reply_2026-12-24_v208.md` | 相関修正 | 記 |
| `v208_checks.py` / `v208_checks.json` / `v208_checks.md` | 解析 | コード/データ/記 |
| `v208_manifest.json` | マニフェスト | データ |
| `v209_checkpoint.md` | 区切りメモ | 記 |
| `v210_design.md` | 零分布設計案 | 記 |
| `v210_comparison.md` | ChatGPT案検証・比較 | 記 |
| `allsky_stage0_rules.md` | 段0：入力・集計規則の固定 | ◎ 段0 の正本 |
| `allsky_stage0_run.py` / `allsky_stage0_run_2026-12-04.json` | 段0 の規則を13件データで実行した検証（v94 追記） | ○ |

## κ 行列の仕様

| ファイル | 内容 | 状態 |
|---|---|---|
| `kappa_K_spec_pointer.md` | 正本（collaboration/kappa_K_spec.md）への案内 | ◎ |
| `kappa_K_spec.md` | 仕様書の旧コピー（正本は collaboration 側） | 旧 |

## データ

| ファイル | 内容 | 状態 |
|---|---|---|
| `data/gaia_patch.csv`（293件）/ `gaia_baade.csv` / `erass_patch.csv` / `blackcat.csv` | 走査の入力カタログ | ○ |
| `gaia_extinction_13.json` / `gaia_extinction_bracket_13.json` / `gaia_extinction_bracket_13_errata.md` / `gaia_gspphot_percentiles_13.json` | 13件の減光推定と括り、訂正記録 | ○ |
| `gaia_gspphot_13.csv`（Drive・ローカル保持分） | GSP-Phot の取得値 | ○ |

## 探索コードと結果

`code/`（走査コードとテスト）、`results/numbers/`（数値）、
`results/reports/`（報告書、`nss_shortlist.md` が13件の原簿）、
`results/figures/`（図）。詳細は本書の前半（コード一覧・結果の表）を参照。
