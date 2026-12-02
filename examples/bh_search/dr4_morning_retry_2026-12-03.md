# DR4 今朝の再取得メモ（2026-12-03 朝・判定前）

状態: 下書きメモ。公開用ではない。研究チャット（新しいコード作成）での今朝の作業用に、昨夜の取得結果から再試行の段取りだけをまとめたもの。

## 昨夜の到達点（2026-12-02 夜）

- 13/13 対応付け確定（dr3_neighbourhood、probable_match=1）。DR4 軌道解は #1・#2・#3・#11 が新規、#5・#10 は軌道解なし（ORBIT_ABSENT）。
- GSP-Phot は 13/13 取得済み（DR3 では 10/13）。#8・#1・#10 の DR3 欠測が埋まり、#12 は DR3 の 2.6713 → DR4 0.4144 と大きく変わった。
- 返信 v59・CSV v2 を GitHub へ公開済み（最終コミット acaa695）。BH1 の f の公表値 7.663 は、表の列からの再計算（NSS 8.72／BH テーブル 8.27、独立誤差 MC 中央値 8.273）では再現できず、調査事項として残っている。
- 判定は未実施。入力 JSON は未組立（TGE 待ち）。

## 今朝やること（3件だけ。取得済みの再実行はしない）

実行スクリプトは用意済み（下記）。ESA TAP の混雑が収まった朝に走らせる。

| # | 未取得分 | 昨夜の失敗 | 再試行の要点 |
|---|---|---|---|
| 1 | TGE（total_galactic_extinction_map） | ESA TAP 429 ×8 | クエリは保存済み（下記）。healpix_level=6、a0 は中央値 a0_median を使う |
| 2 | ap_xp_supp（GSP-Phot 補助 3 ライブラリ） | ESA TAP 429 ×7 | クエリは保存済み（下記）。MARCS／OB／A の ag・azero 各3値 |
| 3 | nss_acceleration_astro（#5・#10 の加速度解） | 列一覧の取得が 429 ×6 で、データ取得は未着手 | まず TAP_SCHEMA.columns で列一覧を取り、取れたら `SELECT * … WHERE source_id IN (#5, #10)` |

### 実行方法（スクリプトあり）

- スクリプト: `~/workspace/goals/milky-way-black-hole-search/hidden_files/dr4_retrieval_2026-12-02/run_delayed_retry.py`
  （`tap_query.py` と同じディレクトリで実行すること。出力 JSON はそのディレクトリに並ぶ）
- 内容: 360 秒待ってから TGE（最大4回・60秒間隔）、ap_xp_supp（最大3回）、加速度解は列一覧→データの順に ESA TAP へ再試行する。
- クエリ原文は保存済みファイルにある: 同ディレクトリの `tge_13.json`（TGE・healpix_id 10件）、`ap_xp_supp_13.json`（13件の source_id）、`cols_gaiadr4_nss_acceleration_astro.json`（列一覧クエリ）。

### 注意：ARI ミラーではこの3件は取れない

- ARI ミラーのテーブル一覧（`tap_tables_dr4.json`）に `nss_acceleration_astro`・`ap_xp_supp`・`total_galactic_extinction_map`・`bh_two_body_orbit` は無い。ESA の一覧（`tap_tables_esa_dr4.json`）には `nss_acceleration_astro` と `nss_acceleration_astro_supp` がある。
- 昨夜の `dr4_data/q5_accel.csv` は ARI への問い合わせで「Unknown table gaiadr4.nss_acceleration_astro」と返ったもの。テーブル自体が無いわけではなく、**宛先が違った**だけなので、ESA へ問い直すこと。同じ間違いをしないこと。

## 再取得のあとの段取り

1. 3件がそろったら、TGE（A_G_tge＝a0_median、542.9 nm の単色 A0）を含めて入力 JSON を組み立てる。軌道＋GSP の部分は生 JSON（`dr4_data/` の `*_13.json`）に揃っている。
2. 凍結した参照実装 v4（`dr4_apply_rules_v4.py`）にそのまま流して判定する。基準は変えない。
3. 判定が終わったら、公開用まとめ（別ファイル `dr4_result_summary_2026-12-03_draft.md` に数値入り下書きあり）に結果を入れて本人承認へ。判定後の天球図と他機関比較もそのあと。

## TGE がそれでも取れなかった場合の扱い

- 凍結ルール v4 は、減光が GSP・TGE の「双方とも無い」ときだけ判定保留（入力不足）に倒す。GSP-Phot は 13/13 あるので、TGE 無しでも判定自体は回る（使える減光は GSP のみになる）。
- ただし TGE 側の光度天井（#8 の旗の判定、#12 の TGE 再計算まわり）は開いたままになる。その場合は TGE 依存の箇所だけ理由つきで保留とし、GSP だけで決まる部分と分けて記録する。TGE が無いことを「減光なし」とは扱わない。
- ap_xp_supp が取れなければ、追記5 S4 のとおり感度のみの扱い。加速度解が取れなければ #5・#10 は「対応は確定・解の有無は未確定」のまま判定保留（入力不足）とする。
