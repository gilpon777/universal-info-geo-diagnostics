# 全天走査 段0：入力・集計規則の固定（2026-12-04）

設計 `allsky_scan_design.md`（追記2 まで反映）の段0。
走査の実施に先立ち、入力と数え方をここで固定する。
変更する場合は理由・対象データ・比較結果・ハッシュを
残し、別バージョンとして管理する。

## 1. 入力テーブルと取得列

- 対象テーブル：gaiadr4.nss_two_body_orbit を主入力とし、
  段3 で rvs_two_body_orbit、bh_two_body_orbit、
  vari_compact_companion、nss_masses を照合に使う。
- 取得列はクエリ仕様として先に固定し、クエリ文ごと
  保存する。**bit_index と correlations は明示的に
  含める**（v68/v69 の教訓：要求しなかった列の不在を
  「無い」と書かない）。
- 「無い」という主張は、取得した列の範囲内でのみ
  行う。要求していない項目は「未取得」と記録する。

## 2. ID の扱い

- source_id / solution_id は文字列または Python int
  として扱い、JavaScript の Number に載せない
  （2^53 を超え、丸めが発生する）。
- 照合は source_id で行い、解の同一性は
  source_id × solution_type × subtype で見る
  （solution_id はテーブル内で単一定数の場合がある）。

## 3. 数え方（3つの数を分ける）

- n_solution_rows：解の行数。
- n_unique_source_id：重複を除いた天体数。
- n_unique_systems：同一連星系と判断できる系の数
  （判断規則は段1 の実施時に固定し、ここでは未定義
  として残す）。
- 各段の報告では、処理した行数と天体数の両方を書く。
- 実例（手元の13件データ）：NSS 解は 18 行 /
  11 天体（13件中2件は NSS 軌道なし）。全天の
  5,901,111 は解の行数である。

## 4. 段1 の対象とする解の種類

- f_phot_proxy のふるいは、天体測定の半長軸
  （semi_major_axis）を持つ解に適用する：
  Orbital、AstroSpectroSB1、OrbitalAlternative。
- 1天体に複数の解がある場合の代表解の選択順位は
  Orbital ＞ AstroSpectroSB1 ＞ OrbitalAlternative
  とする（13件の判定で使った順位と同じ）。ただし
  段1 の件数集計は全行に対して行い、代表解への
  絞り込みは段2 以降で行う。
- SB1 解は f_phot_proxy の対象外とし、段3 の
  整合性照合（S_split 等）で扱う。

## 5. 形式の吸収

- ESA 応答（配列形式）と ARI 応答（辞書形式）の
  両方を同じ内部表現に変換する読み込み層を使う。
- 読み込み層は、段1 の前に手元の13件データで
  検証する（同じ入力から同じ結果が出ること）。
  これが設計の実施順序でいう「13件での検証」であり、
  段0 の完了条件に含める。

## 6. 状態の語彙

- 検出の記録：detected（実測）、p_detect_estimated
  （モデル推定）、p_detect_validation（注入回収に
  よる推定の妥当性）を分ける。
- 失敗の記録：known_positive_recovery_failure、
  classification_failure、input_incomplete、
  crossmatch_unresolved の4状態に、原因段階と
  原因コードを添える。
- 入力が無い場合は input_incomplete とし、
  「存在しない」とは書かない。

## 7. 閾値と保留

- f_phot_proxy の段切りは 0.1 / 3 / 7.58（結果を
  見る前に固定）。BH の有無の境界ではない。
- 代表値が閾値未満でも、誤差区間が閾値をまたぐ
  対象は落とさず保留して次段へ残す。相関が取得
  できた対象では完全共分散の区間を併記する。

## 8. 停止条件

- 429 / 503 が返ったらその日は止める。再試行で
  押し切らない。
- 件数の不一致が出たら、再集計で解消してから
  先へ進む（v62 の教訓）。

## 未決（段0 では決めない）

- n_unique_systems の判断規則。
- バルク取得の経路（ダウンロード製品か分割クエリか）。
- 走査ラベルの正式名称。
- 段4（感度測定）を段1〜3 の前後どちらで行うか。
