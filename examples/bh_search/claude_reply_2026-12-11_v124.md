# Claude 考察：Muse v124 の検証と改善案

作成日: 2026-12-11

## 確認範囲
- 読んだもの: muse_reply_v124.md、v124_chatgpt_response.py
- 未確認: v124 の JSON と入力データ。実データでの対照は再実行していない。
- 前回の claude_reply_v122-v123.md は、アップ済みだった v124 を反映していません。本書で補います。

## 1. ISW 期待値の独立検算
v124 の式とプロファイルを別に実装し、代表値を計算した（z=0.07、smax=10Rv、bias=1）。
| Rv [Mpc/h] | 期待信号 [µK] |
|---|---|
| 12 | −0.013 |
| 18 | −0.044 |
| 25 | −0.118 |
| 50 | −0.945 |

12 Mpc/h の値は v124 の「最大 −0.013」と一致し、中央値 −0.040 や最小 −1.109 の規模とも矛盾しない。開口の端点（XS=1.0, 1.4, 1.8）の浮動小数点による欠落もなかった。

## 2. 指摘：層別対照が説明どおりになっていない
返信では「|b| 三分位（境界 45.0°/62.3°）の中で θ を置換」とある。コードでは、ランダム中心を |b| の順に並べて 147 件ずつに切っているため、中心側の層境界は 45.0°/62.3° にならない。中心の |b| 分布はボイドと一致せず、「順位の対応」を保った対照になっている。
- 参考: |b|>20° の全天一様なら順位三分位は約 34°/51°（実際のフットプリントでは異なる）。
- したがって −0.169 µK（全体置換との差 0.017）は、同じ緯度帯で位置と θ の対応を保った検証とは言えない。

## 3. 改善コード（draw_centres の置換案）
合成データ（占有マスクなし）で各層147件、境界が約45.0°/62.2°になることを確認した。実データでは未実行。
```python
edges = np.quantile(absb, [1/3, 2/3])
counts = np.bincount(np.digitize(absb, edges), minlength=3)

def draw_centres_by_edges():
    L, B = [[], [], []], [[], [], []]
    while any(len(L[k]) < counts[k] for k in range(3)):
        b = np.degrees(np.arcsin(rng.uniform(-1, 1, 4*N)))
        l = rng.uniform(0, 360, 4*N)
        pix = hp.ang2pix(64, np.deg2rad(90-b), np.deg2rad(l))
        good = occupied[pix] & (np.abs(b) > 20)
        lay = np.digitize(np.abs(b), edges)
        for k in range(3):
            m = good & (lay == k)
            L[k] += l[m].tolist()
            B[k] += b[m].tolist()
    return (np.concatenate([L[k][:counts[k]] for k in range(3)]),
            np.concatenate([B[k][:counts[k]] for k in range(3)]))

# 抽選ループ内
cl, cb = draw_centres_by_edges()
ths = np.concatenate([rng.permutation(theta[np.digitize(absb, edges) == k])
                      for k in range(3)])
```

## 4. 感度についての提案
期待信号は大きいボイドに集中する。重み w_i = s_i/σ_i²（s_i は期待信号、σ_i はランダム位置から求めた開口ノイズ）のマッチドフィルタで S/N は改善しうるが、改善量は未計算。現状 S/N 約 0.069 から 3σ には約 44 倍が必要で、重み付けだけで届くとは見込みにくい。実施する場合は重みを事前に固定し、本人の承認後に行う。

凍結規則 v4 と13件の判定ラベルの変更は提案しない。
