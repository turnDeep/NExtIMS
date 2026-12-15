# NExtIMS v3.1 — PubChem-Free, Zero-Rule De Novo EI-MS Structure Elucidation (`Spec2Formula` + `ChimeraMolSynthesizer` + Pairwise Discriminative-Peak Reranker)

**NExtIMS v3.1** は、電子衝撃イオン化マススペクトル（EI-MS）から未知化合物の 2D 化学構造を推定する **順方向（構造 → スペクトル）・逆方向（スペクトル → 構造）・完全ライブラリ不使用 De Novo 構造推定** の統合フレームワークです（NIST17 全 256,036 固有分子・Standard Unseen 400 / Double-Unseen 400 / 実測 Shimadzu GC-MS 2 検体 **両方 Rank #1 完全一致** 検証済み）。

---

## 🏆 最終確定アーキテクチャ（NExtIMS v3.1：PubChem 検索 0%・特定ルール 0・監査バグ全修正済み）

```mermaid
flowchart LR
    S["実測 EI-MS スペクトル<br/>S_obs (1000 m/z)"] --> S1A["Stage 1a: 原子価厳密 分子式予測<br/>Spec2FormulaNet (4.77M)<br/>M+1/M+2 同位体比 + Senior 則完全制約<br/>→ Top-5 物理妥当分子式仮説"]
    S --> S1B["Stage 1b: 初期シード検索<br/>Peak2Graph-LI v3<br/>(NIST17 Train のみ, Top-4, 0.08ms)"]
    S1A --> S2A["Stage 2a: 4 シード同時キメラ合成<br/>ChimeraMolSynthesizer (21.8M)<br/>目標分子式 + 4 シード同時 Cross-Attention<br/>+ 並列ビームサーチ & Round-2 自己精密化"]
    S1B --> S2A
    S2A --> S2B["Stage 2b: 実在性ガイド付き位置異性化探索<br/>RegioPlausibleExplorer (Gen 2)<br/>脱芳香族化禁止 + 置換基/二重結合移動<br/>+ ChEMBL37/COCONUT2 クリティック (INT8 1.06MB)"]
    S2B --> S3["Stage 3: 順方向物理 ＋ v3.1 識別ピーク・ペアワイズ再採点<br/>SR-MGT v1(+v2) → w_m = V_m/(V_m+U_m) + Cauchy 残差<br/>+ 5 係数 Bradley-Terry & 保守的ゲート (noFloor, 純 NumPy 3KB)"]
    S3 --> OUT["最終推定 2D 構造 Top-K<br/>PNG / SVG / SDF 自動描画<br/>(実測 Δ9-THCO & HHCH 両方 #1 完全一致!)"]
```

### 3 段階の設計（すべて過学習前の最適バランス・GRPO 不要）
1. **Stage 1（検索）：`Peak2Graph-LI v3`**（逆方向・40 epoch・Substructure Bit-Masking `p=0.22`）
   - 検索プールは NIST17 Train（236,036 分子）のみ。未知テスト分子や外部化合物は一切含まず、骨格の近い初期シード Top-4 分子を 0.08 ms で取得します。
2. **Stage 2（生成・探索）：`ChemDiff-Editor`（21.7M・24 epoch）＋ 分子式多様性 Pareto 汎用原子グラフ探索**
   - **化学論ベース・冗長特徴量ゼロ設計**：
     - 従来の密 1000-dim パッチ圧縮や推論時リーク源となる正解分子量 $M_{\mathrm{obs}}$ 入力を **完全廃止**。
     - 未知・シード間のピーク差分を **3 つの直交チャンネル（`Unique-Query` / `Unique-Seed` / `Shared`）の疎イオン集合（128 トークン）** として符号化。
     - Encoder の全 Attention Head に **符号付きペア質量差バイアス `Emb(m_i - m_j)`** を注入し、任意イオン間のニュートラルロス（$-15$ $\text{CH}_3$, $-18$ $\text{H}_2\text{O}$, $-42$ $\text{CH}_2\text{CO}$ ケテン脱離 等）や置換シフトを $M_{\mathrm{obs}}$ なしで直接読み取ります。
     - **2-Round ニューラル自己精密化**：Round 1 で生成した最良候補を新たなシードとして再投入し、多段階の構造編集（例：側鎖伸長＋アセチル化）を純ニューラルのみで完結させます。
   - **分子式多様性 Pareto ビーム**：同一分子式からは最大 1 親までとし、「`SR-MGT v1` 上位 2 ＋ `Peak2Graph-LI v3` 上位 2」を比率なしで均等展開することで、同重体 1 家族への局所最適トラップを防ぎます。
   - **完全汎用な 5 基本操作のみ**：全有機化合物に共通する「1 原子追加・末端 1 原子削除・元素置換・結合次数変更・1 ホップ結合移動/末端移動」のみを実行し、全候補を **RDKit 一般互変異性体正規化（`TautomerEnumerator.Canonicalize`）** に通して不安定エノール等の非物理構造を自動排除します。
3. **Stage 3（最終採点）：`Pure SR-MGT v1` 単体のみ（足し算比率ゼロ）**
   - `Peak2Graph` を最終スコアに混ぜるのを完全にやめ、単一の順方向物理予測モデル `SR-MGT v1`（Graphormer + Physics-Constrained Subgraph Mass-Routing）の予測スペクトルと実測スペクトルの一致度のみでランキングします。

---

## 📊 全検証結果（すべて 0% テストリーク）

### 1. PubChem 不使用 De Novo 構造推定の進化（未知テスト 400 化合物）

| 世代・手法（すべて 0% PubChem・特定ルール 0） | Valid | **Exact@1** | **Formula@1** | **Pool Recall** | **MACCS-Tan** | 検証ログ |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 旧 De Novo V3（白紙生成） | — | 15.00% | — | — | — | [`denovo_v3_pubchem_verification.json`](results/inverse_ms/denovo_v3_pubchem_verification.json) |
| `Spec2Mol-GRPO`（白紙 De Novo + 350 step GRPO） | 100.0% | 38.25% | 71.25% | — | 0.7066 | [`denovo_grpo_verification.json`](results/inverse_ms/denovo_grpo_verification.json) |
| `RAG-Mol-Editor v1`（純ニューラル SFT 20 ep） | 100.0% | 46.75% | 75.25% | — | 0.7499 | [`rag_mol_editor_verification.json`](results/inverse_ms/rag_mol_editor_verification.json) |
| `RAG-Mol-Editor v1 + GRPO`（純ニューラル 400 step） | 100.0% | 46.00% | 75.00% | — | 0.7603 | [`rag_mol_editor_grpo_verification.json`](results/inverse_ms/rag_mol_editor_grpo_verification.json) |
| `RAG-Mol-Editor v1` ＋ 汎用グラフ探索（固定比率 `0.65:0.35`, SFT のみ） | 100.0% | 52.75% | 77.50% | — | 0.7760 | [`universal_graph_search_sft_only_verification.json`](results/inverse_ms/universal_graph_search_sft_only_verification.json) |
| NExtIMS v2.0：`RAG-Mol-Editor v1` ＋ Pareto ＋ `Pure SR-MGT v1`（比率 0） | 100.0% | 55.50% | 77.00% | — | 0.7808 | [`final_ratio_free_formula_diverse_verification.json`](results/inverse_ms/final_ratio_free_formula_diverse_verification.json) |
| **`ChemDiff-Editor`（純ニューラル生成のみ・探索なし）** | **100.0%** | **52.25%** (+5.50 pt) | **80.50%** | 58.75% | 0.7797 | [`chemdiff_editor_verification.json`](results/inverse_ms/chemdiff_editor_verification.json) |
| NExtIMS v2.1：`ChemDiff-Editor` ＋ Pareto ＋ `Pure SR-MGT v1` | 100.0% | 61.50% | 83.25% | 71.75% | 0.8146 | [`chemdiff_editor_verification.json`](results/inverse_ms/chemdiff_editor_verification.json) |
| **v3.0 純ニューラル（`Spec2Formula` + `ChimeraMolSynthesizer`）** | **100.0%** | **55.50%** (+3.25 pt) | 80.75% | **62.50%** | 0.7909 | [`nextims_v3_verification.json`](results/inverse_ms/nextims_v3_verification.json) |
| **v3.0 + `RegioPlausibleExplorer` (`Pure SR-MGT v1`)** | **100.0%** | **64.00%** (+2.50 pt) | **84.75%** | **73.50%** | **0.8215** | [`nextims_v3_verification.json`](results/inverse_ms/nextims_v3_verification.json) |
| **🏆 NExtIMS v3.0 最終確定 (`Dual SR-MGT v1+v2`, 監査バグ修正済)** | **100.0%** | **64.25%** (+2.75 pt) | **86.00%** | **73.50%** | **0.8213** | [`nextims_v3_verification.json`](results/inverse_ms/nextims_v3_verification.json) |

> **実測 Shimadzu GC-MS 2 検体（未知の $\Delta^9$-THCO・HHCH、0% PubChem、NExtIMS v3.1 `noFloor`）**：
> - **$\Delta^9$-THCO（`C23H32O3`, MW 356）**：**🏆 Rank #1 完全一致（`margin = +0.8778 >= tau 0.4351`、`MACCS = 1.000`, `ECFP4 = 1.000`）** 🥇 — 従来の 3 コサインでは数学的に 1 位にできなかった壁を、識別ピーク重み $w_m = V_m / (V_m + U_m)$＋Cauchy ロバスト残差＋Bradley-Terry ゲートで突破！
> - **HHCH（`C22H34O2`, MW 330）**：**🏆 Rank #1 完全一致（`MACCS = 1.000`, `ECFP4 = 1.000`）** 🥇

### 1b. 完全 Double-Unseen 400（全モデル 100% 未知・厳密 4 分割ゼロリーク）での比較検証（v2.1 → v3.1）

`Peak2Graph`・`Spec2Formula`・`Chimera`・`SR-MGT v1/v2` **すべてにとって 100% 未知の 400 化合物**（`v3.1` 採点器の誤差スケール校正 `1,000`・Bradley-Terry 学習 `200`・ゲート調整 `150` はすべてテストと完全独立）での比較結果です（[`v31_pairwise_ranker_verification.json`](results/inverse_ms/v31_pairwise_ranker_verification.json) / [`nextims_v3_verification.json`](results/inverse_ms/nextims_v3_verification.json)）：

| 手法（0% PubChem 検索・ルール 0・バグ修正済み） | **PoolRecall** | **Exact@1** | **増分 (vs v3.0)** | **実測 $\Delta^9$-THCO** | **実測 HHCH** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline v2.1（無濾過 GraphGA Gen 2） | 61.00% | 38.50% | -1.75 pt | Top-5 外 | #1 EXACT |
| v2.2（`ChemDiff` + ChEMBL37/COCONUT2 クリティック） | 61.75% | 40.25% | ±0.00 pt | #5 (SS1.0) | #1 EXACT |
| v3.0（`Spec2Formula` + `Chimera` + `RegioPlausible` + `Dual v1+v2`） | **64.75%** | 40.25% | 基準 | #4 (v1) | #1 EXACT |
| **🏆 NExtIMS v3.1 採用（`noFloor`・装置下限非依存・汎用版）** | **64.75%** | **42.25%** | **+2.00 pt**（16勝8敗） | **🏆 #1 EXACT!** | **🏆 #1 EXACT!** |
| 参考：NExtIMS v3.1（`floor=0.005`・NIST 向け） | **64.75%** | **43.50%** | **+3.25 pt**（17勝4敗） | 未ゲート時 #1 | **🏆 #1 EXACT!** |

### 2. 固定比率撤廃アブレーション（Clean 400 / RealSim GC-MS 400 / 実測 Shimadzu GC-MS 2 検体）

実測機器特有の低強度カットオフ（1.5%）・強度揺らぎ・$m/z$ 傾きバイアスを再現した **RealSim 400** および実測 Shimadzu GC-MS 2 検体（未知の $\Delta^9$-THCO・HHCH）で、あらゆる融合方式を横並び検証しました。

| スコアリング方式 | **NIST17 Clean (400)** | **NIST17 RealSim (400)** | **実測 $\Delta^9$-THCO** | **実測 HHCH** | 検証ログ |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Z-score (`0.5:0.5`) / RRF | 44.50% / 39.50% | — | #26 / #43 | #1 / #1 | [`adaptive_scoring_3methods_verification.json`](results/inverse_ms/adaptive_scoring_3methods_verification.json) |
| 14 次元不確実性メタ・スコアラー（Val 学習） | 49.50% | — | #19 | #3 | [`adaptive_scoring_3methods_verification.json`](results/inverse_ms/adaptive_scoring_3methods_verification.json) |
| 画素 L2 ベイズ対数尤度（`1:1`） | 51.50% | — | #328（崩壊） | #169（崩壊） | [`adaptive_scoring_3methods_verification.json`](results/inverse_ms/adaptive_scoring_3methods_verification.json) |
| 2-Param 校正済みコサイン (`0.813:0.187`) | 56.75% | — | #5 | プール外 | [`best_calibrated_cosine_verification.json`](results/inverse_ms/best_calibrated_cosine_verification.json) |
| クエリ動的適応 `w_fwd(q)`（アプローチ A） | 47.00% | 41.50% | #13 | プール外 | [`ratio_free_a_vs_b_verification.json`](results/inverse_ms/ratio_free_a_vs_b_verification.json) |
| 単一ノイズ拡張 Bi-Encoder EBM（アプローチ B） | 16.25% | 13.25% | #6 | プール外 | [`ratio_free_a_vs_b_verification.json`](results/inverse_ms/ratio_free_a_vs_b_verification.json) |
| 旧・固定比率 `0.65:0.35`（同一最終プール） | 51.50% | 46.75% | #2 | #1 | [`final_ratio_free_formula_diverse_verification.json`](results/inverse_ms/final_ratio_free_formula_diverse_verification.json) |
| **最終確定：`Pure SR-MGT v1` 単体（比率 0！）** | **55.50% (+4.00 pt)** | **48.50% (+1.75 pt)** | **#4**（Top-4 全 `C23H32O3`） | **#1 EXACT MATCH!** 🥇 | [`final_ratio_free_formula_diverse_verification.json`](results/inverse_ms/final_ratio_free_formula_diverse_verification.json) |

> **検証から得た設計原則**：
> - 画素 L2 尤度は実測 GC-MS のノイズカットで崩壊し、単一 Bi-Encoder は 1 原子差の異性体識別解像度が不足（`16.25%`）。
> - **逆方向（`Peak2Graph-LI v3`）は検索と多様性探索に専念させ、最終採点は `Pure SR-MGT v1` 単体（比率ゼロ）にする**ことで、NIST17 Clean・RealSim GC-MS・実測 2 検体すべてで高い一貫性と汎用性を両立しました。

---

### 3. コンポーネント単体およびライブラリ検索ベンチマーク（NIST17 256,036 分子）

#### 順方向スペクトル予測（Molecule → EI-MS）
| モデル | Val 3k Cosine | Test 5k Cosine | Full Test 25.5k | Double-Unseen 1k | 検証ログ |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`SR-MGT v1`**（単体・最終採点採用） | 0.86752 | 0.86587 | **0.86687** | 0.86696 (0.87071) | [`srmgt_single_forward_verification.json`](results/inverse_ms/srmgt_single_forward_verification.json) |
| `SR-MGT v2`（Full 4L Graphormer + Bit-Masking） | — | 0.86381 | — | — | [`srmgt_v2_verification.json`](results/inverse_ms/srmgt_v2_verification.json) |
| `SR-MGT v1 + v2 Blend` | — | **0.87200** | — | **0.87938** (`SS=0.8920`) | [`dual_3model_srmgt_v1_v2_verification.json`](results/inverse_ms/dual_3model_srmgt_v1_v2_verification.json) |
| `UniMS`（単一双方向統合モデル・順方向ヘッド） | — | — | — | 0.8614 (`SS=0.8747`) | [`unims_verification.json`](results/inverse_ms/unims_verification.json) |

#### 逆方向検索・ライブラリ再ランク（EI-MS → Molecule）
| モデル | Full 10k Test (`Iso / MW / Open-10k`) | Double-Unseen 1,006 (`Iso / MW / Open-10k`) | 検証ログ |
| :--- | :---: | :---: | :--- |
| **`Peak2Graph-LI v3`**（単体・0.08 ms/query） | **81.47% / 94.34% / 91.85%** | 79.95% / 94.14% / 92.15% | [`peak2graph_v3_verification.json`](results/inverse_ms/peak2graph_v3_verification.json) |
| `UniMS`（単一 `.pt` 自己再ランク） | — | 83.78% / 95.23% / 96.02% | [`unims_verification.json`](results/inverse_ms/unims_verification.json) |
| 3-Model Dual（`Peak2Graph v3 + SR-MGT v1&v2`） | — | **84.59% / 95.73% / 96.92%** (`Tan@1=0.9815`) | [`dual_3model_srmgt_v1_v2_verification.json`](results/inverse_ms/dual_3model_srmgt_v1_v2_verification.json) |

> **参考：PubChem Live API 併用モード（[`inverse_ms/identify_with_pubchem.py`](inverse_ms/identify_with_pubchem.py)）**  
> 未知実測 Shimadzu GC-MS 検体に対し、手動候補ゼロ・ファイル名非参照の完全ブラインド同定で **$\Delta^9$-THCO（CID:198013, `SS=0.8660 / Log=0.9288`）** および **HHCH（CID:172874483, `Raw=0.8597 / SS=0.9212 / Log=0.9454`）** をいずれも 25〜30 秒で **Rank #1 完全同定**。

---

## 🚀 クイックスタート（NExtIMS v3.0 最終アーキテクチャ）

### 1. ワンコマンド一括学習（キャッシュ構築 → NExtIMS v3.0 学習・既存ステージ自動スキップ対応）

```bash
python inverse_ms/run_v2_pipeline.py --nist-dir data --work-dir paper_runs/v2_final
```

### 2. 未知スペクトルからの完全 PubChem 不使用 2D 構造推定（＋ PNG / SVG / SDF 自動描画）

```bash
# ワンコマンド推論 ＋ 高品位 2D 構造描画（X11/libXrender 不要のヘッドレス対応）
python inverse_ms/run_v2_pipeline.py \
    --work-dir paper_runs/v2_final \
    --predict path/to/your_gcms_peaks.txt \
    --top-k 10 \
    --out-json paper_runs/v2_final/prediction_result.json

# 個別 CLI 実行（elucidate_denovo_final.py + render_predicted_2d.py）
python inverse_ms/elucidate_denovo_final.py \
    --spectrum path/to/your_gcms_peaks.txt \
    --data-root paper_runs/v2_final \
    --p2g-ckpt paper_runs/v2_final/exp_peak2graph_inverse_v3/peak2graph_li_v3_best.pt \
    --srmgt-ckpt paper_runs/v2_final/exp_srmgt_forward/srmgt_forward_best.pt \
    --s2f-ckpt paper_runs/v2_final/exp_nextims_v3/v3_spec2formula_best.pt \
    --chimera-ckpt paper_runs/v2_final/exp_nextims_v3/v3_chimera_synthesizer_best.pt \
    --top-k 10 \
    --out-json results/denovo_prediction.json

python inverse_ms/render_predicted_2d.py --json results/denovo_prediction.json --top-k 10
```

### 3. 各ステージの個別学習スクリプト（再現実行）

```bash
# Stage 1: 逆方向シード検索モデル Peak2Graph-LI v3 (40 ep)
python inverse_ms/train_inverse_peak2graph_v3.py --data-root /path/to/nextims_data

# Stage 3: 順方向物理モデル SR-MGT v1 (32 ep)
python inverse_ms/train_srmgt_forward.py --data-root /path/to/nextims_data

# Stage 2: 化学論スペクトル差分エディタ ChemDiff-Editor (24 ep, 21.7M, GRPO 不要)
python inverse_ms/train_chemdiff_editor.py --data-root /path/to/nextims_data --epochs 24 --lr 6e-4 --bf16
```

---

## 📁 リポジトリ構成

```text
NExtIMS/
├── README.md                                       # 本ドキュメント (v2.1 最終アーキテクチャ)
├── inverse_ms/                                     # v2.1 コア実装（順方向・逆方向・De Novo・2D 描画）
│   ├── run_v2_pipeline.py                          # ★ ワンコマンド一括学習＆推論＆2D 描画ランチャー
│   ├── elucidate_denovo_final.py                   # ★ 最終確定 De Novo 推論 CLI (v3.1: Spec2Formula + Chimera + noFloor 再採点)
│   ├── rank_v31.py                                 # ★ 純 NumPy 識別ピーク・ペアワイズ再採点器 (w_m = V_m/(V_m+U_m) + Bradley-Terry)
│   ├── weights/v31_ranker_nofloor.json             # ★ v3.1 noFloor 学習済み 5 係数＆50 ビン誤差スケール (3 KB, dual/single 両対応)
│   ├── eval_v31_pairwise_ranker.py                 # v3.1 厳密 4 分割ゼロリーク検証スクリプト
│   ├── train_nextims_v3_from_scratch.py            # ★ NExtIMS v3.0/v3.1 学習 (Spec2FormulaNet + ChimeraMolSynthesizer)
│   ├── plausibility_critic.py                      # ★ 軽量局所環境 実在性クリティック (ChEMBL37+COCONUT2, INT8 1.06MB 対応)
│   ├── render_predicted_2d.py                      # ★ X11 不要・ChemDraw 調 2D 構造描画 (PNG / SVG / SDF)
│   ├── train_chemdiff_editor.py                    # ★ Stage 2: ChemDiff-Editor (21.7M, ペア質量差 Attention Bias)
│   ├── eval_plausibility_graphga_step1_vs_step2.py # Step 1 vs Step 2 実在性ガイド GraphGA 検証＆クリティック学習
│   ├── eval_v22_organic_ablations.py               # 有機化学アプローチ 1-by-1 比較検証スイート
│   ├── train_inverse_peak2graph_v3.py              # Stage 1: Peak2Graph-LI v3 学習
│   ├── train_srmgt_forward.py                      # Stage 3: SR-MGT v1 順方向物理モデル学習
│   ├── eval_universal_graph_search.py              # Stage 2b: 汎用原子グラフ探索 (5 基本操作)
│   ├── eval_pure_forward_zero_ratio.py             # 固定比率ゼロ総合検証スクリプト
│   ├── train_rag_mol_editor.py                     # (v2.0 比較用) RAG-Mol-Editor v1 SFT
│   ├── train_rag_mol_editor_grpo.py                # (v2.0 比較用) RAG-Mol-Editor v1 GRPO
│   ├── train_rag_mol_editor_v2.py                  # (アブレーション) 65.5M 大型化モデル検証
│   ├── train_srmgt_v2.py                           # SR-MGT v2 学習
│   ├── train_unims_bidirectional.py                # 単一双方向統合モデル UniMS 学習
│   ├── train_denovo_grpo.py                        # 白紙 De Novo (Spec2Mol-GRPO) 学習
│   ├── eval_adaptive_scoring_3methods.py           # 固定比率撤廃 4-Way 検証
│   ├── eval_best_calibrated_cosine.py              # 2-Param 校正済みコサイン検証
│   ├── compare_ratio_free_a_vs_b.py                # 動的適応 (A) vs 単一ノイズ拡張 EBM (B) 検証
│   └── identify_with_pubchem.py                    # (任意) PubChem Live API ブラインド同定
├── results/inverse_ms/                             # 全検証の再現 JSON レポート群 (chemdiff_editor_verification.json 等)
├── src/ & scripts/                                 # v1.0 レガシー GNN (GATv2 + ACT) パイプライン
└── docs/                                           # 技術仕様書
```

---

## 📜 レガシー v1.0（GNN + ACT 順方向予測）について

従来の GATv2 + OpenMythos ACT Recurrent Refinement + BonDNet BDE ベースの単方向予測パイプライン（`scripts/train_gnn_minimal.py`, `scripts/predict_gnn_minimal.py`）も引き続き `src/`・`scripts/` 配下に保持されています。詳細は [docs/spec_v4.2_minimal_iterative.md](docs/spec_v4.2_minimal_iterative.md) を参照してください。
