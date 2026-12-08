# NExtIMS v2.0 — PubChem-Free, Zero-Rule, Ratio-Free De Novo EI-MS Structure Elucidation & Bidirectional Mass Spectrometry

**NExtIMS v2.0** は、電子衝撃イオン化マススペクトル（EI-MS）から未知化合物の化学構造を推定する **順方向（構造 → スペクトル）・逆方向（スペクトル → 構造）・完全ライブラリ不使用 De Novo 構造推定** の統合フレームワークです（NIST17 全 256,036 固有分子・テストリーク 0% 検証済み）。

---

## 🏆 最終確定アーキテクチャ（PubChem 不使用・特定ルール不使用・固定比率不使用）

従来の「順方向スコア `0.65` ＋ 逆方向スコア `0.35`」のような固定比率の足し算、化合物特化の経験則ルール、外部データベース（PubChem）への依存を **すべて撤廃** し、3 段階の **完全役割分離アーキテクチャ** に到達しました。

```mermaid
flowchart LR
    S["実測 EI-MS スペクトル<br/>S_obs (1000 m/z)"] --> S1["Stage 1: 初期シード検索<br/>Peak2Graph-LI v3<br/>(NIST17 Train のみ, 0.08ms)"]
    S1 --> S2A["Stage 2a: 差分スペクトル編集<br/>RAG-Mol-Editor (SFT + GRPO)<br/>G_seed + ΔS + ΔM → 初期候補群"]
    S2A --> S2B["Stage 2b: 汎用原子グラフ探索 (Gen 2)<br/>分子式多様性 Pareto ビーム (Fwd Top-2 + Inv Top-2)<br/>+ 5種の汎用原子/結合操作 + RDKit 互変異性体正規化"]
    S2B --> S3["Stage 3: 最終物理ランキング<br/>Pure SR-MGT v1 単体のみ<br/>(100% 順方向物理予測・足し算比率 0！)"]
    S3 --> OUT["最終推定構造 Top-K<br/>(0% PubChem / 0% 特定ルール / 0% 固定比率)"]
```

### 3 段階の設計と学習済み条件（過学習前の最適バランス）
1. **Stage 1（検索）：`Peak2Graph-LI v3`**（逆方向・40 epoch・Substructure Bit-Masking `p=0.22`）
   - 検索プールは NIST17 Train（236,036 分子）のみ。未知テスト分子や外部化合物は一切含まず、骨格の近い初期シード 4 分子を 0.08 ms で取得します。
2. **Stage 2（生成・探索）：`RAG-Mol-Editor (SFT 20 ep + GRPO 400 step)` ＋ 分子式多様性 Pareto 汎用原子グラフ探索**
   - 差分スペクトル $\Delta S = S_{\mathrm{obs}} - S_{\mathrm{seed}}$ と質量差 $\Delta M$ から候補構造をニューラル編集生成します。
   - **分子式多様性 Pareto ビーム**：同一分子式からは最大 1 親までとし、「`SR-MGT v1` 上位 2 ＋ `Peak2Graph-LI v3` 上位 2」を比率なしで均等展開することで、同重体 1 家族への局所最適トラップを防ぎます。
   - **完全汎用な 5 基本操作のみ**：全有機化合物に共通する「1 原子追加・末端 1 原子削除・元素置換・結合次数変更・1 ホップ結合移動/末端移動」のみを実行し、全候補を **RDKit 一般互変異性体正規化（`TautomerEnumerator.Canonicalize`）** に通して不安定エノール等の非物理構造を自動排除します。
3. **Stage 3（最終採点）：`Pure SR-MGT v1` 単体のみ（足し算比率ゼロ）**
   - `Peak2Graph` を最終スコアに混ぜるのを完全にやめ、単一の順方向物理予測モデル `SR-MGT v1`（Graphormer + Physics-Constrained Subgraph Mass-Routing）の予測スペクトルと実測スペクトルの一致度のみでランキングします。

---

## 📊 全検証結果（すべて 0% テストリーク）

### 1. PubChem 不使用 De Novo 構造推定の進化（未知テスト 400 化合物）

| 世代・手法（すべて 0% PubChem・特定ルール 0） | Valid | **Exact@1** | **Formula@1** | **MACCS-Tan** | 検証ログ |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 旧 De Novo V3（白紙生成） | — | 15.00% | — | — | [`denovo_v3_pubchem_verification.json`](results/inverse_ms/denovo_v3_pubchem_verification.json) |
| `Spec2Mol-GRPO`（白紙 De Novo + 350 step GRPO） | 100.0% | 38.25% | 71.25% | 0.7066 | [`denovo_grpo_verification.json`](results/inverse_ms/denovo_grpo_verification.json) |
| `RAG-Mol-Editor`（純ニューラル SFT 20 ep） | 100.0% | 46.75% | 75.25% | 0.7499 | [`rag_mol_editor_verification.json`](results/inverse_ms/rag_mol_editor_verification.json) |
| `RAG-Mol-Editor + GRPO`（純ニューラル 400 step） | 100.0% | 46.00% | 75.00% | 0.7603 | [`rag_mol_editor_grpo_verification.json`](results/inverse_ms/rag_mol_editor_grpo_verification.json) |
| `+ 汎用原子グラフ探索 Gen 2`（固定比率 `0.65:0.35`, SFT+GRPO） | 100.0% | 52.00% | 76.50% | 0.7714 | [`universal_graph_search_verification.json`](results/inverse_ms/universal_graph_search_verification.json) |
| `+ 汎用原子グラフ探索 Gen 2`（固定比率 `0.65:0.35`, SFT のみ） | 100.0% | 52.75% | 77.50% | 0.7760 | [`universal_graph_search_sft_only_verification.json`](results/inverse_ms/universal_graph_search_sft_only_verification.json) |
| **最終確定：分子式多様性 Pareto ＋ `Pure SR-MGT v1`（比率 0）** | **100.0%** | **55.50%** | **77.00%** | **0.7808** | [`final_ratio_free_formula_diverse_verification.json`](results/inverse_ms/final_ratio_free_formula_diverse_verification.json) |
| 参考：同 Pareto ビーム ＋ `Pure SR-MGT v1+v2`（比率 0） | 100.0% | **57.50%** | 76.75% | **0.7865** | [`pure_forward_zero_ratio_verification.json`](results/inverse_ms/pure_forward_zero_ratio_verification.json) |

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

## 🚀 クイックスタート（NExtIMS v2.0 最終アーキテクチャ）

### 1. 未知スペクトルからの完全 PubChem 不使用 De Novo 構造推定（推論 CLI）

```bash
python inverse_ms/elucidate_denovo_final.py \
    --spectrum path/to/your_gcms_peaks.txt \
    --data-root /path/to/nextims_data \
    --p2g-ckpt /path/to/peak2graph_li_v3_best.pt \
    --srmgt-ckpt /path/to/srmgt_forward_best.pt \
    --sft-ckpt /path/to/rag_mol_editor_best.pt \
    --grpo-ckpt /path/to/rag_mol_editor_grpo_best.pt \
    --top-k 10 \
    --out-json results/denovo_prediction.json
```

### 2. 各ステージの学習スクリプト（再現実行）

```bash
# Stage 1: 逆方向モデル Peak2Graph-LI v3 (40 ep)
python inverse_ms/train_inverse_peak2graph_v3.py --data-root /path/to/nextims_data

# Stage 2a: RAG-Mol-Editor SFT (20 ep, Train-Only 類似ペア学習)
python inverse_ms/train_rag_mol_editor.py --data-root /path/to/nextims_data

# Stage 2b: RAG-Mol-Editor Dual-Oracle GRPO (400 step)
python inverse_ms/train_rag_mol_editor_grpo.py --data-root /path/to/nextims_data

# Stage 3: 順方向物理モデル SR-MGT v1
python inverse_ms/train_srmgt_forward.py --data-root /path/to/nextims_data

# 最終アーキテクチャ全ベンチマーク再現（Clean 400 / RealSim 400 / 実測 GC-MS）
python inverse_ms/eval_pure_forward_zero_ratio.py --data-root /path/to/nextims_data
```

---

## 📁 リポジトリ構成

```text
NExtIMS/
├── README.md                                       # 本ドキュメント (v2.0 最終アーキテクチャ)
├── inverse_ms/                                     # v2.0 コア実装（順方向・逆方向・De Novo）
│   ├── elucidate_denovo_final.py                   # ★ 最終確定 De Novo 推論 CLI (PubChem/ルール/比率 0)
│   ├── eval_pure_forward_zero_ratio.py             # ★ 最終確定アーキテクチャ総合検証スクリプト
│   ├── train_inverse_peak2graph_v3.py              # Stage 1: Peak2Graph-LI v3 学習
│   ├── train_rag_mol_editor.py                     # Stage 2a: RAG-Mol-Editor SFT 学習
│   ├── train_rag_mol_editor_grpo.py                # Stage 2b: RAG-Mol-Editor GRPO 学習
│   ├── eval_universal_graph_search.py              # Stage 2c: 汎用原子グラフ探索 (5 基本操作)
│   ├── train_srmgt_forward.py                      # Stage 3: SR-MGT v1 順方向物理モデル学習
│   ├── train_srmgt_v2.py                           # SR-MGT v2 学習
│   ├── train_unims_bidirectional.py                # 単一双方向統合モデル UniMS 学習
│   ├── train_denovo_grpo.py                        # 白紙 De Novo (Spec2Mol-GRPO) 学習
│   ├── eval_adaptive_scoring_3methods.py           # 固定比率撤廃 4-Way 検証
│   ├── eval_best_calibrated_cosine.py              # 2-Param 校正済みコサイン検証
│   ├── compare_ratio_free_a_vs_b.py                # 動的適応 (A) vs 単一ノイズ拡張 EBM (B) 検証
│   └── identify_with_pubchem.py                    # (任意) PubChem Live API ブラインド同定
├── results/inverse_ms/                             # 全検証の再現 JSON レポート群
├── src/ & scripts/                                 # v1.0 レガシー GNN (GATv2 + ACT) パイプライン
└── docs/                                           # 技術仕様書
```

---

## 📜 レガシー v1.0（GNN + ACT 順方向予測）について

従来の GATv2 + OpenMythos ACT Recurrent Refinement + BonDNet BDE ベースの単方向予測パイプライン（`scripts/train_gnn_minimal.py`, `scripts/predict_gnn_minimal.py`）も引き続き `src/`・`scripts/` 配下に保持されています。詳細は [docs/spec_v4.2_minimal_iterative.md](docs/spec_v4.2_minimal_iterative.md) を参照してください。
