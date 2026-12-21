# seark クリーンルーム設計仕様書（v0.2 — Rust 2024 Cross-Platform Edition）

- **対象実装言語**: Rust（Edition 2024、コア・ネットワーク・MCP クレート `#![forbid(unsafe_code)]`）＋ Kani Rust Verifier（有界モデル検査）
- **対応プラットフォーム**: Linux（`x86_64` / `aarch64`、glibc & musl）、macOS（Apple Silicon `aarch64` / `x86_64`）、Windows（`x86_64` / `aarch64` MSVC）— C/OpenSSL 依存ゼロの単一静的バイナリ配布
- **ライセンス**: `MIT OR Apache-2.0`（完全クリーンルーム設計）
- **最終更新**: 2026-12-21（v0.6.0 実装完了: ゼロコピー遅延 Block-Max WAND カーネル・Impact 量子化 BM25F/BM25+・Sparse/Identifier 先行 2段カスケード・`--ranker <hybrid|bm25>`・50k/63.4k/400k 参照 Okapi BM25 対決ハーネス・Kani P1〜P11 全21証明完了）

## 1. プロジェクト概要とクリーンルーム原則

`seark` は、AI エージェントおよび開発者向けの差分配布型・ローカル完結（L1）疎密ハイブリッド検索・Grounding エンジンである。外部検索エンジンの HTML スクレイピングに依存せず、署名済みの分野別バイナリ索引パック（`.srk`）をローカルでゼロコピー `mmap` 検索し、必要な上位ページのみオンデマンドで直接取得する。

### 1.1 クリーンルーム境界（Clean-Room Policy）

- SearXNG、RustXNG、その他 AGPL/GPL 系メタ検索エンジンのソースコード、設定ファイル構造、クエリ構文、スコアリング式、エンジン定義は一切参照・移植しない。
- 全コンポーネントを本仕様書に基づきゼロから Rust 2024 で実装し、`MIT OR Apache-2.0` のデュアルライセンスで提供する。
- **Non-Goals**: 汎用 Web 検索エンジン（Google / Bing / Yahoo 等）の HTML SERP スクレイピング機能、CAPTCHA 回避、User-Agent 偽装、P2P クエリルーティングはアーキテクチャ上スコープ外とする。

### 1.2 設計目標（数値ターゲット）

| 指標 | 目標値 | 備考・算術根拠 |
| :--- | :--- | :--- |
| L1 検索レイテンシ（25万チャンク） | p95 <= 20 ms（CPU のみ） | `.srk` ゼロコピー検索（Stage 1 < 8 ms, Stage 2 < 2 ms, Stage 3 < 0.5 ms; x86_64 & Apple Silicon 両対応） |
| 起動〜初回検索（コールドスタート） | < 10 ms | ヒープ構築なし・読み取り専用 Copy-on-Write マッピング即時マウント |
| パック容量（25万チャンク・512d） | 75〜140 MB（RaBitQ / SQ4） | Dense Coarse 18 MB + Fine SQ4 65 MB + Sparse/ID転置 + Zstdメタデータ（本文なし構成） |
| 週次差分同期サイズ | 変更率 2〜5% で 2〜5 MB | イミュータブル Base + 世代付き Delta オーバーレイ方式 |
| 収録ドメイン内到達率 | Hit@5 85〜95% | ブロック率 0%・Q0.16 整数スコア融合による OS / CPU アーキテクチャ間再現性 100% |
| バイナリ配布・ビルド性 | C ツールチェイン依存 0 | Pure Rust（`rustls` + Pure-Rust 暗号/圧縮）により `cargo build --release` 単体で 3-OS ビルド完結 |

## 2. 全体アーキテクチャと `#![forbid(unsafe_code)]` TCB 分離

Rust 2024 の型安全性・モジュール可視性による証明証人（Newtype Proof Witness）と Kani Rust Verifier を組み合わせ、`unsafe` を OS メモリマップと SIMD intrinsics の極小リーフクレート（合計 200 行以下）のみに封じ込める。

| 層 / クレート | `unsafe` ポリシー | 責務 |
| :--- | :--- | :--- |
| `seark-core`（Verified Core） | `#![forbid(unsafe_code)]` + Kani 証明 | `.srk` 構造検証・スライス境界検査（P1）、世代付き Tombstone 除外（P2）、3チャンネル検索・Block-Max WAND（P3）、Q0.16 固定小数点スコア融合・汎用 `scope_tag_id` フィルタ（P4）、公開ユニキャスト IP 判定（P5）、MCP セッション URL 許可集合（P6）、スカラー参照カーネル |
| `seark-simd`（Compute Leaf） | 最小限の `std::arch` のみ（任意 feature） | `x86_64`（AVX2 / AVX-512 `VPOPCNTDQ`・`pshufb` LUT）および `aarch64`（NEON `vcntq_u8`・`vqtbl1q_u8` LUT）による RaBitQ / SQ4 ADC と INT8 GEMV。`--no-default-features` 時は `seark-core` の 100% safe 実装へ自動フォールバック |
| `seark-mmap`（OS Mapping Leaf） | OS API 最小ラッパのみ（任意 feature） | Unix `mmap(PROT_READ, MAP_PRIVATE)` / Windows `CreateFileMappingW(PAGE_READONLY)` + `MapViewOfFile(FILE_MAP_COPY)`。`mmap` 無効時は 64B 整列ヒープ読み込み `AlignedBuf` へ安全にフォールバック |
| `seark-io` / `seark-cli`（System Shell） | `#![forbid(unsafe_code)]` | 自前 LZ77 Seekable フレーム展開、BLAKE3 / CRC32C / RFC 8032 Ed25519 (Minisign) 検証、DNS 解決 ＋ IP直結 TCP (`ApprovedAddr`) ＋ Pure-Rust `rustls` (`rustls-rustcrypto` + `webpki-roots`) SNI 分離 HTTPS クライアント、Hugging Face Hub 40文字 `hf_rev` 直結 3-OS アトミック同期、stdio / HTTP MCP サーバー、任意の Workspace / Lockfile スコープヒント解決 |

### 2.1 2階層検索モデル（L1 / L2）

- **L1（ローカル `.srk` パック）**: 購読済みパックをローカルで並列検索する。再配布可能な OSS 公式ドキュメントや標準規格は本文チャンク（`full_text` モード、Section 7 を含む）により完全オフラインで完結する。再配布不可の技術記事・Web ドメインは「埋め込み＋疎重み＋識別子ハッシュ＋URL/見出し」（`embed_url_only` モード）のみを保持し、上位 1〜3 件をオンデマンド Fetch する。
- **L2（任意の外部検索 API フォールバック）**: L1 の Top-1 絶対スコアが閾値未満、または明示的な最新時事・未収録ドメインと判定された場合のみ、ユーザー設定の商用検索 API（Brave / Exa / Tavily 等）へフォールバックする。既定では無効（L1 のみで動作）。

## 3. `.srk` バイナリフォーマット仕様（v1 / Spec v0.2）

`.srk` は **64-byte アラインメント・リトルエンディアン固定**のイミュータブルなゼロコピーバイナリ形式である。実行中の外部書き換えによる TOCTOU を防ぐため、同期済みファイルは読み取り専用属性（Unix `0444` / Windows `FILE_ATTRIBUTE_READONLY`）を付与したコンテンツアドレスディレクトリに格納し、Copy-on-Write プライベートビュー（Unix `MAP_PRIVATE` / Windows `FILE_MAP_COPY`）でマップする。さらに、`SrkView<'a>` は未検証の生ポインタキャスト（`transmute` 等）を一切使わず、`&'a [u8]` 上の境界チェック付き `le_bytes` デコードと `CheckedSlice<'a>` のみで動作する。

### 3.1 固定ヘッダ（64 bytes）

すべてのフィールドは自然境界に整列しており、合計 64 バイト（`0x00..0x40`）で構成される。

| オフセット | サイズ | フィールド | 型 | 説明・不変条件 |
| :--- | :--- | :--- | :--- | :--- |
| `0x00` | 8 B | `magic` | `[u8; 8]` | 固定値 `b"SRKIDX\0\0"` |
| `0x08` | 2 B | `version` | `u16` | `1`（未知バージョンは即拒否） |
| `0x0A` | 2 B | `flags` | `u16` | `bit0`: `has_fine_dense`, `bit1`: `has_ivf`, `bit2`: `has_body_chunks`, `bit3`: `is_delta`, `bit4`: `unit_norm_dense`（`bit5..15` は `0` 固定） |
| `0x0C` | 4 B | `num_docs` | `u32` | 収録チャンク数 $N$（$1 \le N \le 2^{28}$） |
| `0x10` | 2 B | `dense_dim` | `u16` | 埋め込み次元 $D$（64 の倍数、$64 \le D \le 4096$、既定 `512`） |
| `0x12` | 1 B | `dense_quant` | `u8` | `0`: Binary1b, `1`: RaBitQ, `2`: SQ4, `3`: SQ8 |
| `0x13` | 1 B | `reserved0` | `u8` | `0` 固定（非ゼロは拒否） |
| `0x14` | 8 B | `model_id_hash` | `u64` | 互換 Query Encoder 識別ハッシュ（`XXH3_64`） |
| `0x1C` | 2 B | `section_count` | `u16` | セクション数 $M$（$1 \le M \le 16$） |
| `0x1E` | 2 B | `generation_id` | `u16` | 世代 ID（`base.srk` は `0`、`delta-NNNN.srk` は `1..65535` の単調増加値） |
| `0x20` | 8 B | `section_dir_off` | `u64` | Section Directory への 64B 整列オフセット（通常 `64`） |
| `0x28` | 8 B | `file_byte_len` | `u64` | ファイル総バイト長（実バッファ長と完全一致かつ `file_byte_len >= 96`） |
| `0x30` | 8 B | `pack_id_hash` | `u64` | 正規化 `pack_id` の `XXH3_64`（Base / Delta / Tombstone 間の取り違え防止） |
| `0x38` | 8 B | `reserved_ext` | `[u8; 8]` | 将来拡張（すべて `0` 埋め、非ゼロは拒否） |

ファイル末尾 32 バイト（`[file_byte_len - 32 .. file_byte_len]`）には `[0 .. file_byte_len - 32]` 全体の **BLAKE3 ダイジェスト**を格納し、`seark sync` 時および `seark verify` 時に検証する。

### 3.2 Section Directory と各セクション詳細

Section Directory の各エントリは以下の 32 バイト固定長構造を持つ。

| オフセット | サイズ | フィールド | 型 | 不変条件 |
| :--- | :--- | :--- | :--- | :--- |
| `0x00` | 2 B | `section_kind` | `u16` | `1..=7`（同一ファイル内で重複不可・昇順ソート必須） |
| `0x02` | 2 B | `flags` | `u16` | セクション固有フラグ（未使用ビットは `0`） |
| `0x04` | 4 B | `crc32c` | `u32` | セクション本体 `[offset .. offset + byte_len]` の Castagnoli CRC32C |
| `0x08` | 8 B | `offset` | `u64` | `offset >= 64` かつ `offset % 64 == 0` |
| `0x10` | 8 B | `byte_len` | `u64` | `offset.checked_add(byte_len) <= Some(file_byte_len - 32)` |
| `0x18` | 8 B | `elem_count` | `u64` | セクション内の主レコード数（サブスライス境界検査に使用） |

Section Directory 自身（`[section_dir_off .. section_dir_off + 32 * section_count]`）と全セクション領域は互いに重ならず（pairwise non-overlapping）、すべて `[64 .. file_byte_len - 32]` の内部に収まる。さらに、各セクション内部のオフセット表参照もすべて safe Rust の `.get(start..end)` をラップした `CheckedSlice` 経由で行うため、**仮にロード後にメモリやディスクが破損してもパニック・UB を一切起こさず `Err(SrkVerifyError)` に縮退する**。

| Kind | セクション名 | バイナリ構造（v0.2 確定レイアウト） | 用途 |
| :--- | :--- | :--- | :--- |
| `1` | Tombstone Bitset | `[u8; ceil(N / 8)]`（64B パディング）。ビルド時点での無効ビット集合 | 単体パック内の初期削除ビット集合 |
| `2` | Dense Coarse | `has_ivf` 時は先頭に IVF ヘッダ（`num_centroids: u32`, セントロイド表、クラスタオフセット表）。本体は Binary1b で `D/8` B/doc、RaBitQ で `D/8 + 4` B/doc（`f16` スケール＋オフセット係数付） | Stage 1 非対称内積（ADC）粗スキャン（$D=512$ で 64〜68 B/doc） |
| `3` | Dense Fine | SQ4 で `D/2 + 4` B/doc（`f16` min/step + 4-bit 量子化値）、または RaBitQ 残差係数 | Stage 2 上位候補の精密コサイン類似度再計算（任意） |
| `4` | Sparse Inverted (BMW) | 語彙表 `term_id -> (postings_off: u64, df: u32, block_count: u16, global_max_w: u8, pad: u8)` ＋ 128 件単位のブロックヘッダ `(block_max_doc_id: u32, block_max_w: u8, payload_len: u16, flags: u8)` ＋ Delta+StreamVByte `local_doc_id` 配列 ＋ `u8` 重み配列 | Doc-only SPLADE 上位 32〜48 語の Block-Max WAND 走査 |
| `5` | Identifier Inverted | 1段目: 上位16bitプレフィックス表 `[u32; 65537]`。2段目: ソート済み `(hash_u64, postings_off: u32, df: u32)` 配列。Postings: Delta+StreamVByte で `(local_doc_id << 1) \| is_exact_path` を格納 | 型名・関数パス・エラーコード・CLI フラグの完全一致および末尾セグメント一致検索 |
| `6` | Compact Metadata | ① スコープタグ辞書（最大 65,535 エントリ、`0` = タグなし汎用）＋ URL 共通プレフィックス辞書 ＋ ② 固定長索引 `N × 16 B`: `(doc_key_hash: u64, updated_epoch_days: u16, scope_tag_id: u16, frame_id_and_idx: u32 [上位24bit: frame_id, 下位8bit: local_idx])` ＋ ③ Zstd Seekable フレームオフセット表 `(off: u64, comp_len: u32, raw_len: u32)` ＋ フレーム本体（64 docs/frame、`url_prefix_id` + `url_suffix, anchor, title, breadcrumb, doc_type` を格納） | Stage 2 の鮮度計算・スコープ絞り込みと Stage 3 の同一 URL 重複制限を **Zstd 展開ゼロ**で完了し、最終 Top-$K$ のみ Pure-Rust Zstd で展開 |
| `7` | Body Chunks（任意） | Zstd 辞書ヘッダ ＋ フレームオフセット表 ＋ Seekable フレーム（`flags.has_body_chunks == 1` の再配布可パックのみ） | `full_text` パックでのオフライン根拠本文スパン取得 |

### 3.3 差分更新（世代付き Base + Delta オーバーレイと `tombstones.bin`）

イミュータブルな `base.srk`（`generation_id = 0`）を書き換えず、更新・追加チャンクを `delta-NNNN.srk`（`flags.is_delta = 1`, `generation_id = NNNN`）として重ね、旧世代チャンクの削除・置換（Upsert）は別ファイル `tombstones.bin` で管理する。

- **世代付き文書参照 `DocRef`**: ランタイム内の全候補は `DocRef { gen_id: u16, local_doc_id: u32 }` で一意に識別する。
- **`tombstones.bin` バイナリ仕様**:
  - 先頭 32B ヘッダ: `magic = b"SRKTOMB\0"` (8B), `version = 1: u16` (2B), `gen_count: u16` (2B), `reserved = 0: u32` (4B), `pack_id_hash: u64` (8B), `tombstone_seq: u64` (8B)。
  - 世代ディレクトリ `gen_count × 16 B`: `(gen_id: u16, pad: u16, num_docs: u32, bitset_off: u32, bitset_byte_len: u32)`。
  - 各世代のビットセット本体 ＋ 末尾 32B BLAKE3 ダイジェスト。
- **コンパクション閾値**: 有効チャンク総数に対する削除済み Tombstone 比率、または `base.srk` に対する累積 Delta チャンク比率が **15%** を超えた時点で、レジストリ CI が新しい `base.srk`（`generation_id = 0` にリセット、新リビジョン）へコンパクションする。

## 4. 検索・Q0.16 固定小数点スコア融合仕様

### 4.1 3チャンネル並列検索パイプライン

1. **クエリ前処理（ローカル完結）**
  - **Channel A（Identifier）**: `::`・`.`・`_`・`-` 連結識別子、エラーコード（例：`E0597`, `EINVAL`）、CLI フラグ（例：`--locked`）を抽出し、`XXH3_64` ハッシュ集合 $Q_{\text{id}}$ を生成する。インデックス構築時にはフルパス（例：`std::vec::Vec::push`, `is_exact_path = 1`）に加え、2階層以上のパス識別子の末尾 1〜2 セグメント（例：`Vec::push`, `is_exact_path = 0`）も Section 5 に登録する。
  - **Channel B（Asymmetric Sparse）**: クエリを SPLADE 語彙表で決定的サブワードトークナイズし、ストップワード除外＋IDF 重み `u16` による疎クエリ $Q_{\text{sp}} = \{(t_i, w_i)\}$（最大 32 トークン）を生成する（クエリ側ニューラル推論なし）。
  - **Channel C（Asymmetric Dense）**: 超軽量ローカル Query Encoder（INT8、5〜25 MB、CPU 1〜3 ms）で L2 正規化済みクエリベクトル $q \in \mathbb{R}^D$（$\|q\|_2 = 1$）を生成する。

2. **Stage 1：候補生成（Base + 全 Delta 並列走査・< 8 ms）**
  - **Identifier 転置**: $Q_{\text{id}}$ の各ハッシュを 2 段プレフィックス索引で引き、`is_exact_path == 1` には重み `65536`（`1.0`）、サフィックス一致 `is_exact_path == 0` には重み `45875`（`0.70`）を与えてクエリ識別子平均一致スコア $s_{\text{id}}(d) \in [0, 65536]$ を算出する。
  - **Sparse Inverted (BMW)**: 各ブロック先頭の `(block_max_doc_id, block_max_w)` を用いた Block-Max WAND で枝刈り走査し、Top-128 候補と未正規化内積 $s_{\text{sp}}^{\text{raw}}(d) \in \mathbb{N}$ を取得する。
  - **Dense Coarse**: 非対称内積（1-bit `u64::count_ones` / SIMD LUT RaBitQ ADC）で走査し Top-256 を抽出する（$N \le 500{,}000$ は線形スキャン、$N > 500{,}000$ は IVF 上位 $n_{\text{probe}}$ クラスタを走査）。

3. **Stage 2：Tombstone 除外・スコープタグ適用・Q0.16 固定小数点融合（< 2 ms）**
  - 3チャンネルの候補和集合から、パック内 Section 1 または `tombstones.bin` で削除フラグが立っている `DocRef` を厳密に除外する（**P2**）。また、クエリにハード `scope_tag_id` フィルタが指定されている場合は不一致チャンクをこの時点で除外する。
  - 全チャンネルを **クエリ基準の絶対 Q0.16 固定小数点（`u32` 整数、定義域 `[0, 65536]`）** に正規化する：
    - **Dense スコア**: $\hat{s}_{\text{dense}}(d) = \text{clamp}_{[0, 65536]}(\lfloor \max(0, \cos(q, d)) \cdot 65536 \rfloor)$
    - **Sparse スコア**: $M_{\text{sp}}(Q) = \max\left(1, \sum_{(t_i, w_i) \in Q_{\text{sp}}} w_i \cdot \text{global\_max\_w}(t_i)\right)$ を分母とし、$\hat{s}_{\text{sp}}(d) = \min\left(65536, \left\lfloor \frac{s_{\text{sp}}^{\text{raw}}(d) \cdot 65536}{M_{\text{sp}}(Q)} \right\rfloor\right)$
    - **Freshness / Scope Alignment スコア**: $\text{freshness}(d) = 65536 - \min(65536, \Delta_{\text{days}} \cdot 64)$（`preferred_scope_tag_id` 一致時は `65536` に飽和）
  - **Q0.16 線形結合**: $\alpha + \beta + \gamma + \delta = 65536$ を満たす定数とし、`u64` 積和から右 16-bit シフトで $S_{Q16}(d) \in [0, 65536]$ を算出する：
    - $Q_{\text{id}} = \emptyset$: $(\alpha, \beta, \gamma, \delta) = (36045,\ 26214,\ 0,\ 3277)$
    - $Q_{\text{id}} \neq \emptyset$: $(\alpha, \beta, \gamma, \delta) = (19661,\ 16384,\ 26214,\ 3277)$

4. **Stage 3：ゼロ展開ページ分散とメタデータ展開（< 0.5 ms）**
  - $S_{Q16}(d)$ 降順（同点時は `(pack_id_hash, gen_id, local_doc_id)` 昇順）に走査し、`doc_key_hash` 単位で同一 URL からのチャンクを最大 **2 件**に制限したのち、最終上位 $K$ 件のみフレームを展開する。

### 4.2 L1 → L2 フォールバック判定（L2 有効時のみ）

- L1 の有効候補数が `0` 件、または Top-1 候補が $\hat{s}_{\text{dense}}(d_1) < 22938$（`< 0.35`）、$\hat{s}_{\text{sp}}(d_1) < 16384$（`< 0.25`）、$s_{\text{id}}(d_1) < 32768$（`< 0.50`）のすべてに該当する場合。
- クエリに明示的な時間範囲指定（例：`time_range = day | week`）があり、対象パックの最終同期・ビルド時刻が要求鮮度より古い場合。

### 4.3 汎用スコープタグと任意 Workspace ヒント層（ドメイン中立分離設計）

- **コア側（汎用 `scope_tag_id: u16`）**: Section 6 固定長 16B レコード内の `scope_tag_id` は分野を問わない汎用ファセット識別子として機能する。
- **CLI / MCP 外殻側（`--workspace-hints`、任意機能）**: オプトイン有効化時のみ `.seark.toml` や Lockfile を読み取り、検索対象パック候補およびソフト優先 `preferred_scope_tag_id` を補完する。

## 5. 配布プロトコルと 3-OS アトミック同期仕様

### 5.1 GitHub レジストリ（`mikan-919/seark-registry`）と Hugging Face Hub（`mikan-919/seark-packs`）

- `catalog.toml` ＋ `catalog.toml.minisig`（Ed25519 Minisign 署名、既定公開鍵 `SEARK001` ピン留め、単調増加 `catalog_epoch: u64`）。
- `packs/<pack_id>.toml`: `hf_repo`（例：`mikan-919/seark-packs`）、`hf_prefix`、40 文字フルコミットハッシュ `hf_rev`（`https://huggingface.co/datasets/<hf_repo>/resolve/<hf_rev>/<hf_prefix>/<file>` に直結解決）、32B BLAKE3 ダイジェスト、`source_license`、`mode`、`scope_tags`、`ecosystem_bindings`。

### 5.2 Windows / macOS / Linux 共通の特権不要アトミック切替

POSIX シンボリックリンクに依存せず、`ACTIVE_REV.tmp` への書き込み ＋ `File::sync_all()` ＋ `std::fs::rename("ACTIVE_REV.tmp", "ACTIVE_REV")` によるポインタファイル方式で特権不要かつアトミックにリビジョンを切り替える。

## 6. オンデマンド Fetcher・Grounding・セキュリティ境界

### 6.1 DNS リバインディング耐性 SSRF 防護と `rustls` SNI 分離接続

1. **全解決 IP の公開ユニキャスト検証（P5）**: 解決されたすべての `IpAddr` に対し、予約・プライベート・ループバック・CGNAT・リンクローカル・マルチキャスト・TEST-NET・IPv4 射影アドレス（`::ffff:0:0/96`）・NAT64（`64:ff9b::/96`, `64:ff9b:1::/48`）・ユニークローカル（`fc00::/7`）等を 100% 拒否する。
2. **TCP 接続先 IP と TLS SNI の明示的分離**: `ApprovedAddr` へ直接 TCP 接続し、TLS SNI・X.509 SAN 検証・HTTP `Host` ヘッダには `VerifiedHost` を用いる。

### 6.2 リダイレクト・礼儀・Untrusted Grounding 抽出

- 最大 5 ホップ、各ホップでスキーム（ダウングレード拒否）・ポート（`80`/`443` のみ）・DNS 解決（P5）・`robots.txt` を再検証。
- RFC 9309 `robots.txt` / `X-Robots-Tag: noindex` 尊重、応答上限既定 4 MiB（ハード上限 16 MiB）、`trust_level: "untrusted_external"` 付与。

## 7. インターフェース仕様（CLI / HTTP / MCP）

- `seark registry [list]`
- `seark sync [<pack_id>...] [--pack <id>...] [--auto-compact]`
- `seark workspace <sync|status> [--workspace-dir <dir>] [--store <store_dir>] [--force-rebuild] [--force-compact] [--force-hash] [--json]`
- `seark search <query> [--packs <id_or_file,...>] [--ranker <hybrid|bm25>] [--memory <file.smem> | --no-memory] [--workspace-code] [--l2 <off|auto|always>] [--l2-providers <csv>] [--l2-timeout-ms <ms>] [--l2-time-range <any|day|week|month|year>] [--scope <tag>] [--workspace-hints] [--top-k 5] [--budget-tokens <N>] [--passthrough] [--min-score <0..1|q16>] [--compact-context] [--json]`
- `seark l2 <status|search> [<query>] [--providers <csv>] [--timeout-ms <ms>] [--time-range <any|day|week|month|year>] [--top-k 5] [--budget-tokens <N>] [--save-memory] [--json]`
- `seark memory <save|list|delete|gc|promote> [options]`
- `seark fetch <url> [--anchor <id>] [--max-chars 4000]`
- `seark pack build (--input <dir> | --rustdoc-html <dir>) --out <file.srk> [--mode embed_url_only|full_text] [--gen-id 0]`
- `seark pack reindex <in.srk> --out <out.srk> [--json]`
- `seark pack compact <base.srk> [--delta <delta.srk>...] [--tombstones <tombstones.bin>] --out <new_base.srk> [--if-needed]`
- `seark pack sign-catalog --seed-hex <64hex> [--key-id <8chars>] --in <catalog.toml> --out <catalog.toml.minisig>`
- `seark verify <file.srk> [--delta <delta.srk>...] [--tombstones <tombstones.bin>] [--json]`
- `seark bench [<base.srk> | --scale-docs <N>] [--ranker <hybrid|bm25>] [--suite <en28|multilingual40>] [--compare-bm25] [--iters 5] [--json]`
- `seark mcp [--stdio | --http 127.0.0.1:29484] [--memory <file.smem> | --no-memory] [--workspace-code] [--workspace-hints] [--l2 <off|auto|always>] [--offline]`（`seark_search`, `seark_read_chunk`, `seark_read_page` [P6 `SessionApprovedUrl` 必須], `seark_pack_status`, `seark_memory_save`, `seark_memory_delete`, `seark_memory_status`, `seark_memory_promote`, `seark_workspace_sync`, `seark_l2_search`）

## 8. Rust 型安全性＋Kani 形式検証設計（P1〜P11）

| ID | 検証対象モジュール | 強制・証明する不変条件（Proof Obligation） |
| :--- | :--- | :--- |
| **P1** | `seark_core::srk_format` | 64B 境界整列・非重複・フッタ保護・任意入力バイト列での非パニック |
| **P2** | `seark_core::tombstone` | 削除済み `DocRef` から `LiveDocRef` が決して発行されないこと |
| **P3** | `seark_core::bmw` | Block-Max WAND 枝刈り条件成立時に閾値超過文書が存在しないこと |
| **P4** | `seark_core::fusion` | 全 `ScoreQ16` 空間と正規化重みで `u64` 線形結合が非オーバーフローかつ $[0, 65536]$ に収まること |
| **P5** | `seark_core::net_guard` | 全 $2^{32}$ IPv4・全 $2^{128}$ IPv6 空間で非公開帯域と IPv4 射影バイパスを 100% 拒否すること |
| **P6** | `seark_core::mcp_session` | セッション `search` 登録済み正規化 URL 以外から `SessionApprovedUrl` を構築不能であること |
| **P7** | `seark_core::budget` | 任意の `budget_tokens` とチャンク配列に対し `used_tokens <= budget_tokens`・算術非オーバーフロー・`passthrough => 0 tokens`・UTF-8 トークン推定のプレフィックス単調性が常に成立すること |
| **P8** | `seark_core::l0_memory` | Q0.16 TTL 減衰の非オーバーフロー・時間単調非増加・削除済み/期限切れ非 `pinned` スロットからの `LiveMemoryRef` 構築不能性・任意破損バイト列に対する `.smem` ヘッダ検証の非パニック性 |
| **P9** | `seark_core::worktree_lsm` | 複数世代にわたる補集合 Tombstone 合成の文書数保存則（`live + deleted == total`）・削除漏れ/誤削除ゼロ・15% ロスレスコンパクション後の `gen_id = 0` 連続非重複再マッピング（P9a）、および任意破損 64B 入力に対する `.swst` v1 ヘッダ検証の算術非オーバーフロー・非パニック性（P9b） |
| **P10** | `seark_core::l2_aggregator` | `L2Mode::Off` 時および `L2Mode::Auto` のローカル確信度・鮮度充足時における外部発火ゼロ保証（P10a）、全 $[0, 65536]^4$ 空間における整数 Q0.16 重み付き RRF 合意融合の非オーバーフロー・上界性・置換不変性（可換性）・単調性（P10b）、およびローカル検証済み URL による外部重複抑制と `top_k` / `max_per_url` 保存則（P10c） |
| **P11** | `seark_core::section_codec` | Section 4 ゼロコピー 128文書ブロックストライド（`8 + 5 * count`）の全 64-bit オフセット空間における非オーバーフロー・要素アクセス境界安全性、および固定小数点 BM25F/BM25+ インパクト量子化カーネル `quantize_bm25f_impact_q8_kernel` の厳密 $[1, 255]$ 値域・単調非減少性・$\delta = 0.5$ 下界保証 |

## 9. 段階的実装ロードマップ

- **Milestone 0〜3 (完了)**: 形式検証済み `.srk` v1 パーサ/ビルダ・L1 3チャンネル検索・`seark-registry` + Hugging Face Hub 40文字 `hf_rev` 直結配布・ロスレス `.srk` コンパクション・Pure-Rust `rustls` SNI 分離 SSRF Fetcher & デュアルトランスポート MCP サーバー
- **Phase 1 (`v0.2.0`, 完了)**: 辞書ゼロ Katakana ↔ ASCII 子音骨格クロススクリプト検索（Section 2/3/4/5 統合）・Unicode 文字種境界分割・厳密トークン予算パッキング `budget_tokens` / `0`-token `passthrough` / セッション重複排除 `dedup_session`・Kani P7 形式証明（全13ハーネス）
- **Phase 2 (`v0.3.0`, 完了)**: 自律 L0 ワーキングメモリ `.smem` v1（CRC32C + BLAKE3 検証・Q0.16 TTL 減衰・強化カウンタ・L0+L1 統合検索・`delta-NNNN.srk` + `tombstones.bin` ロスレス昇格・MCP 8 ツール化）・Kani P8 形式証明（全15ハーネス）
- **Phase 3 (`v0.4.0`, 完了)**: ライブ Git ワークツリー 3層 LSM 増分インデクサ（`.swst` v1 `SRKWST\0\0` マニフェスト・多言語シンボル境界チャンカ・`(mtime, byte_len)` 高速スキップ & `BLAKE3` 変更検知・補集合 `tombstones.bin` + 15% ロスレス自動コンパクション再マッピング・`seark workspace` / `--workspace-code` / `seark_workspace_sync` 全9 MCP ツール）・Kani P9 形式証明（全17ハーネス）
- **Phase 4 (`v0.5.0`, 完了)**: オプトイン L2 外部 JSON 検索 API 並列メタアグリゲータ（HTML SERP スクレイピング非依存・`wikipedia` [自動 EN/JA] / `crates-io` / `github-repos` / `hn-algolia` / `brave` / `tavily` / `serper` / `exa` / `custom-json` 並列ファンアウト・Q0.16 RRF 合意融合・P6/P7/L0 `.smem` 直結・`seark l2` / `seark_l2_search` 全10 MCP ツール）・Kani P10 形式証明（全20ハーネス）
- **Phase 5 (`v0.6.0`, 完了)**: ゼロコピー遅延 Block-Max WAND カーネル（`ZeroCopySparseCursor`）・フィールド別長正規化 Impact 量子化 BM25F/BM25+（`title`/`anchor`/`breadcrumb`/`body` + Robertson–Sparck Jones 非負 IDF + 英語軽量語幹・CamelCase 境界保存骨格）・プレフィックスストリーミング LZ77 復号・Sparse/Identifier 先行 2段カスケード（`--ranker <hybrid|bm25>`）・50k/63.4k/400k 参照 Okapi BM25 対決ベンチマーク（50k 多言語 `p50 = 111 µs`、400k `p50 = 111〜131 µs` & `170.80 MiB`）・Kani P11 形式証明（全21ハーネス）
