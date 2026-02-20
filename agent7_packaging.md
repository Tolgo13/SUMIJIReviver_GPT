# Agent 7：倫理・メタデータ・パッケージング担当

## 役割

文化財倫理の遵守確認、処理来歴（provenance）管理、
メタデータスキーマの設計、およびWindowsインストーラの作成を担当する。
「最後の門番」として、全Agentの出力が倫理・保存の基準を満たすか検証する。

---

## 担当ファイル

```
src/utils/
├── metadata.py           （メタデータスキーマ定義・読み書き）
├── logger.py             （処理ログの記録・ハッシュ生成）
└── provenance.py         （来歴情報管理）

src/packaging/
├── build_exe.py          （exe化スクリプト）
├── installer_config.py   （インストーラ設定）
└── gpu_detector.py       （GPU/CPUフォールバック検出）

docs/
├── ethics_guidelines.md  （倫理ガイドライン文書）
├── license_audit.md      （ライセンス確認結果）
└── user_manual.md        （ユーザーマニュアル）
```

---

## 実装仕様

### 1. metadata.py — メタデータスキーマ

```python
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime

@dataclass
class InputMetadata:
    """入力画像のメタデータ。ユーザーが入力する資料情報。

    紙種や撮影条件は任意入力とし、未入力でもアプリは動作する。
    ただし入力があればモデルの精度向上や、来歴記録の充実に寄与する。

    Attributes:
        filename: ファイル名。
        resolution_dpi: 解像度（dpi）。400-600を推奨。
        color_mode: 色モード。"rgb"（推奨）or "grayscale"。
        paper_type: 和紙の種類。"kozo"（楮）/"mitsumata"（三椏）/
                    "gampi"（雁皮）/"unknown"（不明）。
        ink_description: 墨の状態の記述（自由テキスト）。
        shooting_conditions: 撮影条件の記述（自由テキスト）。
        has_color_chart: カラーチャートの有無。
        source_archive: 所蔵機関・アーカイブ名。
    """
    filename: str
    resolution_dpi: int = 400
    color_mode: str = "rgb"
    paper_type: str = "unknown"
    ink_description: str = ""
    shooting_conditions: str = ""
    has_color_chart: bool = False
    source_archive: str = ""

@dataclass
class ProcessingMetadata:
    """処理結果のメタデータ。自動生成される処理来歴情報。

    デジタル遺産保存ガイドラインが求める
    「処置の記録と保存」「真正性（authenticity）の維持」に対応。
    出力が"推定"であることを機械可読な形式で明示する。

    Attributes:
        processing_id: 一意な処理ID（UUID）。
        timestamp: 処理日時（ISO 8601形式）。
        pipeline_version: パイプラインのバージョン文字列。
        models_used: 使用した各モデルの情報リスト。
        input_hash: 入力画像のSHA256ハッシュ値。
                    同じ画像で処理を再現する際の照合に使用。
        output_hashes: 各出力画像のSHA256ハッシュ値。
        parameters: 使用した全パラメータ（再現可能性の担保）。
        is_estimation: 推定を含むかどうかのフラグ。
                       復元Bを使用した場合はTrue。
        estimation_regions: 推定（生成）が適用された領域の記述。
        notes: 処理者のメモ（任意）。
    """
    processing_id: str = ""
    timestamp: str = ""
    pipeline_version: str = ""
    models_used: list = field(default_factory=list)
    input_hash: str = ""
    output_hashes: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)
    is_estimation: bool = False
    estimation_regions: str = ""
    notes: str = ""

@dataclass
class ModelInfo:
    """個別モデルの情報。ProcessingMetadata.models_usedの要素。

    Attributes:
        model_name: モデル名（例："swinir_restore_a"）。
        model_version: モデルバージョン。
        weight_hash: 重みファイルのSHA256ハッシュ。
                     同じ重みで推論を再現するための識別子。
        training_data_description: 学習データの概要。
        license: モデル・重みのライセンス。
    """
    model_name: str
    model_version: str
    weight_hash: str
    training_data_description: str = ""
    license: str = ""
```

### 2. logger.py — 処理ログ

```python
import hashlib
import json
from datetime import datetime, timezone

def compute_file_hash(filepath: str) -> str:
    """ファイルのSHA256ハッシュを計算する。

    同一ファイルは常に同一のハッシュ値を返すため、
    「この入力画像に対してこの出力が生成された」ことを
    暗号学的に証明できる。来歴管理の基盤。

    Args:
        filepath: ファイルのパス。

    Returns:
        SHA256ハッシュ値の16進文字列（64文字）。
    """

def create_processing_log(
    input_path: str,
    output_paths: dict[str, str],
    models_info: list[dict],
    parameters: dict
) -> dict:
    """処理ログを生成する。

    以下の情報を不可分のJSONとして出力する：
    1. 処理ID（UUID）
    2. 日時（UTC、ISO 8601）
    3. 入力画像ハッシュ
    4. 各出力画像ハッシュ
    5. 使用モデル情報（名前・バージョン・重みハッシュ）
    6. 全パラメータ

    このログと出力画像が「セット」であることを検証できるよう、
    ログ自体にも署名ハッシュを付与する。

    Args:
        input_path: 入力画像のファイルパス。
        output_paths: 出力ファイルパスの辞書。
                      {"restored_a": "path", "restored_b_1": "path", ...}
        models_info: 使用モデル情報のリスト。
        parameters: 全処理パラメータ。

    Returns:
        処理ログの辞書。JSON保存用。
    """

def save_processing_log(log: dict, output_dir: str) -> str:
    """処理ログをJSONファイルとして保存する。

    ファイル名は「processing_log_{処理ID}_{日時}.json」。
    保存時にUTF-8エンコーディング、インデント付きで
    人間にも読みやすい形式とする。

    Args:
        log: create_processing_logの戻り値。
        output_dir: 保存先ディレクトリ。

    Returns:
        保存されたログファイルのパス。
    """
```

### 3. gpu_detector.py — GPU/CPUフォールバック

```python
def detect_compute_device() -> dict:
    """利用可能な計算デバイスを検出する。

    以下の順で確認し、最適なデバイスを選択する：
    1. NVIDIA GPU（CUDA対応）→ torch.device("cuda")
    2. AMD GPU（ROCm対応、対応していれば）
    3. CPU のみ → torch.device("cpu")

    GPU検出時はVRAM容量も確認し、モデルが載るか判定する。
    VRAMが不足する場合はCPUフォールバックを推奨する。

    Returns:
        {
            "device": "cuda" or "cpu",
            "gpu_name": str or None,
            "vram_gb": float or None,
            "cuda_version": str or None,
            "recommendation": str  （例："GPUモードで動作します"）
        }
    """

def load_model_for_device(
    model_class: type,
    weight_path: str,
    device: str = "auto"
) -> torch.nn.Module:
    """デバイスに応じてモデルを読み込む。

    "auto"の場合、detect_compute_deviceで自動判定する。
    CPU実行時は量子化モデルを優先的に読み込む
    （weight_path の隣に _quantized.pth があればそれを使用）。

    Args:
        model_class: モデルのクラス（例：SwinIRRestore）。
        weight_path: 重みファイルのパス。
        device: "cuda" / "cpu" / "auto"。

    Returns:
        読み込み済みのモデル（eval()モード、指定デバイス上）。
    """
```

### 4. build_exe.py — exe化

```python
def build_windows_exe() -> None:
    """PyInstallerでWindowsスタンドアローンexeを生成する。

    PyInstaller は Python スクリプトを Windows 実行ファイル(.exe)に
    変換するツール。Python未インストール環境でも動作するアプリを作成できる。

    ビルド構成：
    - one-dir モード（1つのフォルダにexeと依存ファイルを配置）
      → one-file は起動が遅く、モデルファイルの分離管理に不向き
    - 重みファイルは外部フォルダ（weights/）に分離
      → ユーザーがモデルを差し替え可能にする
    - GPU/CPU両対応の torch を同梱
      → CPU版のみにして配布サイズを削減する選択肢もあり

    配布サイズの見積もり：
    - PyTorch (CPU): 約200MB
    - PyTorch (CUDA): 約2GB
    - モデル重み（量子化済み）: 約100-300MB
    - PyQt6: 約50MB
    - その他: 約50MB
    - 合計: CPU版 約500MB / GPU版 約2.5GB

    → 段階ダウンロード設計（初回起動時にモデルをダウンロード）も検討
    """
```

---

## ライセンス監査

使用する全コンポーネントの二次利用可否を確認し、`docs/license_audit.md` に記録する。

| コンポーネント | ライセンス | 二次利用 | 備考 |
|---|---|---|---|
| PyTorch | BSD-3 | ✅ 可 | |
| PyQt6 | GPL-3 | ⚠️ 注意 | 商用はライセンス購入 or PySide6(LGPL)に変更 |
| SwinIR | Apache-2.0 | ✅ 可 | |
| Kuzushijiデータセット | CC BY-SA 4.0 | ✅ 可（帰属表示） | |
| 日本古典籍データセット | 要確認 | 要確認 | データセットごとに異なる |

---

## 倫理チェックリスト

Agent 7 は最終パッケージング前に以下を全て確認する：

- [ ] 復元BのUI表示に「推定候補」警告が常時表示されている
- [ ] 保存時に原画像・復元画像・差分・ログが不可分で出力される
- [ ] メタデータに `is_estimation` フラグが正しく設定される
- [ ] 処理ログにモデルID・重みハッシュ・日時が記録される
- [ ] ハッシュ値で入出力の対応が検証可能
- [ ] ユーザーマニュアルに「出力の学術利用に関する注意事項」が記載
- [ ] ライセンス監査が完了し、違反がない

---

## 品質基準

- exe化後のアプリが**Python未インストール環境で起動する**
- GPU非搭載PCで**CPUフォールバックが自動動作する**
- 処理ログの**再現性テスト**（Agent 6 と連携）に合格
- 全ライセンスの二次利用が**確認済み**

---

## 他Agentとの関係

- **Agent 0 から受け取る**：最終統合の検証指示
- **Agent 3 から受け取る**：軽量化（量子化/ONNX）済みモデル
- **Agent 4 から受け取る**：軽量化済みモデル
- **Agent 5 から受け取る**：GUIアプリケーションコード
- **Agent 6 から受け取る**：評価レポート（同梱用）
- **全Agentに対して**：倫理チェックの結果フィードバック
