"""メタデータスキーマ定義・読み書きモジュール。

文化財資料の処理に関わるメタデータを管理する。
デジタル遺産保存ガイドラインが求める「処置の記録と真正性の維持」に対応する。

使用例:
    meta = InputMetadata(filename="photo_001.tif", resolution_dpi=400)
    proc = ProcessingMetadata(
        processing_id=str(uuid.uuid4()),
        timestamp=datetime.now(timezone.utc).isoformat(),
        pipeline_version="0.1.0",
        is_estimation=True,
    )
    save_metadata(meta, proc, output_dir="output/")
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class InputMetadata:
    """入力画像のメタデータ。ユーザーが入力する資料情報。

    紙種や撮影条件は任意入力とし、未入力でもアプリは動作する。
    ただし入力があればモデルの精度向上や、来歴記録の充実に寄与する。

    Attributes:
        filename: ファイル名。
        resolution_dpi: 解像度（dpi）。400-600を推奨。
        color_mode: 色モード。"rgb"（推奨）または "grayscale"。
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

    def to_dict(self) -> dict[str, Any]:
        """辞書形式に変換する。

        Returns:
            全フィールドを含む辞書。
        """
        return asdict(self)


@dataclass
class ModelInfo:
    """個別モデルの情報。ProcessingMetadata.models_used の要素。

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

    def to_dict(self) -> dict[str, Any]:
        """辞書形式に変換する。

        Returns:
            全フィールドを含む辞書。
        """
        return asdict(self)


@dataclass
class ProcessingMetadata:
    """処理結果のメタデータ。自動生成される処理来歴情報。

    デジタル遺産保存ガイドラインが求める
    「処置の記録と保存」「真正性（authenticity）の維持」に対応。
    出力が "推定" であることを機械可読な形式で明示する。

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
                       復元Bを使用した場合は True。
        estimation_regions: 推定（生成）が適用された領域の記述。
        notes: 処理者のメモ（任意）。
    """

    processing_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    pipeline_version: str = "0.1.0"
    models_used: list[ModelInfo] = field(default_factory=list)
    input_hash: str = ""
    output_hashes: dict[str, str] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)
    is_estimation: bool = False
    estimation_regions: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """辞書形式に変換する。ModelInfo も辞書に展開する。

        Returns:
            全フィールドを含む辞書（JSON シリアライズ可能）。
        """
        d = asdict(self)
        return d


def save_metadata(
    input_meta: InputMetadata,
    proc_meta: ProcessingMetadata,
    output_dir: str | Path
) -> str:
    """メタデータをJSONファイルとして保存する。

    InputMetadata と ProcessingMetadata をひとつの JSON にまとめて保存する。
    ファイル名は「metadata_{処理ID}.json」形式。

    Args:
        input_meta: 入力画像のメタデータ。
        proc_meta: 処理結果のメタデータ。
        output_dir: 保存先ディレクトリ。存在しない場合は作成する。

    Returns:
        保存されたメタデータファイルのパス文字列。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    combined = {
        "input": input_meta.to_dict(),
        "processing": proc_meta.to_dict(),
    }

    proc_id_short = proc_meta.processing_id[:8]
    filename = f"metadata_{proc_id_short}.json"
    meta_path = output_dir / filename

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)

    return str(meta_path)


def load_metadata(meta_path: str | Path) -> dict[str, Any]:
    """メタデータファイルを読み込む。

    Args:
        meta_path: メタデータJSONファイルのパス。

    Returns:
        メタデータの辞書。"input" と "processing" キーを含む。

    Raises:
        FileNotFoundError: ファイルが存在しない場合。
    """
    meta_path = Path(meta_path)
    if not meta_path.exists():
        raise FileNotFoundError(f"メタデータファイルが見つかりません: {meta_path}")
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)
