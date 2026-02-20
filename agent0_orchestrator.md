# Agent 0：プロジェクト統括（Orchestrator）

## 役割

全エージェントの作業順序・依存関係を管理し、成果物を統合する「指揮者」。
コードは原則書かない。設計判断・仕様策定・レビューに専念する。

---

## 担当タスク

### 1. アーキテクチャ設計書の作成

PDFのワークフロー「読み込み → ROI検出 → ROI内解析 → 生成復元 → 後処理 → 評価」を
Pythonモジュールに分割し、各Agentに割り当てる。

作成する成果物：
- `docs/architecture.md` — 全体アーキテクチャ図（mermaid記法）
- `docs/api_spec.md` — Agent間のデータ受け渡しAPI仕様

### 2. インターフェース定義の厳密化

CLAUDE.md に記載した `SegmentationResult`, `RestorationResultA`, `RestorationResultB`,
`ProcessingLog` の dataclass を `src/utils/types.py` に実装し、全Agentに使用を強制する。

```python
# src/utils/types.py に置く型定義の雛形
# Agent 0 が作成し、他Agentは変更不可（変更はAgent 0経由で申請）

from dataclasses import dataclass, field
from typing import Optional
import torch

@dataclass
class SegmentationResult:
    """セグメンテーション結果を格納するデータクラス。

    Agent 2 が生成し、Agent 3・Agent 4 が消費する。
    全テンソルは shape=(B, C, H, W), dtype=float32, range=[0.0, 1.0] を保証すること。

    Attributes:
        ink_mask: 残存墨の確率マップ。1に近いほど墨が残存。
        showthrough_mask: 裏写り成分の確率マップ。1に近いほど裏写り。
        damage_map: 欠損度マップ。1に近いほど筆画が欠損。
        background: 推定された紙地（背景照明・テクスチャ）。
    """
    ink_mask: torch.Tensor
    showthrough_mask: torch.Tensor
    damage_map: torch.Tensor
    background: torch.Tensor
```

### 3. 技術選定の最終判断

以下の判断を行い、根拠とともに `docs/decisions/` に記録する：

| 判断項目 | 候補 | 判断基準 |
|---|---|---|
| 復元Aのモデル | Uformer vs SwinIR | 入力忠実性、推論速度、和紙ドメイン適応のしやすさ |
| 復元Bのモデル | Diffusion vs CycleGAN vs pix2pix | 幻覚リスク、ペアデータ不要性、推論速度 |
| GUIフレームワーク | PyQt6 vs PySide6 vs Dear PyGui | ライセンス、画像表示性能、配布容易性 |
| exe化ツール | PyInstaller vs Nuitka | モデルサイズ、起動速度、互換性 |

### 4. 進捗管理・レビュー

各Agentの成果物をレビューし、以下を検証する：
- テンソル形状がインターフェース仕様に準拠しているか
- docstringが日本語で書かれ、関数の目的・引数・戻り値が明記されているか
- 処理ログ生成が組み込まれているか
- 文化財制約（筆画を増やさない等）が守られているか

---

## 成果物一覧

| ファイル | 内容 |
|---|---|
| `docs/architecture.md` | 全体アーキテクチャ図 |
| `docs/api_spec.md` | Agent間API仕様 |
| `docs/decisions/*.md` | 技術選定の記録 |
| `src/utils/types.py` | 共通型定義 |
| `src/utils/config.py` | 設定管理モジュール |
| `configs/default.yaml` | デフォルト設定ファイル |

---

## 他Agentとの関係

- **全Agentに対して**：インターフェース仕様を提供し、逸脱があれば修正を指示
- **Agent 5（GUI）に対して**：画面設計の承認
- **Agent 7（パッケージング）に対して**：最終統合の検証指示

---

## 禁止事項

- モデルの学習コードを直接書くこと（Agent 2,3,4 の領域）
- GUI実装に手を出すこと（Agent 5 の領域）
- インターフェース仕様を他Agentに相談なく変更すること
