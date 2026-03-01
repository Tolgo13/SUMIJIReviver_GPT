# Implementation Plan: 学習用GUIアプリの開発

## 目的
既存の学習用スクリプト（`train_segmentation.py`, `train_restore_a.py`, `train_restore_b.py`）をターミナルからではなく、画面操作で実行・進捗確認できる「学習専用アプリ」を作成する。

## User Review Required
> [!IMPORTANT]
> - 本アプリは学習用であるため、推論用アプリ（`app.py`）とは分離し、**別アプリ（`src/train_app.py`）として作成**します。よろしいでしょうか？
> - 学習処理自体は別プロセス（`QProcess`）として実行し、標準出力（ログ）をGUI上に表示するアプローチとします。

## Proposed Changes

### GUIコンポーネントの追加
#### [NEW] `src/train_app.py`
学習アプリの起動用スクリプト。

#### [NEW] `src/gui/train_window.py`
学習アプリのメインウィンドウ。以下の機能を持つ。
- タブ切り替え（「領域抽出(Seg)」「墨字復元(A)」「欠損補完(B)」）
- パラメータ設定フォーム（`--data_dir`, `--epochs`, `--batch_size`, `--resume` など）
- 実行ログ表示テキストエリア
- 進捗を表すプログレスバー（標準出力をパースして更新）
- 実行/停止ボタン

### ユーティリティの追加
#### [NEW] `src/gui/utils/process_runner.py`
（必要に応じて）`QProcess` をラップして、各スクリプトを非同期に実行し、`sys.stdout` の出力をシグナルとしてGUI（`train_window.py`）に送るクラス。

### ドキュメントの保存
ユーザーの指定に基づき、`docs/training_gui/` ディレクトリ内に `task.md`, `implementation_plan.md`, `walkthrough.md` をコピー・作成します。

## Verification Plan
### Manual Verification
1. `python src/train_app.py` でアプリが起動することを確認。
2. データディレクトリを指定し、エポック数を `1` や `2` にして学習ボタンを押し、別プロセスで学習スクリプトが正しくキックされることを確認。
3. ログエリアに標準出力が表示されることを確認。
4. 設定した出力先（`weights/`）に重みファイルが保存されることを確認。
