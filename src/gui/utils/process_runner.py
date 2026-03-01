"""学習スクリプト非同期実行モジュール。

QProcess を用いて外部 Python スクリプトを別プロセスで実行し、
標準出力・標準エラーをシグナルで通知するユーティリティクラス。
"""

from __future__ import annotations

import sys
from typing import Optional

from PyQt6.QtCore import QProcess, QProcessEnvironment, pyqtSignal, QObject


class ScriptRunner(QObject):
    """学習スクリプトを QProcess で非同期実行するクラス。

    Signals:
        log_line (str): 標準出力または標準エラーの 1 行テキスト。
        finished (int):  プロセス終了時の終了コード。
        started ():      プロセス開始時に発火。
    """

    log_line = pyqtSignal(str)
    finished = pyqtSignal(int)
    started = pyqtSignal()

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._process: Optional[QProcess] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, script_path: str, args: list[str], cwd: str = ".") -> None:
        """スクリプトを実行する。

        Args:
            script_path: 実行するスクリプトファイルパス。
            args:        コマンドライン引数のリスト。
            cwd:         作業ディレクトリ。
        """
        if self.is_running():
            return

        self._process = QProcess(self)
        self._process.setWorkingDirectory(cwd)

        # 現在の Python 環境を引き継ぐ
        env = QProcessEnvironment.systemEnvironment()
        self._process.setProcessEnvironment(env)

        # シグナル接続
        self._process.readyReadStandardOutput.connect(self._on_stdout)
        self._process.readyReadStandardError.connect(self._on_stderr)
        self._process.finished.connect(self._on_finished)

        python_exe = sys.executable
        full_args = [script_path] + args

        self._process.start(python_exe, full_args)
        if self._process.waitForStarted(3000):
            self.started.emit()
        else:
            self.log_line.emit("[ERROR] プロセスを起動できませんでした。")
            self.finished.emit(-1)

    def stop(self) -> None:
        """実行中プロセスを強制終了する。"""
        if self._process and self._process.state() != QProcess.ProcessState.NotRunning:
            self._process.kill()

    def is_running(self) -> bool:
        """プロセスが実行中かどうかを返す。"""
        if self._process is None:
            return False
        return self._process.state() != QProcess.ProcessState.NotRunning

    # ------------------------------------------------------------------
    # Internal slots
    # ------------------------------------------------------------------

    def _on_stdout(self) -> None:
        if self._process is None:
            return
        data = self._process.readAllStandardOutput()
        text = bytes(data).decode("utf-8", errors="replace")
        for line in text.splitlines():
            if line.strip():
                self.log_line.emit(line)

    def _on_stderr(self) -> None:
        if self._process is None:
            return
        data = self._process.readAllStandardError()
        text = bytes(data).decode("utf-8", errors="replace")
        for line in text.splitlines():
            if line.strip():
                self.log_line.emit(f"[STDERR] {line}")

    def _on_finished(self, exit_code: int, _exit_status: QProcess.ExitStatus) -> None:
        self.finished.emit(exit_code)
