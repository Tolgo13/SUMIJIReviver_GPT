"""後処理パッケージ。

筆致保持合成・差分レイヤ生成・不確実性マップ生成を提供する。
torch に依存するため直接インポートを推奨:
    from src.postprocess.blend import stroke_preserving_blend, alpha_blend
    from src.postprocess.diff_layer import create_diff_layer, visualize_diff_as_rgb
"""
