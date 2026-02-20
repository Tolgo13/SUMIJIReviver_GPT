"""モデルパッケージ。

torch に依存するため、必要なモジュールを直接インポートすること:
    from src.models.roi_unet import ROIUNet
    from src.models.multitask_seg import MultiTaskSegNet
    from src.models.seg_losses import SegmentationLoss, MultiTaskLoss

復元モデル（Agent 3, 4）は Phase 2 後半で実装予定:
    src/models/restoration_a/  - SwinIR ベース保守的復元
    src/models/restoration_b/  - Diffusion ベース補完生成
"""
