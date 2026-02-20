"""条件付き拡散モデル（DDPM + DDIM）による欠損筆画補完（復元B）。

拡散モデルの仕組み:
    - きれいな画像に段階的にノイズを加える「拡散過程」と
      ノイズから段階的に画像を復元する「逆拡散過程」を学習する。
    - GANと異なり学習が安定しやすく高品質な生成が可能。
    - DDIM（Denoising Diffusion Implicit Models）により
      推論ステップを 1000→50 に削減する。

参照:
    - Ho et al., "DDPM: Denoising Diffusion Probabilistic Models", NeurIPS 2020
    - Song et al., "DDIM: Denoising Diffusion Implicit Models", ICLR 2021
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.types import RestorationResultB


# ---------------------------------------------------------------------------
# ノイズスケジュール
# ---------------------------------------------------------------------------

def make_cosine_schedule(T: int) -> dict[str, torch.Tensor]:
    """コサインノイズスケジュールを生成する。

    線形スケジュールより小ステップ側のノイズが少なく、
    画像の細部を壊しにくい。
    Nichol & Dhariwal (2021) に基づく。

    Args:
        T: 拡散ステップ数（学習時）。

    Returns:
        スケジュールパラメータの辞書:
            betas, alphas, alphas_cumprod,
            alphas_cumprod_prev, sqrt_alphas_cumprod,
            sqrt_one_minus_alphas_cumprod, log_one_minus_alphas_cumprod,
            sqrt_recip_alphas_cumprod, sqrt_recipm1_alphas_cumprod,
            posterior_variance
    """
    s = 0.008  # オフセット（ゼロ付近の数値安定化）
    t = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
    alphas_cumprod = f / f[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    betas = betas.clamp(0.0001, 0.9999).float()

    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "alphas_cumprod_prev": alphas_cumprod_prev,
        "sqrt_alphas_cumprod": torch.sqrt(alphas_cumprod),
        "sqrt_one_minus_alphas_cumprod": torch.sqrt(1.0 - alphas_cumprod),
        "sqrt_recip_alphas": torch.sqrt(1.0 / alphas),
        "posterior_variance": betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod),
    }


# ---------------------------------------------------------------------------
# U-Net バックボーン（ノイズ予測ネットワーク）
# ---------------------------------------------------------------------------

class _SinusoidalPosEmb(nn.Module):
    """正弦波時刻埋め込み。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / (half - 1)
        )
        emb = t.float()[:, None] * freqs[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class _ResBlock(nn.Module):
    """時刻埋め込み付き残差ブロック。"""

    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.GroupNorm(min(8, in_ch), in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
        )
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, out_ch))
        self.conv2 = nn.Sequential(
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.conv2(h)
        return h + self.skip(x)


class _AttentionBlock(nn.Module):
    """単一解像度の自己注意ブロック。"""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(min(8, ch), ch)
        self.attn = nn.MultiheadAttention(ch, num_heads=max(1, ch // 64), batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x).flatten(2).transpose(1, 2)  # (B, H*W, C)
        h, _ = self.attn(h, h, h)
        h = h.transpose(1, 2).view(B, C, H, W)
        return x + h


class DiffusionUNet(nn.Module):
    """DDPM のノイズ予測 U-Net。

    条件入力（元画像・残存墨マスク・欠損マップ）を受け取り、
    ステップ t におけるノイズ ε を予測する。

    条件入力の結合方式: 入力チャンネルに concat する単純な方法を採用。
    """

    def __init__(
        self,
        in_channels: int = 8,
        out_channels: int = 3,
        model_channels: int = 128,
        num_res_blocks: int = 2,
        attention_resolutions: tuple[int, ...] = (16, 8),
        channel_mult: tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        time_emb_dim = model_channels * 4
        self.time_emb = nn.Sequential(
            _SinusoidalPosEmb(model_channels),
            nn.Linear(model_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        ch = model_channels
        self.input_conv = nn.Conv2d(in_channels, ch, 3, padding=1)

        self.downs: nn.ModuleList = nn.ModuleList()
        self.down_channels: list[int] = [ch]
        cur_res = 512  # 初期解像度（パッチサイズ前提）

        for level, mult in enumerate(channel_mult):
            out_ch = model_channels * mult
            for _ in range(num_res_blocks):
                self.downs.append(_ResBlock(ch, out_ch, time_emb_dim))
                ch = out_ch
                self.down_channels.append(ch)
                if cur_res in attention_resolutions:
                    self.downs.append(_AttentionBlock(ch))
            if level < len(channel_mult) - 1:
                self.downs.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
                self.down_channels.append(ch)
                cur_res //= 2

        self.mid = nn.ModuleList([
            _ResBlock(ch, ch, time_emb_dim),
            _AttentionBlock(ch),
            _ResBlock(ch, ch, time_emb_dim),
        ])

        self.ups: nn.ModuleList = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mult))):
            out_ch = model_channels * mult
            for i in range(num_res_blocks + 1):
                skip_ch = self.down_channels.pop()
                self.ups.append(_ResBlock(ch + skip_ch, out_ch, time_emb_dim))
                ch = out_ch
                if cur_res in attention_resolutions:
                    self.ups.append(_AttentionBlock(ch))
            if level > 0:
                self.ups.append(nn.ConvTranspose2d(ch, ch, 2, stride=2))
                cur_res *= 2

        self.out = nn.Sequential(
            nn.GroupNorm(min(8, ch), ch),
            nn.SiLU(),
            nn.Conv2d(ch, out_channels, 3, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: ノイジー画像。shape=(B, 3, H, W)。
            t: タイムステップ。shape=(B,)。
            cond: 条件テンソル。shape=(B, cond_ch, H, W)。

        Returns:
            予測ノイズ。shape=(B, 3, H, W)。
        """
        t_emb = self.time_emb(t)
        h = self.input_conv(torch.cat([x, cond], dim=1))

        skips: list[torch.Tensor] = []
        for layer in self.downs:
            if isinstance(layer, (_ResBlock,)):
                h = layer(h, t_emb)
            elif isinstance(layer, _AttentionBlock):
                h = layer(h)
            else:
                h = layer(h)
            skips.append(h)

        for layer in self.mid:
            if isinstance(layer, _ResBlock):
                h = layer(h, t_emb)
            else:
                h = layer(h)

        for layer in self.ups:
            if isinstance(layer, _ResBlock):
                h = torch.cat([h, skips.pop()], dim=1)
                h = layer(h, t_emb)
            elif isinstance(layer, _AttentionBlock):
                h = layer(h)
            else:
                h = layer(h)

        return self.out(h)


# ---------------------------------------------------------------------------
# ConditionalDiffusionRestore
# ---------------------------------------------------------------------------

class ConditionalDiffusionRestore(nn.Module):
    """条件付き拡散モデル（DDPM）による欠損筆画補完。

    条件付き生成:
        条件 1: 元画像（劣化した状態）
        条件 2: 残存墨マスク（変えてはいけない領域）
        条件 3: 欠損マップ（補完してほしい領域）
    これらを与えた上で欠損領域のみを生成する。

    入力:
        image: 元画像 (B, 3, H, W)
        ink_mask: 残存墨マスク (B, 1, H, W)
        damage_map: 欠損度マップ (B, 1, H, W)
    出力:
        RestorationResultB（candidates + uncertainty + diff_layer）
    """

    def __init__(
        self,
        model_channels: int = 128,
        num_res_blocks: int = 2,
        attention_resolutions: tuple[int, ...] = (16, 8),
        diffusion_steps: int = 1000,
        inference_steps: int = 50,
    ) -> None:
        """
        Args:
            model_channels: U-Net の基底チャンネル数。
            num_res_blocks: 各解像度の残差ブロック数。
            attention_resolutions: 注意を適用する解像度。
            diffusion_steps: 学習時の拡散ステップ数（標準 1000）。
            inference_steps: 推論時の DDIM ステップ数。50 程度で十分。
        """
        super().__init__()
        self.diffusion_steps = diffusion_steps
        self.inference_steps = inference_steps

        # ノイズスケジュールを登録（学習パラメータではない）
        schedule = make_cosine_schedule(diffusion_steps)
        for k, v in schedule.items():
            self.register_buffer(k, v)

        # 条件チャンネル: original(3) + ink_mask(1) + damage_map(1) = 5
        self.unet = DiffusionUNet(
            in_channels=3 + 5,  # noisy_x(3) + cond(5)
            out_channels=3,
            model_channels=model_channels,
            num_res_blocks=num_res_blocks,
            attention_resolutions=attention_resolutions,
        )

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """拡散過程: x0 にタイムステップ t のノイズを加える。

        q(x_t | x_0) = sqrt(ᾱ_t) * x_0 + sqrt(1-ᾱ_t) * ε

        Args:
            x0: きれいな画像。shape=(B, 3, H, W)。
            t: タイムステップ。shape=(B,)。
            noise: ノイズ（None なら自動生成）。

        Returns:
            ノイジー画像 x_t。shape=(B, 3, H, W)。
        """
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha_bar = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        return sqrt_alpha_bar * x0 + sqrt_one_minus * noise

    def predict_noise(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """ノイズ予測: U-Net でノイズ ε を推定する。

        Args:
            x_t: ノイジー画像。
            t: タイムステップ。
            cond: 条件テンソル。shape=(B, 5, H, W)。

        Returns:
            予測ノイズ。shape=(B, 3, H, W)。
        """
        return self.unet(x_t, t, cond)

    def compute_loss(
        self,
        x0: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """学習損失（シンプルなノイズ予測 MSE 損失）を計算する。

        Args:
            x0: きれいな画像（Ground Truth）。shape=(B, 3, H, W)。
            cond: 条件テンソル。shape=(B, 5, H, W)。

        Returns:
            スカラーの MSE 損失値。
        """
        B = x0.shape[0]
        t = torch.randint(0, self.diffusion_steps, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        pred_noise = self.predict_noise(x_t, t, cond)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def ddim_sample(
        self,
        shape: tuple[int, ...],
        cond: torch.Tensor,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """DDIM による高速サンプリング。

        確定的サンプリング（eta=0）により同じ入力から
        少しだけ異なる結果を得たい場合は eta > 0 にする。
        eta=0 が最も高速で再現性があり、eta=1 が DDPM 相当。

        Args:
            shape: 出力テンソルの shape。(B, 3, H, W)。
            cond: 条件テンソル。shape=(B, 5, H, W)。
            eta: 確率的サンプリングの係数。0=確定的、1=DDPM 相当。

        Returns:
            生成画像。shape=(B, 3, H, W), range=[0, 1]。
        """
        device = cond.device
        T = self.diffusion_steps
        # 等間隔サブセット
        step_seq = torch.linspace(0, T - 1, self.inference_steps, dtype=torch.long)
        step_seq = step_seq.flip(0)  # T→0 の逆順

        x = torch.randn(shape, device=device)

        for i, t_cur in enumerate(step_seq):
            t_prev = step_seq[i + 1] if i + 1 < len(step_seq) else torch.tensor(-1)
            t_batch = t_cur.expand(shape[0]).to(device)

            # ノイズ予測
            eps = self.predict_noise(x, t_batch, cond)

            # α の取得
            alpha_bar = self.alphas_cumprod[t_cur]
            alpha_bar_prev = self.alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)

            # DDIM 更新則
            x0_pred = (x - torch.sqrt(1 - alpha_bar) * eps) / torch.sqrt(alpha_bar)
            x0_pred = x0_pred.clamp(-1.0, 1.0)

            sigma = eta * torch.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar) * (1 - alpha_bar / alpha_bar_prev))
            direction = torch.sqrt(1 - alpha_bar_prev - sigma ** 2) * eps
            noise = sigma * torch.randn_like(x) if eta > 0 else torch.zeros_like(x)

            x = torch.sqrt(alpha_bar_prev) * x0_pred + direction + noise

        # [0, 1] に正規化
        return ((x + 1.0) / 2.0).clamp(0.0, 1.0)

    def forward(
        self,
        image: torch.Tensor,
        ink_mask: torch.Tensor,
        damage_map: torch.Tensor,
        num_candidates: int = 3,
        damage_threshold: float = 0.5,
    ) -> RestorationResultB:
        """推論: 複数の復元候補を生成する。

        処理の流れ:
        1. 欠損領域（damage_map > threshold）を inpainting マスクとする
        2. num_candidates 回の独立サンプリング（eta>0 で確率的に）
        3. 残存墨領域にコピー制約を適用（元画像を強制保持）
        4. 候補間の分散から不確実性マップを算出

        Args:
            image: 元画像。shape=(B, 3, H, W), range=[0, 1]。
            ink_mask: 残存墨マスク。shape=(B, 1, H, W)。
            damage_map: 欠損度マップ。shape=(B, 1, H, W)。
            num_candidates: 生成する候補数（デフォルト 3）。
            damage_threshold: 欠損とみなす閾値。

        Returns:
            RestorationResultB:
                candidates: 候補リスト × num_candidates（各 (B, 3, H, W)）
                uncertainty: 不確実性マップ (B, 1, H, W)
                diff_layer: 平均候補と元画像の差分 (B, 3, H, W)
        """
        B, _, H, W = image.shape
        cond = torch.cat([image, ink_mask, damage_map], dim=1)  # (B, 5, H, W)
        # ダミーのゼロパッドで 5ch に合わせる（元形式 RGB+mask+damage = 5ch）
        # 既に 5ch なので OK

        candidates: list[torch.Tensor] = []
        for _ in range(num_candidates):
            gen = self.ddim_sample((B, 3, H, W), cond, eta=0.2)
            # コピー制約: 残存墨領域は元画像を保持
            constraint_mask = (ink_mask > 0.5).float()
            gen = image * constraint_mask + gen * (1.0 - constraint_mask)
            candidates.append(gen)

        # 不確実性マップ: 候補間の輝度分散
        stacked = torch.stack(candidates, dim=0)  # (N, B, 3, H, W)
        mean_cand = stacked.mean(dim=0)
        var_cand = stacked.var(dim=0)  # (B, 3, H, W)
        uncertainty = var_cand.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        # [0, 1] に正規化
        max_var = uncertainty.max().clamp(min=1e-8)
        uncertainty = (uncertainty / max_var).clamp(0.0, 1.0)

        diff_layer = mean_cand - image

        return RestorationResultB(
            candidates=candidates,
            uncertainty=uncertainty,
            diff_layer=diff_layer,
        )
