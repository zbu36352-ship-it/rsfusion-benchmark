import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# Local imports
from .backbones.dinov3.vision_transformer import vit_large
from .components.auxiliary import AuxiliaryExpert
from .decode_heads.uper_head import SimpleUperHead
from .fusion.glm import GatedLateralModule
from .peft import inject_lora_into_vit


class M2DINO(nn.Module):
    VALID_VARIANTS = {"full", "rgb_only", "aux_only", "simple_fusion", "hm3e", "hm3e_glm"}
    VALID_PEFT = {"m2dino", "full_ft", "lora", "adapter"}
    VALID_TASC = {"tasc", "none", "ungated_aux", "optical"}

    def __init__(
        self,
        backbone_weights_path,
        num_classes=10,
        in_chans=3,
        aux_chans=1,
        variant="full",
        peft_mode="m2dino",
        lora_rank=2,
        adapter_dim=128,
        tasc_mode=None,
    ):
        super().__init__()

        if variant not in self.VALID_VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(self.VALID_VARIANTS)}")
        if peft_mode not in self.VALID_PEFT:
            raise ValueError(f"Unknown peft_mode {peft_mode!r}; choose from {sorted(self.VALID_PEFT)}")

        self.variant = variant
        self.peft_mode = peft_mode
        self.use_auxiliary = variant not in {"rgb_only", "aux_only"}
        self.use_hm3e_runtime = variant in {"hm3e", "hm3e_glm", "full"} and peft_mode == "m2dino"
        self.use_glm = variant in {"hm3e_glm", "full"}
        self.use_deep_aux_fusion = variant not in {"rgb_only", "aux_only"}
        self.tasc_mode = tasc_mode or ("tasc" if variant == "full" else "none")
        if self.tasc_mode not in self.VALID_TASC:
            raise ValueError(f"Unknown tasc_mode {self.tasc_mode!r}; choose from {sorted(self.VALID_TASC)}")

        # Instantiate Backbone
        # Full Adapter Strategy: Inject adapters at shallow and deep layers
        hm3e_indices = [5, 11, 17, 20, 22, 23]
        out_indices = [5, 11, 17, 23]

        self.backbone = vit_large(
            patch_size=16,
            img_size=518,
            layerscale_init=1e-5,
            in_chans=in_chans,
            use_hm3e=True,
            hm3e_indices=hm3e_indices,
            hm3e_rank=32,
            aux_chans=aux_chans,
            out_indices=out_indices
        )

        # Load Backbone Weights
        if os.path.exists(backbone_weights_path):
            print(f"Loading backbone weights from {backbone_weights_path}")
            try:
                state_dict = torch.load(backbone_weights_path, map_location="cpu", weights_only=False)
                if "model" in state_dict:
                    state_dict = state_dict["model"]
                if "teacher" in state_dict:
                    state_dict = state_dict["teacher"]
                state_dict = {k: v for k, v in state_dict.items() if not k.startswith("head")}
                msg = self.backbone.load_state_dict(state_dict, strict=False)
                print(f"Backbone weights loaded: {msg}")
            except Exception as e:
                print(f"Error loading backbone weights: {e}")
        else:
            print(f"Warning: Backbone weights not found at {backbone_weights_path}")

        self.backbone.enable_hm3e_runtime = self.use_hm3e_runtime

        if peft_mode == "lora":
            self.lora_wrapped_layers = inject_lora_into_vit(self.backbone, rank=lora_rank)
        else:
            self.lora_wrapped_layers = 0

        if peft_mode == "adapter":
            self.backbone.enable_conventional_adapters(bottleneck_dim=adapter_dim)

        # Configure backbone-side trainability. In the M2-DINO paper mode,
        # most pretrained weights are fixed while selected normalization /
        # positional parameters and inserted adaptation modules stay trainable.

        self._configure_backbone_trainability()

        # --- Module 1: Auxiliary Expert ---
        self.aux_expert = AuxiliaryExpert(in_chans=aux_chans)

        # --- Module 2: Simplified Fusion (Concat + 1x1 Conv) ---
        embed_dim = 1024
        # Replaced SpatialGatedFusion with a simple 1x1 Conv
        # Input: Concat(RGB_feat, Aux_feat) -> 2 * embed_dim
        # Output: embed_dim
        self.fusion_23 = nn.Conv2d(embed_dim * 2, embed_dim, 1)

        # --- Module 3: Shallow Injection & FPN ---
        out_dim = 256

        # Level 3 (Stride 32) 依然使用简单的 1x1 降维
        self.proj_23 = nn.Conv2d(embed_dim, out_dim, 1)

        # Gated lateral fusion for the stride-16 and stride-8 pyramid levels.
        self.gated_lat_17 = GatedLateralModule(in_channels=embed_dim, out_channels=out_dim)
        self.gated_lat_11 = GatedLateralModule(in_channels=embed_dim, out_channels=out_dim)

        if not self.use_glm:
            self.plain_lat_17 = nn.Conv2d(embed_dim, out_dim, 1)
            self.plain_lat_11 = nn.Conv2d(embed_dim, out_dim, 1)

        # Level 0 (Stride 4) 保留 proj_5，因为此处伴随浅层特征注入
        self.proj_5 = nn.Conv2d(embed_dim, out_dim, 1)
        self.shallow_inject = nn.Conv2d(32, out_dim, 1)
        self.shallow_gate = nn.Sequential(
            nn.Conv2d(out_dim, 1, 1),
            nn.Sigmoid()
        )

        if self.tasc_mode == "optical":
            self.optical_shallow = nn.Sequential(
                nn.Conv2d(in_chans, 32, kernel_size=7, stride=4, padding=3, bias=True),
                nn.ReLU(inplace=True),
            )

        self.embed_dim = out_dim

        # Instantiate Head (Replaced Mask2FormerHead with SimpleUperHead)
        self.head = SimpleUperHead(
            in_channels=self.embed_dim,  # 256
            channels=512,  # Hidden channels for fusion
            num_classes=num_classes
        )

        if peft_mode == "full_ft":
            for param in self.parameters():
                param.requires_grad = True

        self._freeze_unused_variant_modules()

    def _configure_backbone_trainability(self):
        """Configure only the backbone-side PEFT policy.

        Decoder/fusion modules stay trainable for all comparison modes. For a
        neutral LoRA/Adapter comparison, pair ``peft_mode`` with
        ``variant=simple_fusion`` so M2-DINO-specific H-M3E/GLM/TASC are off.
        """
        for param in self.backbone.parameters():
            param.requires_grad = False

        if self.peft_mode == "full_ft":
            for param in self.backbone.parameters():
                param.requires_grad = True
            return

        if self.peft_mode == "lora":
            for name, param in self.backbone.named_parameters():
                if "lora_a" in name or "lora_b" in name:
                    param.requires_grad = True
            return

        if self.peft_mode == "adapter":
            for name, param in self.backbone.named_parameters():
                if "peft_adapters" in name:
                    param.requires_grad = True
            return

        for name, param in self.backbone.named_parameters():
            if "norm" in name:
                param.requires_grad = True
            if "rope_embed" in name or "pos_embed" in name:
                param.requires_grad = True
            if self.use_hm3e_runtime and ("hm3e_adapters" in name or "aux_projector" in name):
                param.requires_grad = True

    @staticmethod
    def _freeze(module):
        for param in module.parameters():
            param.requires_grad = False

    def _freeze_unused_variant_modules(self):
        if not self.use_auxiliary:
            self._freeze(self.aux_expert)
        if not self.use_deep_aux_fusion:
            self._freeze(self.fusion_23)
        if not self.use_glm:
            self._freeze(self.gated_lat_17)
            self._freeze(self.gated_lat_11)
        if self.tasc_mode == "none":
            self._freeze(self.shallow_inject)
            self._freeze(self.shallow_gate)
        elif self.tasc_mode == "ungated_aux":
            self._freeze(self.shallow_gate)

    def forward(self, optical_images, aux_images=None):
        B, C, H, W = optical_images.shape

        backbone_input = optical_images
        backbone_aux = aux_images if self.use_hm3e_runtime else None
        if self.variant == "aux_only":
            if aux_images is None:
                raise ValueError("variant='aux_only' requires an auxiliary input")
            if aux_images.shape[1] == 1:
                backbone_input = aux_images.repeat(1, 3, 1, 1)
            elif aux_images.shape[1] >= 3:
                backbone_input = aux_images[:, :3]
            else:
                backbone_input = aux_images[:, :1].repeat(1, 3, 1, 1)
            backbone_aux = None

        # 1. Auxiliary Expert Forward
        # x4: Stride 4, feat: Stride 16, gate: Stride 16
        if self.use_auxiliary and aux_images is not None:
            x4, aux_feat, aux_gate = self.aux_expert(aux_images)
        else:
            # Handle case where aux_images might be None
            # Create dummy tensors to avoid crash
            x4 = torch.zeros(B, 32, H // 4, W // 4, device=optical_images.device)
            aux_feat = torch.zeros(B, 1024, H // 16, W // 16, device=optical_images.device)
            aux_gate = torch.zeros(B, 1, H // 16, W // 16, device=optical_images.device)

        # 2. Backbone Forward
        # Pass aux_images to backbone for Adapter interaction
        features_list = self.backbone.forward_features(backbone_input, x_aux=backbone_aux)

        # Reshape tokens to 2D maps
        H_feat, W_feat = H // 16, W // 16
        n_patches = H_feat * W_feat

        feats_2d = []
        for feat in features_list:
            patches = feat[:, -n_patches:, :]
            patches = patches.permute(0, 2, 1).reshape(B, 1024, H_feat, W_feat)
            feats_2d.append(patches)

        f5, f11, f17, f23 = feats_2d

        # 3. Apply Simplified Fusion (Module 2)
        # Only at Layer 23
        # Concatenate RGB features and Aux features
        # f23: [B, 1024, H/16, W/16]
        # aux_feat: [B, 1024, H/16, W/16]
        # aux_gate is ignored

        # Ensure aux_feat matches f23 size (just in case of rounding issues, though strides match)
        if self.use_deep_aux_fusion:
            if aux_feat.shape[-2:] != f23.shape[-2:]:
                aux_feat = F.interpolate(aux_feat, size=f23.shape[-2:], mode='bilinear', align_corners=False)
            cat_feat = torch.cat([f23, aux_feat], dim=1)
            f23_fused = self.fusion_23(cat_feat)
        else:
            f23_fused = f23

        # 4. Build FPN Pyramid
        # Level 3 (Stride 32): From f23_fused
        p23 = self.proj_23(f23_fused)
        p23 = F.avg_pool2d(p23, kernel_size=2, stride=2)

        # Level 2 (Stride 16): Gated Fusion (替代原有的 p17_lat + p23_up)
        # 注意：GatedLateralModule 内部自带 lateral_conv，输入需为 Backbone 原始特征 f17
        p23_up = F.interpolate(p23, size=f17.shape[-2:], mode='bilinear', align_corners=False)
        if self.use_glm:
            p17 = self.gated_lat_17(lateral_feat=f17, upsampled_feat=p23_up)
        else:
            p17 = self.plain_lat_17(f17) + p23_up

        # Level 1 (Stride 8): Gated Fusion (替代原有的 p11_lat + p17_up)
        p17_up = F.interpolate(p17, size=f11.shape[-2:], mode='bilinear', align_corners=False)
        if self.use_glm:
            p11_pre = self.gated_lat_11(lateral_feat=f11, upsampled_feat=p17_up)
        else:
            p11_pre = self.plain_lat_11(f11) + p17_up
        p11 = F.interpolate(p11_pre, scale_factor=2.0, mode='bilinear', align_corners=False)

        # Level 0 (Stride 4): From f5 (Module 3: Shallow Injection 保留原有巧妙设计)
        p5_lat = self.proj_5(f5)
        p5_up = F.interpolate(p5_lat, scale_factor=4.0, mode='bilinear', align_corners=False)

        if self.tasc_mode == "none":
            aux_inject = 0.0
        elif self.tasc_mode == "ungated_aux":
            aux_inject = self.shallow_inject(x4)
        elif self.tasc_mode == "optical":
            optical_x4 = self.optical_shallow(optical_images)
            optical_inject_feat = self.shallow_inject(optical_x4)
            aux_inject = optical_inject_feat * self.shallow_gate(optical_inject_feat)
        else:
            aux_inject_feat = self.shallow_inject(x4)
            aux_inject_gate = self.shallow_gate(aux_inject_feat)
            aux_inject = aux_inject_feat * aux_inject_gate

        p11_up = F.interpolate(p11, size=p5_up.shape[-2:], mode='bilinear', align_corners=False)

        # Final Fusion for P4
        p5 = p5_up + p11_up + aux_inject

        multi_scale_features = {
            "1": p5,  # Stride 4
            "2": p11,  # Stride 8
            "3": p17,  # Stride 16
            "4": p23,  # Stride 32
        }

        # Head Forward
        outputs = self.head(multi_scale_features)

        # Upsample to original resolution (Stride 4 -> Stride 1)
        outputs = F.interpolate(outputs, size=(H, W), mode='bilinear', align_corners=False)

        return outputs


# Backward-compatible alias for older scripts. Checkpoints store state_dict keys,
# so the class rename does not change existing checkpoint parameter names.
DinoMask2Former = M2DINO
