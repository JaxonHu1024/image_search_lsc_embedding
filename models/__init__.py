import torch
import torch.nn as nn
import timm

class TimmModel(nn.Module):
    def __init__(self, embed_dim, proj_dim, encoder):
        super().__init__()
        self.vision_encoder = encoder
        self.proj_head = nn.Linear(embed_dim, proj_dim)
        
    def forward(self, img):
        img_feat = self.vision_encoder(img)
        img_feat = self.proj_head(img_feat)
        return img_feat

def get_model(name, **kwargs):
    if name=="vit_base_512":
        from .vit_albef import VisionTransformer
        from functools import partial
        model = VisionTransformer(
            img_size=224, patch_size=16, num_classes=512, embed_dim=768, depth=12, num_heads=12,
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    elif name=="vit_base_128":
        from .vit_albef import VisionTransformer
        from functools import partial
        model = VisionTransformer(
            img_size=224, patch_size=16, num_classes=128, embed_dim=768, depth=12, num_heads=12,
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    elif name=='blip':
        from .blip_models.blip_pretrain_lsc_image_text import blip_pretrain
        model = blip_pretrain(
            med_config='configs/bert/bert_config.json',
            vit_pretrained=kwargs.get('vit_pretrained'))
    elif name == 'vit_large_patch16_224_in21k':
        model = timm.create_model(name, pretrained=True, num_classes=256)

    elif name=='swin_base_128':
        model = timm.create_model('swin_base_patch4_window7_224_in22k', pretrained=True, num_classes=128)

    elif name=='swin_large':
        model = timm.create_model('swin_large_patch4_window7_224_in22k', pretrained=True, num_classes=256)

    elif name=='convnextv2_base_256d':
        model = timm.create_model("convnextv2_base", pretrained=True,num_classes=256)

    elif name=="vit_base_6channel_512d":
        from .vit_albef import VisionTransformer
        from functools import partial
        model = VisionTransformer(
            img_size=224, in_chans=6, patch_size=16, num_classes=512, embed_dim=768, depth=12, num_heads=12,
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))
    elif name=='vit_base_dinov2_256d':
        encoder = timm.create_model('vit_base_patch14_dinov2.lvd142m', img_size=224, pretrained=True, num_classes=0)
        model = TimmModel(embed_dim=768, proj_dim=256, encoder=encoder)

    else:
        raise ValueError()
    return model


if __name__ == '__main__':
    model = get_model('vit_large_patch16_224_in21k')
    x = torch.randn(1, 3, 224, 224)
    print(model)
    print(model(x).shape)
