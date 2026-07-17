import timm
import torch

# model = timm.create_model('swin_base_patch4_window7_224', pretrained=True)
# model = timm.create_model('swin_base_patch4_window7_224_in22k', pretrained=True, num_classes=512)
# model = timm.create_model('swin_base_patch4_window12_384', pretrained=True)
# model = timm.create_model('swin_base_patch4_window12_384_in22k', pretrained=True)

# model = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=512)
# model = timm.create_model('vit_base_patch16_384', pretrained=True)
# model = timm.create_model('vit_base_patch16_224_in21k', pretrained=True, num_classes=512)
# model = timm.create_model('vit_base_patch16_224_miil_in21k', pretrained=True)

def main():
    model = timm.create_model('vit_large_patch16_224_in21k', pretrained=True, num_classes=512)
    print(model)

    image_size = 224
    inputs = torch.randn(1, 3, image_size, image_size)
    feature = model.forward_features(inputs)
    print(f'feature: {feature.shape}')
    output = model(inputs)
    print(f'out: {output.shape}')


if __name__ == "__main__":
    main()
