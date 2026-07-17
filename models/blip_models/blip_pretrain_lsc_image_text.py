### Large-scale classification loss applied to image and text embeddings.

from .med import BertConfig, BertModel, BertLMHeadModel
from transformers import BertTokenizer
import transformers
transformers.logging.set_verbosity_error()

from torch import nn
import torch.nn.functional as F

from my_datasets.image_text import need_add_tokens
from utils.security import load_checkpoint

class BLIP_Pretrain(nn.Module):
    def __init__(self,
                 med_config = 'configs/bert/bert_config.json',
                 image_size = 224,
                 vit = 'base',
                 vit_grad_ckpt = False,
                 vit_ckpt_layer = 0,
                 embed_dim = 256,
                 vit_pretrained = None,
                 ):
        """
        Args:
            med_config (str): path for the mixture of encoder-decoder model's configuration file
            image_size (int): input image size
            vit (str): model size of vision transformer
            vit_pretrained (str, optional): local path to a checkpoint whose
                ``state_dict_backbone`` initializes the vision encoder. When
                ``None`` the encoder is left randomly initialized.
        """
        super().__init__()

        self.visual_encoder, vision_width = create_vit()

        if vit_pretrained:
            print("init ViT from a trusted local checkpoint")
            state_dict = load_checkpoint(vit_pretrained)['state_dict_backbone']
            msg = self.visual_encoder.load_state_dict(state_dict, strict=True)
            print(msg)


        # elif vit=='large':
        #     from timm.models.helpers import load_custom_pretrained
        #     from timm.models.vision_transformer import default_cfgs
        #     load_custom_pretrained(self.visual_encoder,default_cfgs['vit_large_patch16_224_in21k'])
               
        self.tokenizer = init_tokenizer()   
        encoder_config = BertConfig.from_json_file(med_config)
        encoder_config.encoder_width = vision_width
        self.text_encoder = BertModel.from_pretrained(
            "bert-base-uncased",
            config=encoder_config,
            add_pooling_layer=False,
            trust_remote_code=False,
            use_safetensors=True,
            weights_only=True,
        )
        self.text_encoder.resize_token_embeddings(len(self.tokenizer)) 


        text_width = self.text_encoder.config.hidden_size
        
        self.vision_proj = nn.Linear(vision_width, embed_dim)
        self.text_proj = nn.Linear(text_width, embed_dim)

        
        
    def forward(self, image, caption):        
        image_embeds = self.visual_encoder(image) 
        image_feat = F.normalize(self.vision_proj(image_embeds),dim=-1)
        
        text = self.tokenizer(caption, padding='max_length', truncation=True, max_length=30, 
                              return_tensors="pt").to(image.device)  
        text_output = self.text_encoder(text.input_ids, attention_mask = text.attention_mask,                      
                                        return_dict = True, mode = 'text')            
        text_feat = F.normalize(self.text_proj(text_output.last_hidden_state[:,0,:]),dim=-1)                 
                   
        return image_feat, text_feat
 



                        
def blip_pretrain(**kwargs):
    model = BLIP_Pretrain(**kwargs)
    return model 


def create_vit():
    from ..vit_albef import VisionTransformer
    from functools import partial
    model = VisionTransformer(
        img_size=224, patch_size=16, num_classes=512, embed_dim=768, depth=12, num_heads=12,
        mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))     

    return model, 512

def init_tokenizer():
    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased",
        trust_remote_code=False,
    )
    tokenizer.add_special_tokens({'bos_token':'[DEC]'})
    tokenizer.add_special_tokens({'additional_special_tokens':['[ENC]']})       
    tokenizer.enc_token_id = tokenizer.additional_special_tokens_ids[0]


    #### add extra domain-specific tokens
    print("init_tokens.... " + str(len(tokenizer)))

    new_tokens = set(need_add_tokens) - set(tokenizer.vocab.keys())

    # num_added_toks = tokenizer.add_tokens(list(new_tokens), single_word=True)
    num_added_toks = tokenizer.add_tokens(list(new_tokens))

    print("added tokens.... "+str(num_added_toks))

    print("now_tokens.... " + str(len(tokenizer)))
    return tokenizer



