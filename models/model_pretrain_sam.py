


#write the code for vision transformer for MAE then we get good understanding of transformer based model  

import torch
import torch.nn as nn 
import torch.utils.checkpoint as cp
from timm.model.layers import trunk_normal_ as __call_trunc_normal_

def trunk_normal_(tensor, mean = 0., std = 1.):
    __call_trunc_normal_(tensor, mean=mean, std=std, a=-std, b=std)
     
class PretrainVisionTransformerEncoder():


class PretrainVisionTransformerDecoder():

class PretrainVisionTransformer(nn.Module):

    def __init__(self,
                img_size = 224,
                encoder_emb_dim = 768,
                
                encoder_in_channel = 3,
                encoder_num_classes=0,
                encoder_depth=12,
                encoder_heads=12,

                decoder_emb_dim = 512,
                decoder_num_heads=8,
                decoder_depth=8,
                decoder_num_classes=1536,
                mlp_ratio=4.,

                qkv_bias=True,
                #below are regularizers 
                drop_rate=0.,
                attn_drop_rate=0.,
                drop_path_rate=0.,

                norm_layer=nn.LayerNorm,

                tubelet_size=2,
                all_frame=16
                cos_attn=False,
                
            ):
            
            self.encoder = PretrainVisionTransformerEncoder(
                
            )

            self.decoder = PretrainVisionTransformerDecoder()

            self.encoder_to_decoder = nn.Linear(encoder_emb_dim, decoder_emb_dim, bias=False)

            self.mask_token = nn.Parameter(torch.ones(1, 1, decoder_emb_dim)) # learnable single mask token

            # we do sin-cos position embedding done in transformer
            self.pos_emb = get_sin_cos_table()

            trunk_normal_(self.mask_token, std = 0.02)

    pass

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
             nn.init.xavier_uniform_(m.weight)
        if isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
             
        pass
         
    def get_num_layers(self):
        return len(self.blocks)
         
         
    @torch.jit.ignore
    def no_weight_decay(self):

        return {"cls_token", "pos_embed", "mask_token" }
    
        
    def forward(self, x, mask, decoder_mask=None):
        
        decoder_vis = mask if decoder_mask is None else ~decoder_mask


        x_vis = self.encoder(x, mask)

        x_vis = self.encoder_to_decoder(x_vis)  #[B, N_vis, C_d]
        
        B, N_vis, C = x_vis.shape
        
        expand_pos_embed = self.pos_emb(B, -1, -1).type_as(x).to(
            x.device).clone().detach()
        
        pos_emb_vis = expand_pos_embed(~mask).reshape(B, -1, C)
        pos_emb_mask = expand_pos_embed(decoder_vis).reshape(B, -1, C)
        
        x_full = torch.cat([x_vis + pos_emb_vis, self.mask_token + pos_emb_mask], dim=1)
        x = self.decoder(x_full, pos_emb_mask.shape[1])

        return x

@register_model
def pretrained_videomae_small_patch16_224(pretrained=False):
    model = PretrainVisionTransformer