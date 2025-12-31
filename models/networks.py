import torch
import torch.nn as nn
from torch.nn import init
import torch.nn.functional as F
from torch.optim import lr_scheduler

import functools
from einops import rearrange

import models
from models.help_funcs import Transformer, TransformerDecoder, TwoLayerConv2d
from models.ESVT.rtdetrv2_decoder import MSDeformableAttention, TransformerDecoderLayer

from .losses import *
###############################################################################
# Helper Functions
###############################################################################

def get_scheduler(optimizer, args):
    if args.lr_policy == 'linear':
        def lambda_rule(epoch):
            lr_l = 1.0 - epoch / float(args.max_epochs + 1)
            return lr_l
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    elif args.lr_policy == 'step':
        step_size = args.max_epochs//3
        # args.lr_decay_iters
        scheduler = lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.1)
    else:
        return NotImplementedError('learning rate policy [%s] is not implemented', args.lr_policy)
    return scheduler


class Identity(nn.Module):
    def forward(self, x):
        return x


def get_norm_layer(norm_type='instance'):
    if norm_type == 'batch':
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    elif norm_type == 'instance':
        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    elif norm_type == 'none':
        norm_layer = lambda x: Identity()
    else:
        raise NotImplementedError('normalization layer [%s] is not found' % norm_type)
    return norm_layer


def init_weights(net, init_type='normal', init_gain=0.02):
    def init_func(m):  # define the initialization function
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm2d') != -1:  # BatchNorm Layer's weight is not a matrix; only normal distribution applies.
            init.normal_(m.weight.data, 1.0, init_gain)
            init.constant_(m.bias.data, 0.0)

    print('initialize network with %s' % init_type)
    net.apply(init_func)


def init_net(net, init_type='normal', init_gain=0.02, gpu_ids=[]):
    if len(gpu_ids) > 0:
        assert(torch.cuda.is_available())
        net.to(gpu_ids[0])
        if len(gpu_ids) > 1:
            net = torch.nn.DataParallel(net, gpu_ids)  # multi-GPUs
    init_weights(net, init_type, init_gain=init_gain)
    return net


def define_G(args, init_type='normal', init_gain=0.02, gpu_ids=[]):
    try:
        if args.net_G == 'base_resnet':
            net = ResNet(input_nc=3, output_nc=2, output_sigmoid=False)

        elif args.net_G == 'transformer_tdiae_cmii':
            spatial_size = args.spatial_size if hasattr(args, 'spatial_size') else (64, 64)
            net = BASE_Transformer_TDIAE_CMII(
                input_nc=3,
                output_nc=2,
                ngf=32,
                use_CMII='Yes',  # [Yes, No]
                spatial_size=spatial_size
            )

        else:
            raise NotImplementedError(f'Generator model [{args.net_G}] is not implemented')

        # Initialize network and configure device
        return init_net(net, init_type, init_gain, gpu_ids)

    except Exception as e:
        print(f'Error in define_G: {str(e)}')
        raise


# main Functions

class ResNet(torch.nn.Module):
    def __init__(self, input_nc, output_nc,
                 resnet_stages_num=5, backbone='resnet34',
                 output_sigmoid=False, if_upsample_2x=True):
        """
        In the constructor we instantiate two nn.Linear modules and assign them as
        member variables.
        """
        super(ResNet, self).__init__()
        expand = 1
        if backbone == 'resnet18':
            self.resnet = models.resnet18(pretrained=True,
                                          replace_stride_with_dilation=[False,True,True])
        elif backbone == 'resnet34':
            self.resnet = models.resnet34(pretrained=True,
                                          replace_stride_with_dilation=[False,True,True])
        elif backbone == 'resnet50':
            self.resnet = models.resnet50(pretrained=True,
                                          replace_stride_with_dilation=[False,True,True])
            expand = 4
        else:
            raise NotImplementedError
        self.relu = nn.ReLU()
        self.upsamplex2 = nn.Upsample(scale_factor=2)
        self.upsamplex4 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.upsamplex8 = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)

        self.classifier = TwoLayerConv2d(in_channels=32, out_channels=output_nc)

        self.resnet_stages_num = resnet_stages_num

        self.if_upsample_2x = if_upsample_2x
        if self.resnet_stages_num == 5:
            layers = 512 * expand
        elif self.resnet_stages_num == 4:
            layers = 256 * expand
        elif self.resnet_stages_num == 3:
            layers = 128 * expand
        else:
            raise NotImplementedError
        self.conv_pred = nn.Conv2d(layers, 32, kernel_size=3, padding=1)

        self.output_sigmoid = output_sigmoid
        self.sigmoid = nn.Sigmoid()

    def forward(self, x1, x2):
        x1 = self.forward_single(x1)
        x2 = self.forward_single(x2)
        x = torch.abs(x1 - x2)
        if not self.if_upsample_2x:
            x = self.upsamplex2(x)
        x = self.upsamplex4(x)
        x = self.classifier(x)

        if self.output_sigmoid:
            x = self.sigmoid(x)
        return x

    def forward_single(self, x):
        # resnet layers
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)

        x_4 = self.resnet.layer1(x) # 1/4, in=64, out=64

        x_8 = self.resnet.layer2(x_4) # 1/8, in=64, out=128

        if self.resnet_stages_num > 3:
            x_8 = self.resnet.layer3(x_8) # 1/8, in=128, out=256

        if self.resnet_stages_num == 5:
            x_8 = self.resnet.layer4(x_8) # 1/32, in=256, out=512

        elif self.resnet_stages_num > 5:
            raise NotImplementedError

        if self.if_upsample_2x:
            x = self.upsamplex2(x_8)
        else:
            x = x_8
        # output layers
        x = self.conv_pred(x)

        return x

class BASE_Transformer(ResNet):
    """
    Resnet of 8 downsampling + BIT + bitemporal feature Differencing + a small CNN
    """
    def __init__(self, input_nc, output_nc, with_pos, resnet_stages_num=5,
                 token_len=4, token_trans=True,
                 enc_depth=1, dec_depth=1,
                 dim_head=64, decoder_dim_head=64,
                 tokenizer=True, if_upsample_2x=True,
                 pool_mode='max', pool_size=2,
                 backbone='resnet34',
                 decoder_softmax=True, with_decoder_pos=None,
                 with_decoder=True):
        super(BASE_Transformer, self).__init__(input_nc, output_nc,backbone=backbone,
                                             resnet_stages_num=resnet_stages_num,
                                               if_upsample_2x=if_upsample_2x,
                                               )
        self.token_len = token_len
        self.conv_a = nn.Conv2d(32, self.token_len, kernel_size=1,
                                padding=0, bias=False)
        self.tokenizer = tokenizer
        if not self.tokenizer:
            #  if not use tokenzier，then downsample the feature map into a certain size
            self.pooling_size = pool_size
            self.pool_mode = pool_mode
            self.token_len = self.pooling_size * self.pooling_size

        self.token_trans = token_trans
        self.with_decoder = with_decoder
        dim = 32
        mlp_dim = 2*dim

        self.with_pos = with_pos
        if with_pos == 'learned':
            self.pos_embedding = nn.Parameter(torch.randn(1, self.token_len*2, 32))
        decoder_pos_size = 256 // 4
        self.with_decoder_pos = with_decoder_pos
        if self.with_decoder_pos == 'learned':
            self.pos_embedding_decoder =nn.Parameter(torch.randn(1, 32,
                                                                 decoder_pos_size,
                                                                 decoder_pos_size))
        self.enc_depth = enc_depth
        self.dec_depth = dec_depth
        self.dim_head = dim_head
        self.decoder_dim_head = decoder_dim_head
        self.transformer = Transformer(dim=dim, depth=self.enc_depth, heads=8,
                                       dim_head=self.dim_head,
                                       mlp_dim=mlp_dim, dropout=0)
        self.transformer_decoder = TransformerDecoder(dim=dim, depth=self.dec_depth,
                            heads=8, dim_head=self.decoder_dim_head, mlp_dim=mlp_dim, dropout=0,
                                                      softmax=decoder_softmax)

    def _forward_semantic_tokens(self, x):
        b, c, h, w = x.shape
        spatial_attention = self.conv_a(x)
        spatial_attention = spatial_attention.view([b, self.token_len, -1]).contiguous()
        spatial_attention = torch.softmax(spatial_attention, dim=-1)
        x = x.view([b, c, -1]).contiguous()
        tokens = torch.einsum('bln,bcn->blc', spatial_attention, x)

        return tokens

    def _forward_reshape_tokens(self, x):
        # b,c,h,w = x.shape
        if self.pool_mode == 'max':
            x = F.adaptive_max_pool2d(x, [self.pooling_size, self.pooling_size])
        elif self.pool_mode == 'ave':
            x = F.adaptive_avg_pool2d(x, [self.pooling_size, self.pooling_size])
        else:
            x = x
        tokens = rearrange(x, 'b c h w -> b (h w) c')
        return tokens

    def _forward_transformer(self, x):
        if self.with_pos:
            x += self.pos_embedding
        x = self.transformer(x)
        return x

    def _forward_transformer_decoder(self, x, m):
        b, c, h, w = x.shape
        if self.with_decoder_pos == 'fix':
            x = x + self.pos_embedding_decoder
        elif self.with_decoder_pos == 'learned':
            x = x + self.pos_embedding_decoder
        x = rearrange(x, 'b c h w -> b (h w) c')
        x = self.transformer_decoder(x, m)
        x = rearrange(x, 'b (h w) c -> b c h w', h=h)
        return x

    def _forward_simple_decoder(self, x, m):
        b, c, h, w = x.shape
        b, l, c = m.shape
        m = m.expand([h,w,b,l,c])
        m = rearrange(m, 'h w b l c -> l b c h w')
        m = m.sum(0)
        x = x + m
        return x

    def forward(self, x1, x2):
        # forward backbone resnet
        x1 = self.forward_single(x1)
        x2 = self.forward_single(x2)

        #  forward tokenzier
        if self.tokenizer:
            token1 = self._forward_semantic_tokens(x1)
            token2 = self._forward_semantic_tokens(x2)
        else:
            token1 = self._forward_reshape_tokens(x1)
            token2 = self._forward_reshape_tokens(x2)
        # forward transformer encoder
        if self.token_trans:
            self.tokens_ = torch.cat([token1, token2], dim=1)
            self.tokens = self._forward_transformer(self.tokens_)
            token1, token2 = self.tokens.chunk(2, dim=1)
        # forward transformer decoder
        if self.with_decoder:
            x1 = self._forward_transformer_decoder(x1, token1)
            x2 = self._forward_transformer_decoder(x2, token2)
        else:
            x1 = self._forward_simple_decoder(x1, token1)
            x2 = self._forward_simple_decoder(x2, token2)
        # feature differencing
        x = torch.abs(x1 - x2)
        if not self.if_upsample_2x:
            x = self.upsamplex2(x)
        x = self.upsamplex4(x)
        # forward small cnn
        x = self.classifier(x)
        if self.output_sigmoid:
            x = self.sigmoid(x)
        return x

class BASE_Transformer_TDIAE(BASE_Transformer):
    def __init__(self, input_nc=3, output_nc=2, ngf=32):
        # Parent class initialization (unchanged)
        super().__init__(
            input_nc=input_nc,
            output_nc=output_nc,
            with_pos='learned',
            resnet_stages_num=4,
            token_len=4,
            enc_depth=1,
            dec_depth=8,
            decoder_dim_head=4,
            backbone='resnet50',
            if_upsample_2x=True
        )

        # Token interaction module (input dimension is token channel dimension ngf)
        self.token_interaction = TokenInteraction(token_dim=ngf,
                                                  num_heads=4,
                                                  num_levels=1,  # No multi-scale for tokens, set to 1
                                                  num_points=4   # Dynamically sample 4 points
                                                  )
        self.use_token_interaction = True  # Enable token interaction

    def forward(self, x1, x2):
        # 1. Extract feature maps
        x1 = self.forward_single(x1)  # [B, C, H, W], e.g., [8, 32, 64, 64]
        x2 = self.forward_single(x2)

        # 2. Generate tokens
        if self.tokenizer:
            token1 = self._forward_semantic_tokens(x1)  # [B, 4, 32] (4 tokens, each 32-dimensional)
            token2 = self._forward_semantic_tokens(x2)
        else:
            token1 = self._forward_reshape_tokens(x1)
            token2 = self._forward_reshape_tokens(x2)

        # 3. Token-level interaction (core modification)
        if self.use_token_interaction and self.token_trans:
            # Enhance token1 with token2, then enhance token2 with the enhanced token1
            token1_enhanced = self.token_interaction(token2, token1)
            token2_enhanced = self.token_interaction(token1_enhanced, token2)
        else:
            token1_enhanced, token2_enhanced = token1, token2

        # 4. Transformer processing (unchanged)
        if self.token_trans:
            self.tokens_ = torch.cat([token1_enhanced, token2_enhanced], dim=1)
            self.tokens = self._forward_transformer(self.tokens_)
            token1_final, token2_final = self.tokens.chunk(2, dim=1)
        else:
            token1_final, token2_final = token1_enhanced, token2_enhanced

        # 5. Decoder restores feature maps
        if self.with_decoder:
            x1 = self._forward_transformer_decoder(x1, token1_final)
            x2 = self._forward_transformer_decoder(x2, token2_final)
        else:
            x1 = self._forward_simple_decoder(x1, token1_final)
            x2 = self._forward_simple_decoder(x2, token2_final)

        # 6. Calculate changes and output
        x = torch.abs(x1 - x2)
        if not self.if_upsample_2x:
            x = self.upsamplex2(x)
        x = self.upsamplex4(x)
        x = self.classifier(x)

        return x

class TokenInteraction(nn.Module):
    def __init__(self, token_dim, num_levels=1, num_points=4, num_heads=4, dropout=0.1):
        super().__init__()
        self.token_dim = token_dim
        self.num_levels = num_levels

        # Core attention mechanism
        self.cross_attn = MSDeformableAttention(
            embed_dim=token_dim,
            num_heads=num_heads,
            num_levels=num_levels,
            num_points=num_points,
            method='default'
        )

        self.self_attn = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=num_heads,
            batch_first=True
        )

        # Feature enhancement network
        self.feature_enhancer = nn.Sequential(
            nn.Linear(token_dim, token_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim * 2, token_dim),
            nn.LayerNorm(token_dim)
        )

        # Interaction weight
        self.cross_weight = nn.Parameter(torch.tensor(0.5))

        # Reference point generator
        self.ref_point_generator = nn.Sequential(
            nn.Linear(token_dim, token_dim // 4),
            nn.GELU(),
            nn.Linear(token_dim // 4, 2)
        )

        # Contrastive learning projection head (may be used only during training)
        self.projection_head = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim // 2)
        )

        # Normalization layers
        self.norm1 = nn.LayerNorm(token_dim)
        self.norm2 = nn.LayerNorm(token_dim)
        self.norm3 = nn.LayerNorm(token_dim)

    def forward(self, token_a, token_b, cmii_se_attention=None, return_projection=False):
        """
        Default returns only the processed token_b (tensor) to match other class interfaces
        When return_projection=True, returns tuple (token_b_final, projection) (for contrastive learning during training)
        """
        # Ensure inputs are tensors
        if isinstance(token_a, tuple):
            token_a = token_a[0]
        if isinstance(token_b, tuple):
            token_b = token_b[0]

        B, L, C = token_b.shape

        # Generate reference points
        token_b_mean = torch.mean(token_b, dim=1, keepdim=True)
        offsets = torch.tanh(self.ref_point_generator(token_b_mean)) * 0.3

        reference_points = []
        for scale in range(self.num_levels):
            scale_factor = 1.0 / (scale + 1)
            ref_point = torch.linspace(0, 1, L, device=token_b.device)
            ref_point = ref_point.unsqueeze(0).unsqueeze(-1).expand(B, L, 2)
            ref_point = ref_point * scale_factor + offsets * scale_factor
            reference_points.append(ref_point.unsqueeze(2))

        reference_points = torch.cat(reference_points, dim=2)

        # Generate value_spatial_shapes (matches num_levels)
        value_spatial_shapes = torch.tensor(
            [[1, L]] * self.num_levels,
            dtype=torch.long,
            device=token_b.device
        )

        # Cross attention interaction
        cross_attn_output = self.cross_attn(
            query=token_b,
            reference_points=reference_points,
            value=token_a,
            value_spatial_shapes=value_spatial_shapes,
            value_mask=None
        )

        # Residual and normalization
        token_b = self.norm1(token_b + cross_attn_output)

        # Self attention enhancement
        self_attn_output, _ = self.self_attn(token_b, token_b, token_b)

        token_b = self.norm2(token_b + self_attn_output)

        # Feature enhancement
        ffn_output = self.feature_enhancer(token_b)

        token_b_final = self.norm3(token_b + ffn_output)

        return token_b_final  # Default returns only tensor to match other class interfaces

class BASE_Transformer_TDIAE_CMII(BASE_Transformer):
    def __init__(self, input_nc=3, output_nc=2, ngf=32, use_CMII='Yes', spatial_size=None):
        # Parent class initialization
        super().__init__(
            input_nc=input_nc,
            output_nc=output_nc,
            with_pos='learned',
            resnet_stages_num=4,
            token_len=4,
            enc_depth=1,
            dec_depth=8,
            decoder_dim_head=4,
            backbone='resnet34',
            if_upsample_2x=True
        )

        # Token interaction module
        self.token_interaction = TokenInteraction(
            token_dim=ngf,
            num_heads=4,
            num_levels=1,
            num_points=4
        )
        self.use_token_interaction = True   #[True, False]

        # CMII module (Cross-Modal Information Interaction)
        self.use_CMII = use_CMII
        if spatial_size is None:
            spatial_size = (64, 64)
        self.cmii = CMII(
            input_ouput_channel=ngf,
            wh=spatial_size,
            use_CMII=use_CMII
        )
        # 3. Delayed fusion module
        # 3.1 Dynamic weight fusion
        self.fuse_weight = nn.Parameter(torch.tensor(0.5))  # Initial 50% each
        # 3.2 Feature enhancement after fusion
        self.fusion_enhancer = nn.Sequential(
            nn.Conv2d(ngf, ngf, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(ngf, ngf, kernel_size=3, padding=1)
        )

    def forward(self, x1, x2):
        # 1. Basic feature extraction (shared Backbone)
        x1_base = self.forward_single(x1)  # [B, 32, 64, 64]
        x2_base = self.forward_single(x2)  # [B, 32, 64, 64]

        # 2. CMII branch (spatial feature enhancement)
        if self.use_CMII == 'Yes':
            x1_cmii = self.cmii(auxiliary=x2_base, original=x1_base)
            x2_cmii = self.cmii(auxiliary=x1_base, original=x2_base)
        else:
            x1_cmii, x2_cmii = x1_base, x2_base

        # 3. TDIAE branch (semantic feature enhancement)
        # 3.1 Generate semantic tokens
        if self.tokenizer:
            token1 = self._forward_semantic_tokens(x1_base)  # [B, 4, 32]
            token2 = self._forward_semantic_tokens(x2_base)  # [B, 4, 32]
        else:
            token1 = self._forward_reshape_tokens(x1_base)
            token2 = self._forward_reshape_tokens(x2_base)

        # 3.2 Token interaction (TDIAE core)
        if self.use_token_interaction and self.token_trans:
            token1_enhanced = self.token_interaction(token2, token1)
            token2_enhanced = self.token_interaction(token1_enhanced, token2)
        else:
            token1_enhanced, token2_enhanced = token1, token2

        # 3.3 Transformer processing of tokens
        if self.token_trans:
            self.tokens_ = torch.cat([token1_enhanced, token2_enhanced], dim=1)
            self.tokens = self._forward_transformer(self.tokens_)  # Call parent class Transformer encoder
            token1_final, token2_final = self.tokens.chunk(2, dim=1)
        else:
            token1_final, token2_final = token1_enhanced, token2_enhanced

        # 3.4 Transformer decoder generates feature maps
        if self.with_decoder:
            x1_tdiae = self._forward_transformer_decoder(x1_base, token1_final)  # Call parent class decoder
            x2_tdiae = self._forward_transformer_decoder(x2_base, token2_final)
        else:
            x1_tdiae = self._forward_simple_decoder(x1_base, token1_final)
            x2_tdiae = self._forward_simple_decoder(x2_base, token2_final)

        # 4. Delayed fusion: fusion at feature map level
        fuse_weight = torch.sigmoid(self.fuse_weight)  # Constrain weight between 0-1
        x1_fused = x1_cmii * fuse_weight + x1_tdiae * (1 - fuse_weight)
        x2_fused = x2_cmii * fuse_weight + x2_tdiae * (1 - fuse_weight)

        # 5. Feature enhancement after fusion
        x1_fused = self.fusion_enhancer(x1_fused) + x1_fused  # Residual connection
        x2_fused = self.fusion_enhancer(x2_fused) + x2_fused

        # 6. Calculate change detection results
        x = torch.abs(x1_fused - x2_fused)
        if not self.if_upsample_2x:
            x = self.upsamplex2(x)
        x = self.upsamplex4(x)
        x = self.classifier(x)

        return x


# Auxiliary module definitions
class SELayer(nn.Module):
    def __init__(self, channel, reduction=5):
        super(SELayer, self).__init__()

        self.layer = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=channel, out_channels=channel // reduction, kernel_size=1, stride=1, padding=0,
                      bias=False),  # in_channels=input_channel, out_channels=30,kernel_size=3,stride=1,padding=1
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=channel // reduction, out_channels=channel, kernel_size=1, stride=1, padding=0,
                      bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # return x * y.expand_as(x)
        return self.layer(x)  # Returns 1 × channel × 1 × 1

class CMII(nn.Module):
    def __init__(self, input_ouput_channel, wh, use_CMII):

        super().__init__()
        self.wh = wh
        assert use_CMII in ['Yes', 'No']

        self.use_CMII = use_CMII
        if self.use_CMII == 'Yes':
            self.SE3 = SELayer(30)
            self.SE7 = SELayer(30)

            self.scale3 = nn.Sequential(
                nn.Conv2d(in_channels=input_ouput_channel, out_channels=30, kernel_size=1, stride=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels=30, out_channels=30, kernel_size=3, stride=1, padding=1),
            )

            self.scale5 = nn.Sequential(
                nn.Conv2d(in_channels=input_ouput_channel, out_channels=30, kernel_size=1, stride=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels=30, out_channels=30, kernel_size=5, stride=1, padding=2),
            )

            self.scale7 = nn.Sequential(
                nn.Conv2d(in_channels=input_ouput_channel, out_channels=30, kernel_size=1, stride=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels=30, out_channels=30, kernel_size=7, stride=1, padding=3),
            )

            self.net1 = nn.Sequential(
                nn.Conv2d(in_channels=60, out_channels=30, kernel_size=1, stride=1),
                nn.ReLU(inplace=True)
            )

            self.net2 = nn.Sequential(
                nn.Conv2d(in_channels=60, out_channels=30, kernel_size=1, stride=1),
                nn.ReLU(inplace=True)
            )

            self.net3 = nn.Sequential(
                nn.Conv2d(in_channels=30, out_channels=30, kernel_size=3, stride=1, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels=30, out_channels=input_ouput_channel, kernel_size=3, stride=1, padding=1),
            )

            self.net4 = nn.Sequential(
                nn.Conv2d(in_channels=input_ouput_channel, out_channels=30, kernel_size=1, stride=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels=30, out_channels=input_ouput_channel, kernel_size=1, stride=1),
            )

            self.down_up = Down_up(self.wh)

        else:
            self.net4 = nn.Sequential(
                nn.Conv2d(in_channels=input_ouput_channel, out_channels=30, kernel_size=1, stride=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels=30, out_channels=input_ouput_channel, kernel_size=1, stride=1),
            )

    def forward(self, auxiliary, original):
        if self.use_CMII == 'Yes':
            scale3_out = self.scale3(auxiliary)  # 30 channels
            scale5_out = self.scale5(auxiliary)  # 30 channels
            scale7_out = self.scale7(auxiliary)  # 30 channels
            assert (scale3_out.shape == scale5_out.shape)
            assert (scale5_out.shape == scale7_out.shape)

            concat35 = torch.cat((scale3_out, scale5_out), dim=1)  # 60 channels
            concat57 = torch.cat((scale5_out, scale7_out), dim=1)  # 60 channels
            assert (concat35.shape == concat57.shape)

            SE3_attention = self.SE3(scale3_out)  # 1 × 30 channels × 1 × 1
            SE7_attention = self.SE7(scale7_out)  # 1 × 30 channels × 1 × 1

            concat35_pro = self.net1(concat35)  # 30 channels
            concat57_pro = self.net2(concat57)  # 30 channels
            assert (concat35_pro.shape == concat57_pro.shape)

            concat35_pro_attention = concat35_pro * SE3_attention.expand_as(concat35_pro)  # 30 channels
            concat57_pro_attention = concat57_pro * SE7_attention.expand_as(concat57_pro)  # 30 channels

            assert (concat35_pro_attention.shape == concat57_pro_attention.shape)

            sum_out = torch.add(concat35_pro_attention, concat57_pro_attention)  # 30 channels

            sum_out_pro = self.net3(sum_out)  # input_ouput_channel channels

            sum_out_pro_interpolate = self.down_up(sum_out_pro)  # Make spatial size of sum_out_pro same as original_pro

            original_pro = self.net4(original)

            assert (sum_out_pro_interpolate.shape == original_pro.shape)

            final_out = torch.add(original_pro, sum_out_pro_interpolate)

        else:
            final_out = self.net4(original)

        return final_out


class Down_up(nn.Module):
    """Implement spatial upsampling and downsampling """

    def __init__(self, wh):
        super().__init__()

        self.w = wh[0]
        self.h = wh[1]

    def forward(self, x,):
        return F.interpolate(x, (self.w, self.h), mode='bilinear')