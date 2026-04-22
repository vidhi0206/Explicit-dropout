import warnings

import torch
import torch.nn as nn
from collections import OrderedDict
import transformer_models



def get_audio_model(config):
    match config.dataset:
        case 'gtzan':
            seq_len = 128 if config.seq_len <= 0 else config.seq_len
            input_dim = 128
            out_dim = 10
            embed_dim = 192
        case _:
            raise NotImplementedError

    match config.model:
        case "base":
            model = transformer_models.VisionTransformer_v3(
                args=config,
                img_dim=config.enc_layers,  # VisionTransformer_v3
                patch_dim=config.patch_dim,
                out_dim=out_dim,
                embedding_dim=config.embedding_dim,
                num_heads=config.num_heads,
                num_layers=config.num_layers,
                hidden_dim=config.hidden_dim,
                dropout_rate=config.dropout_rate,
                attn_dropout_rate=config.attn_dropout_rate,
                num_channels=input_dim,
                positional_encoding_type=config.positional_encoding_type,
                with_camera=True,
                with_motion=False,
                drop_mha=config.drop_mha,
                dr_mha=config.dr_mha,
                dr_mlp_mode=config.dr_mlp_mode,
            )
    return model