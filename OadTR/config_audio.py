import argparse
import ast
import os

def get_args_parser():
    parser = argparse.ArgumentParser("DeepCoT transformers training config", add_help=False)

    parser.add_argument("--force_train", action="store_true", help="Ignore existing checkpoint(s) and train anyway")
    parser.add_argument("--lr", default=1e-5, type=float, help="learning rate")

    parser.add_argument("--num_layers", default=2, type=int)
    parser.add_argument(
        "--enc_layers", default=120, type=int, help="Number of enc_layers"
    )
    parser.add_argument("--patch_dim", default=1, type=int, help="input feature dims")
    parser.add_argument(
        "--positional_encoding_type",
        default="learned",
        type=str,
        help="fixed or learned",
    )  # learned  fixed
    parser.add_argument(
        "--attn_dropout_rate", default=0.2, type=float, help="attn dropout"
    )
    parser.add_argument(
        "--dropout_rate", default=0.2, type=float, help="Dropout applied "
    )
    parser.add_argument(
        "--hidden_dim",
        default=1024,
        type=int,  # 512 1024
        help="Size of the embeddings",
    )
    parser.add_argument(
        "--embedding_dim", default=1024, type=int, help="input feature dims"  # 1024
    )
    parser.add_argument(
        "--decoder_embedding_dim",
        default=1024,
        type=int,  # 1024
        help="decoder_embedding_dim",
    )
    parser.add_argument("--num_heads", default=8, type=int, help="input feature dims")
    parser.add_argument("--model", default='base', type=str,
                        help='[base, base_continual, nystromformer, continual_nystrom, deepcot]')

    # Nyströmformer args: Unused
    parser.add_argument("--num_landmarks", default=10, type=int, help="number of landmarks used for the nyström-based transformers")
    parser.add_argument("--fit_layer_epochs", default=[], type=ast.literal_eval,
                        help="Number of epochs used to fine-tune the model after the landmarks in one layer are frozen. Provide a list with the number of epochs for every layer")
    parser.add_argument("--freeze_weights", default="both", type=str,
                        help='[both, true, false].'
                             'If `true`, the model will freeze the weights after the --epochs are performed.'
                             'If `false`, the model will not freeze the weights and will use have continual landmarks'
                             'both tries both configurations')

    parser.add_argument("--dataset", default='gtzan', type=str,
                        help='[gtzan]')

    parser.add_argument("--data_seed", default=0, type=int, help="seed used to perform the dataset split into train/val/test. Only used if dataset==gtzan")
    parser.add_argument("--model_seed", default=0, type=int, help="seed used to initialize the model weights")

    parser.add_argument("--feature", default="anet", type=str, help="feature type. Only used if dataset==thumos. Options: [anet, kin]")

    parser.add_argument("--seq_len", default=-1, type=int, help="number of tokens fed to the transformer model. It cannot be bigger than the sequence length")

    parser.add_argument("--attention_act", default='softmax', type=str, help="Activation type used in transformer layers. Options: [softmax, gaussian]")
    parser.add_argument("--drop_mha", default="drop_out", type=str, help="[drop_attn, drop_k, drop_q, drop_v, drop_k&q, drop_kq, drop_out, drop_none]")
    """
    drop_attn = drop attention, dropout before multiplying with V but after softmax
    drop_k = dropout on key (dropkey)
    drop_q = dropout on query
    drop_v = dropout on value
    drop_k&q = dropout on key and query
    dropkey = dropout on product of key and query (right before softmax)
    drop_out = standard dropout after multiplying with V
    drop_none = no dropout 
    no dropout will be applied when dropout rate is 0.0 or none of the above options is selected
    """
    parser.add_argument(
        "--dr_mha", default="Q", type=str, help="[Q,K,V,none,capq,capk,capv(dropout regularizer from paper Dropout: Explicit Forms and Capacity Control)]"
    )
    parser.add_argument(
        "--dr_mlp_mode", default=2, type=int, help="[0,1,2,3]"
    )
    parser.add_argument('--Lambda', type=float, default=0.01, help='lambda for trace regularization term') 
    parser.add_argument('--Gamma', type=float, default=0.01, help='gamma for trace regularization term')

    return parser

def set_dataset_config(config):
    match config.dataset:
        case 'gtzan':
            config.batch_size = 32
            config.weight_decay = 1e-4
            config.epochs = 50

            if config.seq_len < 0:
                config.seq_len = 120
            config.num_points_nystrom = -1

            config.out_folder = 'audio_classification/saved_models'
            config.log_folder = 'audio_classification/raw_results'
        
    return config

def get_config():
    parser = argparse.ArgumentParser(
        "Audio classification python program", parents=[get_args_parser()]
    )
    config = parser.parse_args()

    config = set_dataset_config(config)
    os.makedirs(config.out_folder, exist_ok=True)
    os.makedirs(config.log_folder, exist_ok=True)

    return config