import torch
import torch.nn as nn
assert torch.cuda.is_available()

import numpy as np
import random
from collections import OrderedDict
import re
import time
from tqdm import tqdm
from util.logger import setup_logger


try:
    import cPickle as pickle
except ModuleNotFoundError:
    import pickle

from config_audio import get_config
from audio_classification.gtzan_config import *
from audio_models import get_audio_model

from audio_classification.audio_classification import get_dataset as get_audio_dataset
from audio_classification.audio_classification import TorchGTZANDataset



def forward_data(model, config, data, fill_batch=False, test_mode=False):
    features, out_target = get_data(data, config)
    if config.seq_len > 0:
        features = features[:, :config.seq_len, :]

    if fill_batch:
        # Append zero inputs for the last batch to avoid problems
        zero_inputs = config.batch_size - features.size(0)
        if zero_inputs > 0:
            pad_shape = (zero_inputs,) + tuple(features[0].shape)
            features = torch.cat([features, torch.zeros(pad_shape, device=features.device)], dim=0)
    motion_inputs = None

    out = model(features,motion_inputs)
    tr_loss = 0.0
    count_infinite_tr = 0
    for module in model.modules():
        if hasattr(module, "tr") and isinstance(module.tr, torch.Tensor):
            tr_loss += module.tr.sum()        
        # sum all the other attributes if they exist
        if hasattr(module, "count_infinite_tr"):
            count_infinite_tr += module.count_infinite_tr

    if fill_batch and zero_inputs > 0:
        out = out[:-zero_inputs]

    if test_mode and config.model in CONTINUAL_MODELS:
        out = out[:, :, -1]

    match config.dataset:
        case 'gtzan' | 'thumos':
            out = torch.squeeze(out, dim=-1)

    return out_target, out,tr_loss,count_infinite_tr


CONTINUAL_MODELS = ['base_continual', 'continual_nystrom', 'deepcot']
def get_dataset(split, config):
    match config.dataset:
        case 'gtzan':
            dataset=get_audio_dataset(split, config.data_seed)
            return get_audio_dataset(split, config.data_seed)
        case _:
            raise NotImplementedError
    return

def get_data_loaders(config):
    match config.dataset:
        case 'gtzan':
            g = torch.Generator()
            g.manual_seed(config.data_seed)
            train_dataset = get_dataset('train', config)
            train_loader = torch.utils.data.DataLoader(
                train_dataset,
                batch_size=config.batch_size,
                shuffle=True,
                # num_workers=config.batch_size,
                worker_init_fn=seed_worker,
                generator=g
            )

            test_dataset = get_dataset('test', config)
            test_loader = torch.utils.data.DataLoader(
                test_dataset,
                batch_size=config.batch_size,
                shuffle=False,
                # num_workers=config.batch_size'],
                worker_init_fn=seed_worker,
                generator=g
            )

            val_dataset = get_dataset('val', config)
            val_loader = torch.utils.data.DataLoader(
                val_dataset,
                batch_size=config.batch_size,
                shuffle=False,
                # num_workers=config.batch_size,
                worker_init_fn=seed_worker,
                generator=g
            )
        case _:
            raise NotImplementedError
    return train_loader, val_loader, test_loader

def get_model(config):
    match config.dataset:
        case 'gtzan':
            model = get_audio_model(config)
            model = model.to("cuda")
            return model
        case _:
            raise NotImplementedError

def get_optimizer(config, model):
    match config.dataset:
        case 'gtzan':
            return torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        case _:
            raise NotImplementedError
    return

def get_criterion(config):
    match config.dataset:
        case 'gtzan':
            return nn.CrossEntropyLoss()  # CrossEntropyLoss includes the softmax
        case _:
            raise NotImplementedError
    return

def get_lr_scheduler(config, optimizer):
    match config.dataset:
        case 'gtzan':
            return None
        case _:
            raise NotImplementedError
    return


criterion_huber = nn.HuberLoss()
criterion_MSE = nn.MSELoss()
criterion_MAE = nn.L1Loss()
def get_performance(config, preds, labels, performance=None):
    batch_performance = {}
    match config.dataset:
        case "gtzan":
            if preds.ndim > 2:
                preds = preds[:, :, -1]
            correct_count = torch.sum(torch.argmax(preds, dim=1) == torch.argmax(labels, dim=1))
            total_count = len(labels)

            batch_performance["accuracy"] = correct_count * 100 / total_count
        case _:
            raise NotImplementedError

    batch_performance["count"] = 1

    if performance is None:
        return batch_performance

    for key, value in batch_performance.items():
        performance[key] += value

    return performance

def normalize_performance(performance):
    if config.dataset == 'gtzan':
        for key, value in performance.items():
            if key == "count":
                continue
            performance[key] = value / performance["count"]
        del performance["count"]
    return performance

def evaluate(model, data_loader, config, test_mode=False):
    model.eval()

    performance = None
    with torch.no_grad():
        for i, data in enumerate(data_loader):

            out_target, out,tr,infinite_tr = forward_data(model, config, data, fill_batch=True, test_mode=test_mode)

            performance = get_performance(config, out, out_target, performance)
            torch.cuda.empty_cache()

    performance = normalize_performance(performance)
    return performance

def get_model_path(config, fixed_landmarks=False, freeze_weights=False, extension="pth", model_weights=True, log=False, folder=None):
    if folder is None:
        folder = config.log_folder if log else config.out_folder
    if config.model in ['base', 'base_continual', 'deepcot']:
        model_type = 'audio' if config.model == 'deepcot' and model_weights else config.model
        return '%s/lay_%d/seed_%d/Lambda_%.6f/%s_%d_%.6f_%s_%s_%s_%.2f.%s' % (
            folder,
            config.num_layers,
            config.model_seed,
            config.Lambda,
            model_type,
            config.epochs,
            config.lr,
            config.dr_mha,
            config.drop_mha,
            config.dr_mlp_mode,
            config.dropout_rate,
            extension
        )
    elif fixed_landmarks:
        fit_layer_epochs = str(config.fit_layer_epochs).replace('[', '-').replace(']', '-')
        return '%s/%s_%d_layers_%d_landmarks_%s_%d_seeds_%d_%d%s_%s.%s' % (
            folder,
            config.model,
            config.num_layers,
            config.num_landmarks,
            fit_layer_epochs,
            freeze_weights,
            config.model_seed,
            config.data_seed,
            '_' + config.feature if config.dataset=="thumos" else '',
            config.attention_act,
            extension
        )
    else:
        return '%s/%s_%d_layers_%d_landmarks_seeds_%d_%d%s_%s.%s' % (
            folder,
            config.model,
            config.num_layers,
            config.num_landmarks,
            config.model_seed,
            config.data_seed,
            '_' + config.feature if config.dataset=="thumos" else '',
            config.attention_act,
            extension,
        )

def load_state_dict_deepcot(model, weight_dict):
    """
    Loads the weights of a base_continual model into a DeepCoT model
    Args:
        model: DeepCoT model
        weight_dict: base_continual model weights

    Returns:
        Result from load_state_dict with the correct keys for the DeepCoT model
    """
    renamed_dict = OrderedDict()
    for key, value in weight_dict.items():
        key = key.replace('fn.norm1.', 'norm1.fn.')
        key = key.replace('fn.norm2.', 'norm2.fn.')
        key = key.replace('_ff_block.', '_ff_block.1.')
        key = key.replace('_ff_block.1.1.', '_ff_block.1.')

        # Protect allowed patterns by temporarily replacing them
        key = key.replace('fn.weight', 'PROTECTED_WEIGHT').replace('fn.bias', 'PROTECTED_BIAS')
        # Remove all remaining 'fn.' patterns
        key = re.sub(r'fn\.', '', key)
        # Restore protected patterns
        key = key.replace('PROTECTED_WEIGHT', 'fn.weight').replace('PROTECTED_BIAS', 'fn.bias')

        renamed_dict[key] = value

    return model.load_state_dict(renamed_dict)

def seed_worker(_):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def calculate_running_time(model, data_loader, config, iterations=100):
    total_time = 0.
    with torch.no_grad():
        print("Computing running time")
        for i, data in tqdm(enumerate(data_loader)):
            if i >= iterations:
                break

            features, _ = get_data(data, config)
            if features.size(0) < data_loader.batch_size:
                continue # Skip the last batch to avoid any problems

            torch.cuda.empty_cache()

            if config.model in ['base_continual', 'deepcot', 'continual_nystrom']:
                start_time = time.time()
                _ = model(features)
                end_time = time.time()
                total_time += end_time - start_time
            else:
                seq_len = features.size(2)
                for _ in range(seq_len):
                    features = torch.roll(features, shifts=-1, dims=(-1,))
                    start_time = time.time()
                    motion_features = None
                    _ = model(features,motion_features)
                    end_time = time.time()
                    total_time += end_time - start_time
        print("Running time computation completed")

    return total_time

def compute_test_accuracy(model, test_loader, config):
    if config.model in ['deepcot']:
        model.call_mode = "forward_steps"
    model.eval()
    test_performance = evaluate(model, test_loader, config, test_mode=True)
    running_time = calculate_running_time(model, test_loader, config)
    return test_performance, running_time

def get_data(data, config, cut_sequence=True):
    match config.dataset:
        case 'gtzan':
            features, labels = data
            #features = torch.permute(features, (0, 2, 1))
            features = features.to("cuda")
            labels = labels.to("cuda")
        case _:
            raise NotImplementedError

    labels = labels.to("cuda")

    if cut_sequence and config.seq_len > 0:
        features = features[:, :config.seq_len, :]
    return features, labels

def check_best_val_performance(val_performance, best_val_performance):
    match config.dataset:
        case 'gtzan':
            val_metric = val_performance['accuracy']
            improved = val_metric >= best_val_performance
            best_val_performance = val_metric
        case _:
            improved = True
    return best_val_performance, improved


def train_one_epoch(model, config, epoch_number, total_epochs, optimizer, criterion, train_loader, val_loader, best_val_performance, fixed_landmarks=False, freeze_weights=False, lr_scheduler=None,logger=None):
    running_loss = 0.0

    model.train()
    model.call_mode = "forward"

    train_performance = None
    total_tr_loss=0
    total_count_infinite_tr=0
    for i, data in enumerate(train_loader):
        optimizer.zero_grad()

        # load data
        out_target, out, tr_loss, count_infinite_tr = forward_data(model, config, data)
        loss = criterion(out, out_target)
        loss = loss + config.Lambda * (tr_loss / config.batch_size)
        loss.backward()
        optimizer.step()

        # update training metrics
        running_loss += loss.item()

        train_performance = get_performance(config, out, out_target, train_performance)
        total_tr_loss += tr_loss
        total_count_infinite_tr += int(count_infinite_tr)

    train_performance = normalize_performance(train_performance)
    model.eval()

    val_performance = evaluate(model, val_loader, config)

    if lr_scheduler:
        lr_scheduler.step()

    best_val_performance, improved = check_best_val_performance(val_performance, best_val_performance)
    
    if improved:
        model_path = get_model_path(config, fixed_landmarks=fixed_landmarks, freeze_weights=freeze_weights)
        os.makedirs(os.path.dirname(model_path), exist_ok=True)  # <- this ensures parent folders exist
        torch.save(model.state_dict(), model_path)


    print('Epoch: %d/%d; Loss: %.2e; ' % (epoch_number + 1, total_epochs, running_loss), end='')
    for key, value in train_performance.items():
        print('train_%s: %.2e; ' % (key, value), end='')
    for key, value in val_performance.items():
        print('val_%s: %.2e; ' % (key, value), end='')

    print('; saved' if improved else '')
    train_acc= float(train_performance.get("accuracy", 0.0))
    val_acc   = float(val_performance.get("accuracy", 0.0))

    if logger is not None:
        logger.log_epoch(
            epoch=epoch_number + 1,
            loss=running_loss ,
            tr_loss=total_tr_loss,
            count_inf=total_count_infinite_tr,
            train_acc=train_acc,
            val_acc=val_acc,
            lr=config.lr
        )

    return train_performance, val_performance, best_val_performance

def to_python(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().item() if obj.numel() == 1 else obj.detach().cpu().tolist()
    if isinstance(obj, dict):
        return {k: to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_python(v) for v in obj)
    return obj
def torch_train(config):
    print("\n\n\n" + str(config))

    assert config.model in ["base", "base_continual", "nystromformer", "continual_nystrom", "deepcot", "norm_base", "sda"]
    assert config.freeze_weights in ["both", "true", "false"]
    assert config.num_layers >= len(config.fit_layer_epochs)
    assert config.dataset in ["gtzan", "thumos"]

    train_loader, val_loader, test_loader = get_data_loaders(config)
    log_file = get_model_path(config, log=True, extension="txt", model_weights=False)
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logger = setup_logger(log_file, command=str(config))

    if config.model_seed:
        torch.manual_seed(config.model_seed)
        random.seed(config.model_seed)
        np.random.seed(config.model_seed)

    model = get_model(config)

    train_performance = torch.tensor(0.0)
    val_performance = torch.tensor(0.0)

    # optimizer and loss
    optimizer = get_optimizer(config, model)
    criterion = get_criterion(config)

    lr_scheduler = get_lr_scheduler(config, optimizer)

    total_epochs = config.epochs + sum(config.fit_layer_epochs)

    best_val_performance = 0.0

    # If we need to retrain the models, we have to adapt this part of the 'if'
    perform_train = config.force_train or not os.path.exists(get_model_path(config))

    if not perform_train or config.model=='deepcot':
        if config.model=='deepcot':
            load_state_dict_deepcot(model, torch.load(get_model_path(config), map_location="cuda"))
        else:
            model.load_state_dict(torch.load(get_model_path(config), map_location="cuda"))
    else:
        # training loop
        for epoch in range(config.epochs):
            train_performance, val_performance, best_val_performance = train_one_epoch(
                model, config, epoch, total_epochs, optimizer, criterion, train_loader, val_loader, best_val_performance, fixed_landmarks=False, lr_scheduler=lr_scheduler, logger=logger)

        if config.model not in ['base', 'base_continual', 'deepcot']:
            # Copy current state of the model
            torch.save(model.state_dict(), get_model_path(config, fixed_landmarks=False, extension="pth_temp"))

        # Reload best model for test
        if config.model == 'deepcot':
            load_state_dict_deepcot(model, torch.load(get_model_path(config), map_location="cuda"))
        else:
            model.load_state_dict(torch.load(get_model_path(config, fixed_landmarks=False), map_location="cuda"))
    print(test_loader)
    if test_loader:
        print("Computing test performance")
        test_performance, test_time = compute_test_accuracy(model, test_loader, config)
    else:
        test_performance, test_time = compute_test_accuracy(model, val_loader, config)

    # flops, valley_mem_cost, peak_mem_cost = get_transformer_costs(model, config)
    print('Train performance: ',train_performance)
    print('Val performance: ',val_performance)
    print('Test performance: ',test_performance)
    test_acc = float(test_performance.get("accuracy", 0.0))

    test_acc = float(test_performance.get("accuracy", 0.0))

    if logger is not None:
        logger.log_epoch(
            epoch=config.epochs+1,   # or config.epochs
            loss=0.0,
            tr_loss=0.0,
            count_inf=0,
            train_acc=float(train_performance.get("accuracy", 0.0)),
            val_acc=float(val_performance.get("accuracy", 0.0)),
            test_acc=test_acc
        )
    output_content = {
        "config": config,
        "freeze_weights": None,
        "train_performance": to_python(train_performance),
        "val_performance": to_python(val_performance),
        "test_performance": to_python(test_performance),
        "test_time": test_time,
    }
    dump_file_path = get_model_path(config, log=True, extension="pkl", model_weights=False)
    os.makedirs(config.log_folder, exist_ok=True)
    with open(dump_file_path, 'wb') as f:
        pickle.dump(output_content, f)


    return model, test_performance

if __name__ == "__main__":
    os.makedirs(VGGISH_FOLDER, exist_ok=True)
    os.makedirs(GTZAN_CACHE_FOLDER, exist_ok=True)

    config = get_config()

    torch_train(config)
