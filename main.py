import os
import argparse
import csv
import math
from functools import partial
import torch
import torch.nn as nn
from tqdm import tqdm
from model.IMGNet import IMGNet,IMGNet4VLM, build_optimizer_and_scheduler
from model.losses import gaussian_cdl_loss, uniform_cdl_loss
from util.data_util import load_i3d_video_features,load_internvideo_features,load_video_clip_sf_features, save_json, load_json, load_audio_features,fix_json
from util.data_gen import gen_or_load_dataset
from util.data_gen_iv2 import gen_or_load_dataset_iv2
from util.data_loader import get_train_loader, get_test_loader
from util.runner_utils import set_th_config, convert_length_to_mask, eval_test, filter_checkpoints, \
    get_last_checkpoint, grader
import numpy as np
import faulthandler
from IPython import embed
from torch.utils.tensorboard import SummaryWriter
from warm_up import ExpUp, counterfactual_delta
from util.training_monitor import choose_training_monitor, evaluation_due
from util.cf_config import configure_counterfactual, counterfactual_objective


faulthandler.enable()
parser = argparse.ArgumentParser()

parser.add_argument('--lamb', type=float, default=1, help='the lambda in loss function')
parser.add_argument('--w_cdl', type=float, default=0.0,
                    help='weight of Complementary Dissimilarity Loss (0 disables CDL)')
parser.add_argument('--cdl_type', choices=('uniform', 'gaussian'), default='uniform',
                    help='CDL target construction: uniform (default) or gaussian')
parser.add_argument('--gaussian_sigma', type=float, default=None,
                    help='fixed global Gaussian bandwidth; required when gaussian CDL is enabled')
parser.add_argument('--test_path', type=str, default=None, help='the path of the trained model when testing')
parser.add_argument("--save_predictions",type=str,default=None,help='the path to save predictions')
# Counterfactual search is opt-in: baseline configurations/checkpoints remain valid.
parser.add_argument('--enable_cf', action='store_true', help='enable joint multi-granularity counterfactual search')
parser.add_argument('--cf_mode', choices=('simple', 'learned', 'search'), default='simple',
                    help='simple: three hyperparameters, no evaluator; learned/search: historical checkpoints and experiments')
parser.add_argument('--cf_inference', choices=('auto', 'learned', 'search'), default='auto',
                    help='auto uses correction heads when available; search is legacy-only')
parser.add_argument('--cf_lamb', type=float, default=None,
                    help='simple mode unified CF loss weight (default 1.0)')
parser.add_argument('--cf_param_lamb', type=float, default=None,
                    help='legacy-only independent p supervision weight')

parser.add_argument('--cf_checkpoint_selection', choices=('test', 'val', 'auto', 'latest'), default='test',
                    help='CF checkpoint selection: test-best (historical default), val-best, auto (val if available else latest), or latest')
parser.add_argument('--cf_no_test_monitor', action='store_true',
                    help='never monitor test during CF training; overrides test-best with auto (val if available else latest)')
parser.add_argument('--cf_start_epoch', type=int, default=None, help='legacy start epoch; fixed to 10 in simple mode')
parser.add_argument('--cf_beta', type=float, default=0.9, help='epoch-wise exponential search-radius schedule')
parser.add_argument('--cf_delta_max', type=float, default=None, help='relative radius upper bound (simple: 0.3, legacy: 0.5)')
parser.add_argument('--cf_ramp_epochs', type=int, default=None, help='legacy plateau; simple mode grows asymptotically (0)')
parser.add_argument('--cf_chunk_size', type=int, default=3, help='candidates decoded per search chunk')
parser.add_argument('--cf_margin', type=float, default=None, help='legacy margin; fixed to 0 in simple mode')
parser.add_argument('--cf_l1', type=float, default=None, help='legacy L1 penalty; fixed to 0 in simple mode')
parser.add_argument('--cf_eval_lamb', type=float, default=None, help='legacy evaluator weight; no evaluator in simple mode')
parser.add_argument('--cf_refine_lamb', type=float, default=None, help='legacy independent extra localization CE weight')


# data parameters
parser.add_argument('--save_dir', type=str, default='datasets', help='path to save processed dataset')
parser.add_argument('--dataset_cache_suffix', type=str, default=None,
                    help='optional shared dataset cache key, independent of experiment suffix')
parser.add_argument('--task', type=str, default='charadesAM', help='target task, [charades|activitynet|charadesAM]')
# predict clips are cut by visual
parser.add_argument('--max_pos_len', type=int, default=128, help='maximal position sequence length allowed for Visual, 128 for c3d, 128*3 for VGG')
parser.add_argument('--max_pos_len_a', type=int, default=128*3, help='maximal position sequence length allowed for Audio, 128 for VGGish, 128*3 for PANN')
# model parameters
parser.add_argument("--word_size", type=int, default=None, help="number of words")
parser.add_argument("--char_size", type=int, default=None, help="number of characters")
parser.add_argument("--word_dim", type=int, default=300, help="word embedding dimension")
parser.add_argument("--video_feature_dim", type=int, default=2048, help="video feature input dimension, 1024 for c3d, 4096 for VGG")
parser.add_argument("--audio_feature_dim", type=int, default=128, help="audio feature input dimension, 128 for VGGish, 2048 for PANN")
parser.add_argument("--char_dim", type=int, default=50, help="character dimension, set to 100 for activitynet")
parser.add_argument("--dim", type=int, default=128, help="hidden size")
parser.add_argument("--num_heads", type=int, default=8, help="number of heads")
parser.add_argument("--drop_rate", type=float, default=0.2, help="dropout rate")
# training/evaluation parameters
parser.add_argument('--visual_features', type=str, default='i3d', help='For visual features [i3d|clip+sf|iv2]')

parser.add_argument("--gpu_idx", type=str, default="3", help="GPU index")
parser.add_argument("--seed", type=int, default=None, help="random seed set [None|number] ")
parser.add_argument("--mode", type=str, default="train", help="[train | test]")
parser.add_argument("--epochs", type=int, default=100, help="number of epochs")
parser.add_argument("--batch_size", type=int, default=16, help="batch size")
parser.add_argument("--num_train_steps", type=int, default=None, help="number of training steps")
parser.add_argument("--init_lr", type=float, default=0.0005, help="initial learning rate")
parser.add_argument("--clip_norm", type=float, default=1.0, help="gradient clip norm")
parser.add_argument("--warmup_proportion", type=float, default=0.0, help="warmup proportion")
parser.add_argument("--period", type=int, default=100, help="training loss print period")
parser.add_argument('--model_dir', type=str, default='ckpt', help='path to save trained model weights')
parser.add_argument('--model_name', type=str, default='IMG', help='model name')
parser.add_argument('--suffix', type=str, default=None, help='set to the last `_xxx` in ckpt repo to eval results')
parser.add_argument('--constractive', type=bool, default=False, help='consloss')
parser.add_argument('--cons_lamb', type=float, default=1, help='consloss')
parser.add_argument('--event_num', type=int, default=3, help='event num')
parser.add_argument('--warm_epoch', type=int, default=20, help='loc loss weight')
parser.add_argument('--layers', type=int, default=3, help='rnn layers')
parser.add_argument('--our_loss_th', type=float, default=0.2, help='thershold')
parser.add_argument('--tmp', type=float, default=3, help='temperture')
parser.add_argument('--ia_lamb', type=int, default=5, help='Important-Aware lamb')
parser.add_argument('--sa_lamb', type=float, default=0.5, help='saliency lamb')
parser.add_argument('--kl_lamb', type=float, default=10, help='KD lamb')
parser.add_argument('--slot_layers', type=int, default=3, help='slotAtt layers')
parser.add_argument('--max_n', type=int, default=2, help='saliency num')
configs = parser.parse_args()
def validate_cf_config(config):
    try:
        configure_counterfactual(config)
    except ValueError as exc:
        parser.error(str(exc))

# Test architecture comes from the checkpoint, not the current CLI defaults.
if configs.mode.lower() == 'train':
    validate_cf_config(configs)
if configs.enable_cf and configs.suffix is None:
    configs.suffix = 'cf'  # avoid writing into an unsuffixed baseline directory
if configs.w_cdl < 0.0:
    parser.error('--w_cdl must be non-negative')
if configs.cdl_type == 'gaussian' and configs.w_cdl > 0.0:
    if configs.gaussian_sigma is None:
        parser.error('--gaussian_sigma is required when --cdl_type gaussian and --w_cdl > 0')
    if not math.isfinite(configs.gaussian_sigma) or configs.gaussian_sigma <= 0.0:
        parser.error('--gaussian_sigma must be finite and greater than zero')

# One fixed bandwidth is shared across all videos, branches, and Start/End heads.
cdl_loss_fn = (
    uniform_cdl_loss
    if configs.cdl_type == 'uniform'
    else partial(gaussian_cdl_loss, bandwidth=configs.gaussian_sigma)
)

if configs.task == 'charades' or configs.task == 'charadesAM':
    # I3D visual features
    configs.tmp = 3
    configs.max_pos_len=128
    configs.our_loss_th = 0.2
    audio_features = load_audio_features(os.path.join('data', 'features', 'charades', "audio"), None, mode='PANN')
    if configs.visual_features=="i3d":
        configs.video_feature_dim = 1024
        visual_feature_path="data/features/charades/i3d_video"
        visual_features,audio_features = load_i3d_video_features(visual_feature_path, configs.max_pos_len,audio_features)
        new_json,old_json = fix_json(os.path.join('data', 'features', 'charades',"feature_shapes_i3d_v.json"),os.path.join('data', 'features', 'charades',"feature_shapes_a.json"))
    elif configs.visual_features=="iv2":
        configs.max_pos_len=64
        configs.video_feature_dim = 768
        configs.text_feature_dim = 4096
        visual_feature_path="data/features/charades/iv2_features"
        visual_features,audio_features,text_features = load_internvideo_features(visual_feature_path, configs.max_pos_len,audio_features)
        new_json,old_json = fix_json(os.path.join('data', 'features', 'charades',"feature_shapes_iv2_v.json"),os.path.join('data', 'features', 'charades',"feature_shapes_a.json"))
    elif configs.visual_features=="clip+sf":
        configs.video_feature_dim = 2816
        configs.text_feature_dim = 512
        visual_feature_path="data/features/charades/clip_features"
        visual_features,audio_features,text_features = load_video_clip_sf_features(visual_feature_path, configs.max_pos_len,audio_features)
        new_json,old_json = fix_json(os.path.join('data', 'features', 'charades',"feature_shapes_clip_v.json"),os.path.join('data', 'features', 'charades',"feature_shapes_a.json"))
        
        
    configs.max_pos_len_a = int(configs.max_pos_len*2)
    configs.audio_feature_dim = 2048


else:
    # C3D visual features
    configs.video_feature_dim = 1024
    configs.tmp = 2
    configs.our_loss_th=0.1
    audio_features = load_audio_features(os.path.join('data', 'features', configs.task, "audio/VGGish.pickle"), None ,mode='VGGish')
    if configs.visual_features=="i3d":
        configs.video_feature_dim = 1024
        visual_feature_path="data/features/activitynet/i3d_video"
        visual_features,audio_features = load_i3d_video_features(visual_feature_path, configs.max_pos_len,audio_features)
        new_json,old_json = fix_json(os.path.join('data', 'features', 'activitynet',"feature_shapes_i3d_v.json"),os.path.join('data', 'features', 'activitynet',"feature_shapes_a.json"))
    # elif configs.visual_features=="iv2":
    #     configs.video_feature_dim = 3200
    #     configs.text_feature_dim = 4096
    #     visual_feature_path="data/features/activitynet/iv2_features"
    #     visual_features,audio_features = load_internvideo_feature(visual_feature_path, configs.max_pos_len,audio_features)
    #     new_json,old_json = fix_json(os.path.join('data', 'features', 'activitynet',"feature_shapes_iv2_v.json"),os.path.join('data', 'features', 'charades',"feature_shapes_a.json"))
    ##no slowfast
    # elif configs.visual_features=="clip+sf":
    #     configs.video_feature_dim = 512
    #     visual_feature_path="data/features/charades/charades_clip_unimodal"
    #     visual_features,audio_features = load_video_clip_sf_features("/media/disk2/lja/charades_clip_features/charades_clip_unimodal", configs.max_pos_len,audio_features)
    #     new_json,old_json = fix_json(os.path.join('data', 'features', 'activitynet',"feature_shapes_clip_v.json"),os.path.join('data', 'features', 'charades',"feature_shapes_a.json")))
    # VGGish audio features
    configs.max_pos_len_a = int(128/1.8)
    configs.audio_feature_dim = 128
   



# create model dir
home_dir = os.path.join(configs.model_dir, '_'.join([configs.model_name, configs.task,configs.visual_features,
                                                     'v_'+str(configs.max_pos_len), 'a_'+str(configs.max_pos_len_a)]))
log_dir = "runs/" + home_dir
if configs.suffix is not None:
    home_dir = home_dir + '_' + configs.suffix
model_dir = os.path.join(home_dir, "model")
if configs.mode.lower() == 'test':
    if not os.path.exists(model_dir):
        raise ValueError('No pre-trained weights exist')
    pre_configs = load_json(os.path.join(model_dir, "configs.json"))
    # Pre-495dbdd checkpoints have evaluator only. 495dbdd learned checkpoints
    # retain both evaluator and corrector; simple checkpoints are explicit.
    pre_configs.setdefault('cf_mode', 'search')
    parser.set_defaults(**pre_configs)
    configs = parser.parse_args()
    validate_cf_config(configs)

set_th_config(configs.seed)

exp_up=ExpUp(num_loops=configs.warm_epoch)
p_up=ExpUp(num_loops=10)

# The ablation grid uses one identical preprocessed dataset, while checkpoint
# and TensorBoard suffixes stay distinct. Do not mutate the experiment config.
dataset_configs = argparse.Namespace(**vars(configs))
if configs.dataset_cache_suffix is not None:
    dataset_configs.suffix = configs.dataset_cache_suffix
if configs.visual_features=="iv2":
    dataset = gen_or_load_dataset_iv2(dataset_configs,new_json,old_json)
else:
    dataset = gen_or_load_dataset(dataset_configs,new_json,old_json)
if configs.enable_cf and configs.cf_mode == 'simple':
    # Cache creation may consume RNG; reset before loaders/model so the
    # first grid run and subsequent cache hits start with the same seed.
    set_th_config(configs.seed)
configs.char_size = dataset['n_chars']
configs.word_size = dataset['n_words']
if configs.visual_features == "i3d":
    text_features=None
train_loader = get_train_loader(dataset=dataset['train_set'], video_features=visual_features, audio_features=audio_features,text_features=text_features, configs=configs)
val_loader = None if dataset['val_set'] is None else get_test_loader(dataset=dataset['val_set'], video_features=visual_features, audio_features=audio_features,text_features=text_features, configs=configs)
test_loader = get_test_loader(dataset=dataset['test_set'], video_features=visual_features, audio_features=audio_features,text_features=text_features,configs=configs)
configs.num_train_steps = len(train_loader) * configs.epochs
num_train_batches = len(train_loader)
num_val_batches = 0 if val_loader is None else len(val_loader)
num_test_batches = len(test_loader)

# Device configuration
cuda_str = 'cuda' if configs.gpu_idx is None else 'cuda:{}'.format(configs.gpu_idx)
device = torch.device(cuda_str if torch.cuda.is_available() else 'cpu')

# Separate CF experiment logs as well as checkpoints.
tb_writer = SummaryWriter(log_dir=("runs/" + home_dir if configs.enable_cf else log_dir))

# train and test
if configs.mode.lower() == 'train':
    if configs.enable_cf and os.path.isdir(model_dir) and any(
            name.endswith('.t7') for name in os.listdir(model_dir)):
        raise ValueError('CF checkpoint directory is not empty; choose a new --suffix')
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    eval_period = max(1, num_train_batches // 2)
    save_json(vars(configs), os.path.join(model_dir, 'configs.json'), sort_keys=True, save_pretty=True)
    # build model
    if text_features==None:
        model = IMGNet(configs=configs, word_vectors=dataset['word_vector']).to(device)
    else:
        model = IMGNet4VLM(configs=configs, word_vectors=dataset['word_vector']).to(device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, configs=configs) # warm_up and weight_reduce are related to num_train_steps
    if configs.enable_cf:
        count = sum(p.numel() for p in model.cf_corrector.parameters() if p.requires_grad) if model.cf_corrector is not None else 0
        print('CF mode: %s | inference: %s | trainable correction-head parameters: %d' % (
            configs.cf_mode, configs.cf_inference, count), flush=True)
        if configs.cf_mode == 'simple':
            print('CF simple: delta_max=%g | beta=%g | lambda_cf=%g | no evaluator' % (
                configs.cf_delta_max, configs.cf_beta, configs.cf_lamb), flush=True)
    # start training
    best_r1i7 = -1.0
    # Restore historical test-best selection by default. Other policies are
    # explicit so that strict validation/latest-only experiments remain possible.
    monitor = choose_training_monitor(configs.enable_cf, val_loader, test_loader,
                                      configs.cf_no_test_monitor, configs.cf_checkpoint_selection)
    if configs.enable_cf:
        if monitor.select_by_metric:
            print('CF checkpoint selection: best %s R1@0.7 after CF activation.' % monitor.split, flush=True)
            if monitor.split == 'test':
                print('CF: test-selected checkpoints follow the historical protocol; test scores are not an independent held-out estimate.', flush=True)
        elif monitor.loader is None:
            print('CF checkpoint selection: latest active epoch; monitoring disabled.', flush=True)
        else:
            print('CF checkpoint selection: latest active epoch; monitor %s only.' % monitor.split, flush=True)
    loss_path = os.path.join(model_dir, 'train_losses.csv')
    loss_file = open(loss_path, 'w', encoding='utf-8', newline='')
    loss_columns = ['epoch', 'step', 'total_loss', 'av_loss', 'v_loss', 'a_loss', 'ia_loss',
                    'kl_loss', 'cdl_loss', 'saliency_loss', 'cf_evaluator_loss',
                    'cf_refine_loss', 'cf_oracle_gain', 'cf_change_rate',
                    'cf_parameter_loss', 'cf_parameter_mae', 'cf_applied_change_rate',
                    'cf_corrector_grad_norm', 'cf_loss', 'cf_weighted_loss', 'p_warm', 'cf_delta', 'cf_active']
    loss_writer = csv.DictWriter(loss_file, fieldnames=loss_columns)
    loss_writer.writeheader()
    loss_file.flush()
    print('Training losses: ' + loss_path, flush=True)
    print('TensorBoard: ' + tb_writer.log_dir, flush=True)
    eval_csv = open(os.path.join(model_dir, 'eval_metrics.csv'), 'w', encoding='utf-8', newline='')
    eval_writer = csv.DictWriter(eval_csv, fieldnames=['epoch', 'step', 'split', 'r1i3', 'r1i5', 'r1i7', 'miou',
                                                        'cf_active', 'cf_delta', 'checkpoint_saved', 'selection_policy'])
    eval_writer.writeheader()
    eval_csv.flush()
    score_writer = open(os.path.join(model_dir, "eval_results.txt"), mode="w", encoding="utf-8")
    score_writera = open(os.path.join(model_dir, "eval_resultsa.txt"), mode="w", encoding="utf-8")
    score_writerv = open(os.path.join(model_dir, "eval_resultsv.txt"), mode="w", encoding="utf-8")
    print('start training...', flush=True)
    global_step = 0


    for epoch in range(configs.epochs):
        model.train()
        sum_ga_loss=0
        sum_av_loss=0
        sum_a_loss=0
        sum_v_loss=0
        sum_kl_loss=0
        sum_cdl_loss=0
        sum_valid=0
        sum_total_loss = sum_saliency_loss = 0.0
        warm = exp_up.get_value(epoch)
        p_warm = p_up.get_value(epoch)
        cf_delta = (counterfactual_delta(epoch, configs.cf_start_epoch,
                                         configs.cf_beta, configs.cf_delta_max, configs.cf_ramp_epochs)
                    if configs.enable_cf else 0.0)
        cf_active = cf_delta > 0.0
        if cf_active:
            p_warm = 1.0
        model.set_cf_delta(cf_delta)
        sum_cf_eval = sum_cf_refine = sum_cf_gain = sum_cf_changed = 0.0
        sum_cf_param = sum_cf_mae = sum_cf_applied = sum_cf_grad_norm = 0.0
        sum_cf_loss = sum_cf_weighted_loss = 0.0
        if configs.enable_cf:
            tb_writer.add_scalar('cf/delta', cf_delta, epoch)
        for data in tqdm(train_loader, total=num_train_batches, desc='Epoch %3d / %3d' % (epoch + 1, configs.epochs)):
            # len(train_loader) batches
            global_step += 1
            
            
            _ , vfeats, vfeat_lens, afeats,tfeats, tfeat_lens,  word_ids, char_ids, s_labels, e_labels,h_labels,pos,neg = data
            # prepare features
            vfeats, vfeat_lens = vfeats.to(device), vfeat_lens.to(device)
            afeats= afeats.to(device)
            word_ids, char_ids = word_ids.to(device), char_ids.to(device)
            s_labels, e_labels,h_labels = s_labels.to(device), e_labels.to(device),h_labels.to(device)
            pos,neg=pos.to(device),neg.to(device)

            # generate mask
            query_mask = (torch.zeros_like(word_ids) != word_ids).float().to(device)
            video_mask = convert_length_to_mask(vfeat_lens).to(device)
            # compute logits
            cf_kwargs = (dict(cf_labels=(s_labels, e_labels), return_cf=True)
                         if cf_active else {})
            if tfeats is not None:
                tfeats, tfeat_lens = tfeats.to(device), tfeat_lens.to(device)
                text_mask = convert_length_to_mask(tfeat_lens).to(device)
                outputs = model(vfeats, video_mask, afeats, tfeats, text_mask, p_warm, **cf_kwargs)
            else:
                outputs = model(word_ids, char_ids, vfeats, video_mask, afeats, query_mask, p_warm, **cf_kwargs)
            cf_info = None
            if cf_active:
                outputs, cf_info = outputs
            (start_logits_av, end_logits_av, start_logits_v, end_logits_v,
             start_logits_a, end_logits_a, v_score, a_score, av_score, param_a) = outputs
            if cf_info is not None:
                # Keep original IMG and CDL/KD/saliency objectives on the factual
                # branch. The selected counterfactual has its own CE objective.
                start_logits_av, end_logits_av, av_score = cf_info['factual_av']

            loc_loss_av = model.compute_loss(start_logits_av, end_logits_av, s_labels, e_labels)
            loc_loss_v = model.compute_loss(start_logits_v, end_logits_v, s_labels, e_labels)
            loc_loss_a = model.compute_loss(start_logits_a, end_logits_a, s_labels, e_labels)


            vs_loss = model.compute_score_loss(v_score,pos,neg)
            as_loss = model.compute_score_loss(a_score,pos,neg)
            avs_loss = model.compute_score_loss(av_score,pos,neg)

            kl_loss1 = model.compute_distill_loss(start_logits_a, end_logits_a,start_logits_av, end_logits_av)
            kl_loss2 = model.compute_distill_loss(start_logits_v, end_logits_v,start_logits_av, end_logits_av)

            sum_kl_loss+=kl_loss1.mean().item()+kl_loss2.mean().item()



            sum_v_loss+=loc_loss_v.mean().item()
            sum_a_loss+=loc_loss_a.mean().item()
            sum_av_loss+=loc_loss_av.mean().item()

   
            ga_loss,labela,boola = model.compute_ga_loss(loc_loss_a.detach(),loc_loss_v.detach(),param_a,configs.our_loss_th,configs.tmp)

            valid=torch.sum(boola)

            sum_valid=sum_valid+labela.shape[0]-valid

            total_loss =  loc_loss_av.mean()+ loc_loss_v.mean() + torch.sum(boola*loc_loss_a)/(valid+1e-6) # location loss

            # CDL is applied to every valid temporal class (excluding the GT index).
            # The target construction is selected by --cdl_type. Padded positions
            # are excluded; Audio retains IMG's original importance-aware boola weighting.
            if configs.w_cdl > 0.0:
                cdl_loss_av = (
                    cdl_loss_fn(start_logits_av, s_labels, video_mask)
                    + cdl_loss_fn(end_logits_av, e_labels, video_mask)
                )
                cdl_loss_v = (
                    cdl_loss_fn(start_logits_v, s_labels, video_mask)
                    + cdl_loss_fn(end_logits_v, e_labels, video_mask)
                )
                cdl_loss_a = (
                    cdl_loss_fn(start_logits_a, s_labels, video_mask)
                    + cdl_loss_fn(end_logits_a, e_labels, video_mask)
                )
                cdl_loss = (
                    cdl_loss_av.mean()
                    + cdl_loss_v.mean()
                    + torch.sum(boola * cdl_loss_a) / (valid + 1e-6)
                )
                total_loss += configs.w_cdl * cdl_loss
                sum_cdl_loss += cdl_loss.detach().item()

            saliency_loss = torch.sum(boola*as_loss)+avs_loss.sum()+vs_loss.sum()
            total_loss += configs.sa_lamb * saliency_loss  # saliency loss
            sum_saliency_loss += saliency_loss.detach().item()
            total_loss += configs.kl_lamb * warm *(torch.sum(boola*kl_loss1)/(valid+1e-6)+kl_loss2.mean()) # kl loss
            total_loss += configs.ia_lamb * ga_loss             # Importantn-Aware Module loss 
            if cf_info is not None:
                cf_loss = cf_info['parameter_loss'] + cf_info['refine_loss']
                weighted_cf = counterfactual_objective(configs, cf_info)
                total_loss += weighted_cf
                sum_cf_loss += cf_loss.detach().item()
                sum_cf_weighted_loss += weighted_cf.detach().item()
                sum_cf_eval += cf_info['evaluator_loss'].detach().item()
                sum_cf_refine += cf_info['refine_loss'].detach().item()
                sum_cf_param += cf_info['parameter_loss'].detach().item()
                sum_cf_mae += cf_info['parameter_mae'].item()
                sum_cf_gain += cf_info['oracle_gain'].mean().item()
                # Keep the historical oracle acceptance rate, and separately
                # record the fraction actually changed by the learned heads.
                sum_cf_changed += cf_info['oracle_index'].ne(0).float().mean().item()
                sum_cf_applied += cf_info['changed'].float().mean().item()
            sum_total_loss += total_loss.detach().item()
            optimizer.zero_grad()
            total_loss.backward()
            if cf_active and model.cf_corrector is not None:
                # Pre-clipping gradient norm from the actual optimizer objective.
                grads = [p.grad.detach().float().norm() for p in model.cf_corrector.parameters()
                         if p.grad is not None]
                if grads:
                    sum_cf_grad_norm += torch.stack(grads).norm().item()
            sum_ga_loss=sum_ga_loss+ga_loss.item()
            
            nn.utils.clip_grad_norm_(model.parameters(), configs.clip_norm)
            optimizer.step()
            scheduler.step()
            
            epoch_finished = global_step % num_train_batches == 0
            if epoch_finished:
                # Log every epoch independently of whether an evaluation loader exists.
                n = num_train_batches
                losses = dict(
                    epoch=epoch + 1, step=global_step,
                    total_loss=sum_total_loss/n, av_loss=sum_av_loss/n,
                    v_loss=sum_v_loss/n, a_loss=sum_a_loss/n, ia_loss=sum_ga_loss/n,
                    kl_loss=sum_kl_loss/n, cdl_loss=sum_cdl_loss/n, saliency_loss=sum_saliency_loss/n,
                    cf_evaluator_loss=sum_cf_eval/n, cf_refine_loss=sum_cf_refine/n,
                    cf_oracle_gain=sum_cf_gain/n, cf_change_rate=sum_cf_changed/n,
                    cf_parameter_loss=sum_cf_param/n, cf_parameter_mae=sum_cf_mae/n,
                    cf_applied_change_rate=sum_cf_applied/n, cf_corrector_grad_norm=sum_cf_grad_norm/n,
                    cf_loss=sum_cf_loss/n, cf_weighted_loss=sum_cf_weighted_loss/n,
                    p_warm=p_warm, cf_delta=cf_delta, cf_active=int(cf_active))
                loss_writer.writerow(losses)
                loss_file.flush()
                fields = ('total_loss', 'av_loss', 'v_loss', 'a_loss', 'ia_loss',
                          'kl_loss', 'cdl_loss', 'saliency_loss')
                if configs.enable_cf:
                    fields += ('cf_loss', 'cf_weighted_loss', 'cf_evaluator_loss', 'cf_refine_loss', 'cf_parameter_loss',
                               'cf_parameter_mae', 'cf_corrector_grad_norm', 'cf_oracle_gain',
                               'cf_change_rate', 'cf_applied_change_rate', 'p_warm', 'cf_delta')
                print('\n[Train] Epoch %3d/%3d | Step %d | ' % (epoch + 1, configs.epochs, global_step)
                      + ' | '.join('%s: %.6f' % (key, losses[key]) for key in fields), flush=True)
                # Keep old TensorBoard tags for existing plots and add total/saliency.
                for tag, key in (('total loss', 'total_loss'), ('av loss', 'av_loss'),
                                 ('v loss', 'v_loss'), ('a loss', 'a_loss'),
                                 ('kl loss', 'kl_loss'), ('cdl loss', 'cdl_loss'),
                                 ('ga loss', 'ia_loss'), ('saliency loss', 'saliency_loss')):
                    tb_writer.add_scalar(tag, losses[key], epoch)
                if configs.enable_cf:
                    for tag, key in (('cf/loss', 'cf_loss'),
                                     ('cf/weighted_loss', 'cf_weighted_loss'),
                                     ('cf/evaluator_loss', 'cf_evaluator_loss'),
                                     ('cf/refine_loss', 'cf_refine_loss'),
                                     ('cf/oracle_gain', 'cf_oracle_gain'),
                                     ('cf/change_rate', 'cf_change_rate'),
                                     ('cf/parameter_loss', 'cf_parameter_loss'),
                                     ('cf/parameter_mae', 'cf_parameter_mae'),
                                     ('cf/applied_change_rate', 'cf_applied_change_rate'),
                                     ('cf/corrector_grad_norm', 'cf_corrector_grad_norm')):
                        tb_writer.add_scalar(tag, losses[key], epoch)
                tb_writer.flush()

            # Save latest CF checkpoint independent of the test-monitor score.
            # Save before monitoring, so even a failed test cannot lose this epoch.
            if monitor.save_latest(cf_active, epoch_finished):
                torch.save(model.state_dict(), os.path.join(model_dir, '{}_{}.t7'.format(
                    configs.model_name, global_step)))
                filter_checkpoints(model_dir, suffix='t7', max_to_keep=3)

            if evaluation_due(configs.enable_cf, global_step, num_train_batches, eval_period):
                if not epoch_finished:
                    eval_period += num_train_batches
                if monitor.loader is None:
                    continue
                model.eval()
                r1i3, r1i5, r1i7, mi, score_str,score_stra ,score_strv = eval_test(
                    model=model, data_loader=monitor.loader, device=device,
                    mode=monitor.split, epoch=epoch + 1, global_step=global_step, configs=configs)
                print('\n[%s] Epoch: %2d | Step: %5d | r1i3: %.2f | r1i5: %.2f | r1i7: %.2f | mIoU: %.2f' % (
                    monitor.split, epoch + 1, global_step, r1i3, r1i5, r1i7, mi), flush=True)
                # Preserve the original score format while identifying the split.
                for writer, score in ((score_writer, score_str), (score_writera, score_stra),
                                      (score_writerv, score_strv)):
                    writer.write(score + 'Evaluation split: ' + monitor.split + '\n')
                    writer.flush()
                for tag, value in (('R1@0.3', r1i3), ('R1@0.5', r1i5),
                                   ('R1@0.7', r1i7), ('mIoU', mi)):
                    tb_writer.add_scalar(monitor.split + '/' + tag, value, global_step)
                tb_writer.flush()
                best_saved = monitor.save_best(configs.enable_cf, cf_active, r1i7, best_r1i7)
                if best_saved:
                    best_r1i7 = r1i7
                    checkpoint_path = os.path.join(model_dir, '{}_{}.t7'.format(configs.model_name, global_step))
                    torch.save(model.state_dict(), checkpoint_path)
                    filter_checkpoints(model_dir, suffix='t7', max_to_keep=3)
                    print('[Best checkpoint] %s R1@0.7: %.2f | Epoch: %d | %s' % (
                        monitor.split, best_r1i7, epoch + 1, checkpoint_path), flush=True)
                eval_writer.writerow(dict(
                    epoch=epoch+1, step=global_step, split=monitor.split,
                    r1i3=r1i3, r1i5=r1i5, r1i7=r1i7, miou=mi,
                    cf_active=int(cf_active), cf_delta=cf_delta,
                    checkpoint_saved=int(best_saved or monitor.save_latest(cf_active, epoch_finished)),
                    selection_policy='best' if monitor.select_by_metric else 'latest'))
                eval_csv.flush()
                model.train()

    eval_csv.close()
    score_writer.close()
    score_writera.close()
    score_writerv.close()
    loss_file.close()
    tb_writer.close()
elif configs.mode.lower() == 'test':
    model_cls = IMGNet if text_features is None else IMGNet4VLM
    model = model_cls(configs=configs, word_vectors=dataset['word_vector']).to(device)
    filename=get_last_checkpoint(model_dir)
    model.load_state_dict(torch.load(filename,map_location=device),strict=True)
    model.eval()

    r1i3, r1i5, r1i7, mi, *_ = eval_test(model=model, data_loader=test_loader, device=device, mode='test',configs=configs)
    print("\n" + "\x1b[1;31m" + "Rank@1, IoU=0.3:\t{:.2f}".format(r1i3) + "\x1b[0m", flush=True)
    print("\x1b[1;31m" + "Rank@1, IoU=0.5:\t{:.2f}".format(r1i5) + "\x1b[0m", flush=True)
    print("\x1b[1;31m" + "Rank@1, IoU=0.7:\t{:.2f}".format(r1i7) + "\x1b[0m", flush=True)
    print("\x1b[1;31m" + "{}:\t{:.2f}".format("mean IoU".ljust(15), mi) + "\x1b[0m", flush=True)




