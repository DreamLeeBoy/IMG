import os
import argparse
import math
from functools import partial
import torch
import torch.nn as nn
from tqdm import tqdm
from model.IMGNet import IMGNet,IMGNet4VLM, build_optimizer_and_scheduler
from model.losses import gaussian_cdl_loss, uniform_cdl_loss
from model.dmil import DMILSelector, compute_dmil_loss
from model.daas import DAASSelector, compute_daas_loss
from model.audio_reselect import (AudioReselector, compute_reselection_loss,
                                  exploration_loss, collect_train_snapshot)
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
from warm_up import ExpUp


faulthandler.enable()
parser = argparse.ArgumentParser()

parser.add_argument('--lamb', type=float, default=1, help='the lambda in loss function')
parser.add_argument('--w_cdl', type=float, default=0.0,
                    help='weight of Complementary Dissimilarity Loss (0 disables CDL)')
parser.add_argument('--cdl_type', choices=('uniform', 'gaussian'), default='uniform',
                    help='CDL target construction: uniform (default) or gaussian')
parser.add_argument('--gaussian_sigma', type=float, default=None,
                    help='fixed global Gaussian bandwidth; required when gaussian CDL is enabled')
# DSS-inspired, training-only modality importance calibration; default OFF.
parser.add_argument('--dmil_mda', action='store_true',
                    help='enable marginal distribution adjustment for audio importance pseudo-labels')
parser.add_argument('--dmil_alpha', type=float, default=0.5,
                    help='MDA strength in [0,1]; 1 is full DSS-style correction')
parser.add_argument('--dmil_momentum', type=float, default=0.99,
                    help='EMA of raw visual/audio reliability probabilities')
parser.add_argument('--dmil_warmup_epochs', type=int, default=5,
                    help='epochs to collect statistics before MDA/CCS affect training')
parser.add_argument('--dmil_ccs', action='store_true',
                    help='enable CCS-inspired protection of improving but suppressed audio samples')
parser.add_argument('--dmil_ccs_significance', type=float, default=0.1,
                    help='one-sided Mann-Kendall test significance level')
parser.add_argument('--dmil_ccs_min_history', type=int, default=5,
                    help='minimum previous epoch observations for a CCS decision')
parser.add_argument('--dmil_ccs_window', type=int, default=10,
                    help='number of previous epochs to test; 0 uses all history')
# Difficulty-aware audio selection, independent of the DMIL ablation.
parser.add_argument('--daas', action='store_true',
                    help='enable previous-epoch difficulty-conditioned audio selection')
parser.add_argument('--daas_groups', type=int, default=4,
                    help='number of visual difficulty quantile groups')
parser.add_argument('--daas_alpha', type=float, default=0.5,
                    help='fraction of the group-specific median loss-gap correction')
parser.add_argument('--daas_max_shift', type=float, default=1.0,
                    help='maximum absolute shift of the audio-minus-visual CE threshold')
parser.add_argument('--daas_warmup_epochs', type=int, default=5,
                    help='epochs of original IMG gating before DAAS calibration')
parser.add_argument('--daas_min_group_size', type=int, default=32,
                    help='minimum previous-epoch group size for nonzero correction')
# Independent mean-loss / NCAL-inspired experiments; both default OFF.
parser.add_argument('--loss_calibration', action='store_true',
                    help='enable previous-epoch and current-batch loss calibration')
parser.add_argument('--loss_calibration_lambda', type=float, default=0.25)
parser.add_argument('--loss_calibration_alpha', type=float, default=0.5)
parser.add_argument('--loss_calibration_max_shift', type=float, default=1.0)
parser.add_argument('--loss_calibration_warmup_epochs', type=int, default=5)
parser.add_argument('--nc_reselect', action='store_true',
                    help='enable late geometry/interval-fluctuation audio exploration')
parser.add_argument('--nc_probe_start', type=int, default=20,
                    help='first completed epoch for a frozen TRAIN snapshot (1-based)')
parser.add_argument('--nc_probe_every', type=int, default=5)
parser.add_argument('--nc_explore_start', type=int, default=40,
                    help='earliest completed epoch that can schedule exploration for the next epoch')
parser.add_argument('--nc_history', type=int, default=4)
parser.add_argument('--nc_stability_window', type=int, default=3)
parser.add_argument('--nc_stability_tol', type=float, default=0.2)
parser.add_argument('--nc_min_separation', type=float, default=0.05)
parser.add_argument('--nc_min_reference', type=int, default=32)
parser.add_argument('--nc_probe_fraction', type=float, default=0.05,
                    help='maximum fraction of currently rejected samples scheduled per snapshot')
parser.add_argument('--nc_rotation_fraction', type=float, default=0.2,
                    help='fraction of the exploration budget reserved for longest-waiting samples')
parser.add_argument('--nc_explore_weight', type=float, default=0.1,
                    help='weight of extra audio CE mean over the entire batch')
parser.add_argument('--test_path', type=str, default=None, help='the path of the trained model when testing')
parser.add_argument("--save_predictions",type=str,default=None,help='the path to save predictions')

# data parameters
parser.add_argument('--save_dir', type=str, default='datasets', help='path to save processed dataset')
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
if configs.w_cdl < 0.0:
    parser.error('--w_cdl must be non-negative')
if configs.cdl_type == 'gaussian' and configs.w_cdl > 0.0:
    if configs.gaussian_sigma is None:
        parser.error('--gaussian_sigma is required when --cdl_type gaussian and --w_cdl > 0')
    if not math.isfinite(configs.gaussian_sigma) or configs.gaussian_sigma <= 0.0:
        parser.error('--gaussian_sigma must be finite and greater than zero')

if not math.isfinite(configs.dmil_alpha) or not 0.0 <= configs.dmil_alpha <= 1.0:
    parser.error('--dmil_alpha must be in [0, 1]')
if not math.isfinite(configs.dmil_momentum) or not 0.0 <= configs.dmil_momentum < 1.0:
    parser.error('--dmil_momentum must be in [0, 1)')
if configs.dmil_warmup_epochs < 0:
    parser.error('--dmil_warmup_epochs must be non-negative')
if not 0.0 < configs.dmil_ccs_significance < 0.5:
    parser.error('--dmil_ccs_significance must be in (0, 0.5)')
if configs.dmil_ccs_min_history < 3:
    parser.error('--dmil_ccs_min_history must be at least 3')
if configs.dmil_ccs_window < 0 or (configs.dmil_ccs_window and
                                 configs.dmil_ccs_window < configs.dmil_ccs_min_history):
    parser.error('--dmil_ccs_window must be 0 or >= --dmil_ccs_min_history')

if configs.daas and (configs.dmil_mda or configs.dmil_ccs):
    parser.error('--daas cannot be combined with --dmil_mda or --dmil_ccs')
if configs.daas_groups < 2 or configs.daas_min_group_size < 1 or configs.daas_warmup_epochs < 0:
    parser.error('DAAS requires groups >= 2, min_group_size >= 1 and warmup_epochs >= 0')
if not math.isfinite(configs.daas_alpha) or not 0.0 <= configs.daas_alpha <= 1.0:
    parser.error('--daas_alpha must be in [0, 1]')
if not math.isfinite(configs.daas_max_shift) or configs.daas_max_shift < 0.0:
    parser.error('--daas_max_shift must be finite and non-negative')

if (configs.loss_calibration or configs.nc_reselect) and (
        configs.daas or configs.dmil_mda or configs.dmil_ccs):
    parser.error('loss_calibration/nc_reselect are independent of DAAS, MDA and CCS')
if (not math.isfinite(configs.loss_calibration_lambda) or
        not 0 <= configs.loss_calibration_lambda <= 1 or
        not math.isfinite(configs.loss_calibration_alpha) or
        not 0 <= configs.loss_calibration_alpha <= 1 or
        not math.isfinite(configs.loss_calibration_max_shift) or
        configs.loss_calibration_max_shift < 0 or configs.loss_calibration_warmup_epochs < 0):
    parser.error('invalid loss calibration settings')
if (configs.nc_probe_start < 1 or configs.nc_probe_every < 1 or
        configs.nc_explore_start < configs.nc_probe_start or configs.nc_history < 2 or
        configs.nc_stability_window < 2 or configs.nc_min_reference < 2 or
        not math.isfinite(configs.nc_stability_tol) or configs.nc_stability_tol < 0 or
        not math.isfinite(configs.nc_min_separation) or not 0 <= configs.nc_min_separation <= 2 or
        not math.isfinite(configs.nc_probe_fraction) or not 0 < configs.nc_probe_fraction <= 1 or
        not math.isfinite(configs.nc_rotation_fraction) or not 0 <= configs.nc_rotation_fraction <= 1 or
        not math.isfinite(configs.nc_explore_weight) or not 0 < configs.nc_explore_weight <= 1):
    parser.error('invalid geometry/late exploration settings')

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
   



set_th_config(configs.seed)

exp_up=ExpUp(num_loops=configs.warm_epoch)
p_up=ExpUp(num_loops=10)

if configs.visual_features=="iv2":
    dataset = gen_or_load_dataset_iv2(configs,new_json,old_json)
else:
    dataset = gen_or_load_dataset(configs,new_json,old_json)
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

# create model dir
home_dir = os.path.join(configs.model_dir, '_'.join([configs.model_name, configs.task,configs.visual_features,
                                                     'v_'+str(configs.max_pos_len), 'a_'+str(configs.max_pos_len_a)]))
tb_writer=SummaryWriter(log_dir="runs/"+home_dir)
if configs.suffix is not None:
    home_dir = home_dir + '_' + configs.suffix
model_dir = os.path.join(home_dir, "model")


# train and test
if configs.mode.lower() == 'train':
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    eval_period = num_train_batches // 2
    save_json(vars(configs), os.path.join(model_dir, 'configs.json'), sort_keys=True, save_pretty=True)
    # build model
    if text_features==None:
        model = IMGNet(configs=configs, word_vectors=dataset['word_vector']).to(device)
    else:
        model = IMGNet4VLM(configs=configs, word_vectors=dataset['word_vector']).to(device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, configs=configs) # warm_up and weight_reduce are related to num_train_steps
    # DMIL is training-only: its state never enters model.state_dict().
    # With both switches off (or MDA alpha=0 and CCS off), call the exact
    # original IMG loss, preserving the baseline and old checkpoints.
    dmil = None
    if (configs.dmil_mda and configs.dmil_alpha > 0.0) or configs.dmil_ccs:
        dmil = DMILSelector(
            epochs=configs.epochs,
            alpha=configs.dmil_alpha if configs.dmil_mda else 0.0,
            momentum=configs.dmil_momentum,
            warmup_epochs=configs.dmil_warmup_epochs,
            ccs=configs.dmil_ccs,
            sample_ids=([r['sample_id'] for r in dataset['train_set']]
                        if configs.dmil_ccs else None),
            ccs_significance=configs.dmil_ccs_significance,
            ccs_min_history=configs.dmil_ccs_min_history,
            ccs_window=configs.dmil_ccs_window)
        print('DMIL: MDA=%s alpha=%.3f CCS=%s warmup_epochs=%d' %
              (configs.dmil_mda, dmil.alpha, configs.dmil_ccs,
               configs.dmil_warmup_epochs), flush=True)
    daas = None
    if configs.daas:
        daas = DAASSelector(
            groups=configs.daas_groups, alpha=configs.daas_alpha,
            max_shift=configs.daas_max_shift, warmup_epochs=configs.daas_warmup_epochs,
            min_group_size=configs.daas_min_group_size)
        print('DAAS: groups=%d alpha=%.3f max_shift=%.3f warmup_epochs=%d min_group_size=%d' %
              (daas.groups, daas.alpha, daas.max_shift, daas.warmup_epochs,
               daas.min_group_size), flush=True)
    reselector, nc_train_loader = None, None
    if configs.loss_calibration or configs.nc_reselect:
        reselector = AudioReselector(
            [r['sample_id'] for r in dataset['train_set']],
            calibration=configs.loss_calibration, explore=configs.nc_reselect,
            mix=configs.loss_calibration_lambda, alpha=configs.loss_calibration_alpha,
            max_shift=configs.loss_calibration_max_shift,
            warmup_epochs=configs.loss_calibration_warmup_epochs,
            probe_start=configs.nc_probe_start, probe_every=configs.nc_probe_every,
            explore_start=configs.nc_explore_start, history=configs.nc_history,
            stability_window=configs.nc_stability_window,
            stability_tol=configs.nc_stability_tol, min_separation=configs.nc_min_separation,
            min_reference=configs.nc_min_reference, fraction=configs.nc_probe_fraction,
            rotation_fraction=configs.nc_rotation_fraction)
        if configs.nc_reselect:
            # Deliberately evaluate the original TRAIN split only, in stable order.
            nc_train_loader = get_test_loader(
                dataset=dataset['train_set'], video_features=visual_features,
                audio_features=audio_features, text_features=text_features, configs=configs)
        print('Audio reselection: calibration=%s nc_reselect=%s lambda=%.3f alpha=%.3f '
              'max_shift=%.3f warmup=%d probe_start=%d every=%d explore_start=%d '
              'history=%d stability_window=%d fraction=%.3f rotation=%.3f explore_weight=%.3f' %
              (configs.loss_calibration, configs.nc_reselect, reselector.mix, reselector.alpha,
               reselector.max_shift, reselector.warmup_epochs, reselector.probe_start,
               reselector.probe_every, reselector.explore_start, configs.nc_history,
               reselector.stability_window, reselector.fraction, reselector.rotation_fraction,
               configs.nc_explore_weight), flush=True)
    # start training
    best_r1i7 = -1.0
    score_writer = open(os.path.join(model_dir, "eval_results.txt"), mode="w", encoding="utf-8")
    score_writera = open(os.path.join(model_dir, "eval_resultsa.txt"), mode="w", encoding="utf-8")
    score_writerv = open(os.path.join(model_dir, "eval_resultsv.txt"), mode="w", encoding="utf-8")
    print('start training...', flush=True)
    global_step = 0


    for epoch in range(configs.epochs):
        model.train()
        if dmil is not None:
            dmil.reset_epoch_stats()
        if daas is not None:
            daas.begin_epoch(epoch)
        if reselector is not None:
            reselector.begin_epoch(epoch + 1)
        sum_explore_loss = 0.0
        sum_ga_loss=0
        sum_av_loss=0
        sum_a_loss=0
        sum_v_loss=0
        sum_kl_loss=0
        sum_cdl_loss=0
        sum_valid=0
        warm = exp_up.get_value(epoch)
        p_warm = p_up.get_value(epoch)
        for data in tqdm(train_loader, total=num_train_batches, desc='Epoch %3d / %3d' % (epoch + 1, configs.epochs)):
            # len(train_loader) batches
            global_step += 1
            
            
            records, vfeats, vfeat_lens, afeats,tfeats, tfeat_lens,  word_ids, char_ids, s_labels, e_labels,h_labels,pos,neg = data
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
            if tfeats!=None:
                tfeats, tfeat_lens = tfeats.to(device), tfeat_lens.to(device)
                text_mask = convert_length_to_mask(tfeat_lens).to(device)
                start_logits_av, end_logits_av,start_logits_v, end_logits_v,start_logits_a, end_logits_a,v_score,a_score,av_score,param_a = \
                    model(vfeats, video_mask, afeats,tfeats, text_mask,p_warm)
            else:
                start_logits_av, end_logits_av,start_logits_v, end_logits_v,start_logits_a, end_logits_a,v_score,a_score,av_score,param_a = \
                    model(word_ids, char_ids, vfeats, video_mask, afeats, query_mask,p_warm)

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

   
            if reselector is not None:
                ga_loss,labela,boola,trial = compute_reselection_loss(
                    reselector, loc_loss_a, loc_loss_v, param_a,
                    configs.our_loss_th, configs.tmp, [r['sample_id'] for r in records])
            elif daas is not None:
                ga_loss,labela,boola = compute_daas_loss(
                    daas, loc_loss_a, loc_loss_v, param_a, video_mask,
                    configs.our_loss_th, configs.tmp)
            elif dmil is None:
                ga_loss,labela,boola = model.compute_ga_loss(loc_loss_a.detach(),loc_loss_v.detach(),param_a,configs.our_loss_th,configs.tmp)
            else:
                sample_ids = [r['sample_id'] for r in records] if configs.dmil_ccs else None
                ga_loss,labela,boola = compute_dmil_loss(
                    dmil, loc_loss_a, loc_loss_v, param_a,
                    configs.our_loss_th, configs.tmp, epoch, sample_ids)

            valid=torch.sum(boola)

            sum_valid=sum_valid+labela.shape[0]-valid

            total_loss =  loc_loss_av.mean()+ loc_loss_v.mean() + torch.sum(boola*loc_loss_a)/(valid+1e-6) # location loss

            if reselector is not None and configs.nc_reselect:
                # Only localization CE gets the probe term. Keep the original
                # normal boola for audio CDL, saliency and distillation below.
                probe_loss = exploration_loss(loc_loss_a, trial, configs.nc_explore_weight)
                total_loss += probe_loss
                sum_explore_loss += probe_loss.detach().item()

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

            total_loss += configs.sa_lamb * (torch.sum(boola*as_loss)+avs_loss.sum()+vs_loss.sum())  # saliency loss
            total_loss += configs.kl_lamb * warm *(torch.sum(boola*kl_loss1)/(valid+1e-6)+kl_loss2.mean()) # kl loss
            total_loss += configs.ia_lamb * ga_loss             # Importantn-Aware Module loss 
            optimizer.zero_grad()
            total_loss.backward()
            sum_ga_loss=sum_ga_loss+ga_loss.item()
            
            nn.utils.clip_grad_norm_(model.parameters(), configs.clip_norm)
            optimizer.step()
            scheduler.step()
            
            if global_step % eval_period == 0 or global_step % num_train_batches == 0:
                if global_step % num_train_batches == 0:
                    tb_writer.add_scalar('av loss',sum_av_loss/num_train_batches,epoch)
                    tb_writer.add_scalar('v loss',sum_v_loss/num_train_batches,epoch)
                    tb_writer.add_scalar('a loss',sum_a_loss/num_train_batches,epoch)
                    tb_writer.add_scalar('kl loss',sum_kl_loss/num_train_batches,epoch)
                    tb_writer.add_scalar('cdl loss',sum_cdl_loss/num_train_batches,epoch)
                    tb_writer.add_scalar('ga loss',sum_ga_loss/num_train_batches,epoch)
                else:
                    eval_period+=num_train_batches
                model.eval()
                r1i3, r1i5, r1i7, mi, score_str,score_stra ,score_strv = eval_test(model=model, data_loader=test_loader, device=device,
                                                            mode='test', epoch=epoch + 1, global_step=global_step,configs=configs)
                print('\nEpoch: %2d | Step: %5d | r1i3: %.2f | r1i5: %.2f | r1i7: %.2f | mIoU: %.2f' % (
                    epoch + 1, global_step, r1i3, r1i5, r1i7, mi), flush=True)
                score_writer.write(score_str)
                score_writer.flush()
                score_writera.write(score_stra)
                score_writera.flush()
                score_writerv.write(score_strv)
                score_writerv.flush()
                if r1i7 >= best_r1i7:
                    best_r1i7 = r1i7
                    torch.save(model.state_dict(), os.path.join(model_dir, '{}_{}.t7'.format(configs.model_name,
                                                                                            global_step)))
                    filter_checkpoints(model_dir, suffix='t7', max_to_keep=3)
                model.train()          

        if dmil is not None:
            dmil_metrics = dmil.epoch_metrics()
            for name, value in dmil_metrics.items():
                tb_writer.add_scalar('dmil/' + name, value, epoch)
            print('DMIL epoch %03d: raw_a=%.4f calibrated_a=%.4f prior_a=%.4f '
                  'raw_keep=%.4f mda_keep=%.4f final_keep=%.4f ccs_protected=%d' %
                  (epoch + 1, dmil_metrics['raw_audio_mean'],
                   dmil_metrics['calibrated_audio_mean'], dmil_metrics['prior_audio'],
                   dmil_metrics['raw_audio_keep_rate'], dmil_metrics['mda_audio_keep_rate'],
                   dmil_metrics['audio_keep_rate'], dmil_metrics['ccs_protected_count']),
                  flush=True)

        if daas is not None:
            daas_metrics, used_stats, group_metrics = daas.end_epoch()
            for name, value in daas_metrics.items():
                tb_writer.add_scalar('daas/' + name, value, epoch)
            print('DAAS epoch %03d: active=%d raw_a=%.4f adjusted_a=%.4f '
                  'raw_keep=%.4f final_keep=%.4f rescued=%d suppressed=%d samples=%d' %
                  (epoch + 1, daas_metrics['active'], daas_metrics['raw_audio_mean'],
                   daas_metrics['adjusted_audio_mean'], daas_metrics['raw_keep_rate'],
                   daas_metrics['keep_rate'], daas_metrics['rescued_count'],
                   daas_metrics['suppressed_count'], daas_metrics['samples']), flush=True)
            if used_stats is not None:
                kappa0 = configs.tmp * math.log((1.0 - configs.our_loss_th) / configs.our_loss_th)
                print('DAAS groups %03d: previous_global_gap=%.4f cuts=%s' %
                      (epoch + 1, used_stats.global_median,
                       np.array2string(used_stats.cuts, precision=4)), flush=True)
                for group in group_metrics:
                    k = group['group']
                    print('DAAS group %03d/%d: previous_n=%d previous_gap=%.4f n=%d '
                          'shift=%+.4f kappa=%.4f raw_keep=%.4f final_keep=%.4f' %
                          (epoch + 1, k, group['previous_count'], group['previous_median'],
                           group['count'], group['shift'], kappa0 + group['shift'],
                           group['raw_keep'], group['keep']), flush=True)
                    for name in ('shift', 'raw_keep', 'keep', 'count'):
                        tb_writer.add_scalar('daas/group_%d/%s' % (k, name), group[name], epoch)

        if reselector is not None:
            audio_metrics = reselector.end_epoch()
            audio_metrics['explore_loss'] = sum_explore_loss / num_train_batches
            for name, value in audio_metrics.items():
                tb_writer.add_scalar('audio_reselect/' + name, value, epoch)
            print('Audio select epoch %03d: active=%d prev_v=%.4f prev_a=%.4f '
                  'mean_v=%.4f mean_a=%.4f raw_a=%.4f adjusted_a=%.4f '
                  'raw_keep=%.4f final_keep=%.4f rescued=%d suppressed=%d '
                  'mean_abs_shift=%.4f planned=%d explored=%d explored_to_normal=%d '
                  'previously_explored=%d returned_normal=%d max_pending_age=%d '
                  'never_audio_ce=%d explore_loss=%.6f samples=%d' %
                  (epoch + 1, audio_metrics['active_calibration'],
                   audio_metrics.get('previous_visual', float('nan')),
                   audio_metrics.get('previous_audio', float('nan')),
                   audio_metrics['visual_mean'], audio_metrics['audio_mean'],
                   audio_metrics['raw_a'], audio_metrics['adjusted_a'], audio_metrics['raw_keep'],
                   audio_metrics['final_keep'], audio_metrics['rescued'], audio_metrics['suppressed'],
                   audio_metrics['mean_abs_shift'], audio_metrics['planned'], audio_metrics['explored'],
                   audio_metrics['explored_to_normal'], audio_metrics['previously_explored'],
                   audio_metrics['returned_normal'], audio_metrics['max_pending_age'],
                   audio_metrics['never_audio_ce'], audio_metrics['explore_loss'],
                   audio_metrics['samples']), flush=True)
            # No selection can depend on evaluation labels or scores. The
            # frozen train snapshot is computed AFTER this epoch is complete.
            if reselector.should_probe() and epoch + 1 < configs.epochs:
                diag = collect_train_snapshot(model, nc_train_loader, device, reselector)
                for name, value in diag.items():
                    if math.isfinite(value):
                        tb_writer.add_scalar('audio_reselect/probe_' + name, value, epoch)
                print('NC probe epoch %03d: geometry_ready=%d ratio=%.6f separation=%.6f '
                      'anchor=%d reference=%d geometry_valid=%d snapshots=%d pending=%d '
                      'budget=%d rotation=%d geometric=%d planned=%d ranked_eligible=%d '
                      'selected_gain=%+.8f selected_ff=%.4f' %
                      (epoch + 1, diag['geometry_ready'], diag['ratio'], diag['separation'],
                       diag['anchor'], diag['reference'], diag['geometry_valid'],
                       diag['snapshots'], diag['pending'], diag['budget'],
                       diag['rotation'], diag['geometric'], diag['planned'], diag['ranked_eligible'],
                       diag['selected_gain'], diag['selected_ff']), flush=True)

    score_writer.close()
    score_writera.close()
    score_writerv.close()
elif configs.mode.lower() == 'test':
    # if configs.test_path != None:
    #     model_dir = configs.test_path
    if not os.path.exists(model_dir):
        raise ValueError('No pre-trained weights exist')
    pre_configs = load_json(os.path.join(model_dir, "configs.json"))
    parser.set_defaults(**pre_configs)
    configs = parser.parse_args()
    model = IMGNet(configs=configs, word_vectors=dataset['word_vector']).to(device)
    filename=get_last_checkpoint(model_dir)
    model.load_state_dict(torch.load(filename,map_location=device),strict=True)
    model.eval()

    r1i3, r1i5, r1i7, mi, *_ = eval_test(model=model, data_loader=test_loader, device=device, mode='test',configs=configs)
    print("\n" + "\x1b[1;31m" + "Rank@1, IoU=0.3:\t{:.2f}".format(r1i3) + "\x1b[0m", flush=True)
    print("\x1b[1;31m" + "Rank@1, IoU=0.5:\t{:.2f}".format(r1i5) + "\x1b[0m", flush=True)
    print("\x1b[1;31m" + "Rank@1, IoU=0.7:\t{:.2f}".format(r1i7) + "\x1b[0m", flush=True)
    print("\x1b[1;31m" + "{}:\t{:.2f}".format("mean IoU".ljust(15), mi) + "\x1b[0m", flush=True)

