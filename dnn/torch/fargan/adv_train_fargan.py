import os
import argparse
import random
import numpy as np
import sys
import math as m
import time

import torch
from torch import nn
import torch.nn.functional as F
import tqdm

import fargan
from dataset import AC32FARGANDataset, FARGANDataset
from stft_loss import *

source_dir = os.path.split(os.path.abspath(__file__))[0]
sys.path.append(os.path.join(source_dir, "../osce/"))

import models as osce_models


def fmap_loss(scores_real, scores_gen):
    num_discs = len(scores_real)
    loss_feat = 0
    for k in range(num_discs):
        num_layers = len(scores_gen[k]) - 1
        f = 4 / num_discs / num_layers
        for l in range(num_layers):
            loss_feat += f * F.l1_loss(scores_gen[k][l], scores_real[k][l].detach())

    return loss_feat

def set_adv_trainable(model, trainable):
    for param in model.parameters():
        param.requires_grad = trainable
    if trainable:
        for param in model.cond_net.parameters():
            param.requires_grad = False
        for param in model.sig_net.cond_gain_dense.parameters():
            param.requires_grad = False

def get_rng_state():
    state = {
        'torch': torch.get_rng_state(),
        'numpy': np.random.get_state(),
        'random': random.getstate()
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state

def set_rng_state(state):
    if not isinstance(state, dict):
        return
    if 'torch' in state:
        torch.set_rng_state(state['torch'])
    if 'numpy' in state:
        np.random.set_state(state['numpy'])
    if 'random' in state:
        random.setstate(state['random'])
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])

def optimizer_to(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)

def metric_path(name):
    return name.replace('.', '/')

def tensor_rms(x):
    x = x.detach().float()
    return torch.sqrt(torch.mean(x * x)).cpu().item()

class MetricLogger:
    def __init__(self, root):
        self.root = root
        self.files = {}
        os.makedirs(root, exist_ok=True)

    def write(self, name, step, value):
        if value is None:
            return
        path = os.path.join(self.root, name)
        handle = self.files.get(path)
        if handle is None:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            handle = open(path, 'a', buffering=1)
            self.files[path] = handle
        handle.write(f"{step} {float(value):.9g}\n")

    def close(self):
        for handle in self.files.values():
            handle.close()
        self.files.clear()

class ActivationRMS:
    def __init__(self):
        self.stats = {}
        self.enabled = False

    def add(self, name, value):
        if not self.enabled:
            return
        if isinstance(value, (tuple, list)):
            value = next((v for v in value if torch.is_tensor(v)), None)
        if not torch.is_tensor(value):
            return
        value = value.detach().float()
        sum_sq, count = self.stats.get(name, (0.0, 0))
        self.stats[name] = (sum_sq + torch.sum(value * value).cpu().item(), count + value.numel())

    def write(self, logger, step):
        for name, (sum_sq, count) in self.stats.items():
            if count > 0:
                logger.write(f'activation_rms/{name}', step, m.sqrt(sum_sq / count))
        self.stats.clear()

def register_activation_hooks(model, activation_rms):
    names = {
        'cond_net.pembed': 'cond_net/pembed',
        'cond_net.fdense1': 'cond_net/fdense1',
        'cond_net.fconv1': 'cond_net/fconv1',
        'cond_net.fdense2': 'cond_net/fdense2',
        'sig_net.cond_gain_dense': 'sig_net/cond_gain_dense',
        'sig_net.fwc0': 'sig_net/fwc0/out',
        'sig_net.fwc0.glu': 'sig_net/fwc0/glu',
        'sig_net.gru1': 'sig_net/gru1',
        'sig_net.gru1_glu': 'sig_net/gru1_glu',
        'sig_net.gru2': 'sig_net/gru2',
        'sig_net.gru2_glu': 'sig_net/gru2_glu',
        'sig_net.gru3': 'sig_net/gru3',
        'sig_net.gru3_glu': 'sig_net/gru3_glu',
        'sig_net.skip_dense': 'sig_net/skip_dense',
        'sig_net.skip_glu': 'sig_net/skip_glu',
        'sig_net.sig_dense_out': 'sig_net/sig_dense_out',
        'sig_net.gain_dense_out': 'sig_net/gain_dense_out',
    }
    hooks = []
    for name, module in model.named_modules():
        if name in names:
            hooks.append(module.register_forward_hook(
                lambda module, inputs, output, name=names[name]: activation_rms.add(name, output)))
    return hooks

def log_param_metrics(logger, step, module, optimizer, before=None, include_frozen=True):
    for name, param in module.named_parameters():
        if not include_frozen and not param.requires_grad:
            continue
        path = metric_path(name)
        logger.write(f'param_rms/{path}', step, tensor_rms(param.data))
        if param.grad is not None:
            logger.write(f'grad_rms/{path}', step, tensor_rms(param.grad))
        else:
            logger.write(f'grad_rms/{path}', step, 0.0)
        if before is not None and name in before:
            logger.write(f'update_rms/{path}', step, tensor_rms(param.data - before[name]))
        else:
            logger.write(f'update_rms/{path}', step, 0.0)
        state = optimizer.state.get(param)
        if state is not None:
            if 'exp_avg' in state:
                logger.write(f'optimizer/exp_avg_rms/{path}', step, tensor_rms(state['exp_avg']))
            if 'exp_avg_sq' in state:
                logger.write(f'optimizer/exp_avg_sq_rms/{path}', step, tensor_rms(state['exp_avg_sq']))

def snapshot_params(module):
    return {name: param.detach().clone() for name, param in module.named_parameters() if param.requires_grad}

def log_discriminator_activation_metrics(logger, step, scores_real, scores_gen):
    for d, (real_scale, gen_scale) in enumerate(zip(scores_real, scores_gen)):
        for layer, (real_value, gen_value) in enumerate(zip(real_scale, gen_scale)):
            real_value = real_value.detach().float()
            gen_value = gen_value.detach().float()
            sum_sq = torch.sum(real_value * real_value).cpu().item() + torch.sum(gen_value * gen_value).cpu().item()
            count = real_value.numel() + gen_value.numel()
            if count > 0:
                logger.write(f'activation_rms/discriminators/{d}/layers/{layer}', step, m.sqrt(sum_sq / count))

parser = argparse.ArgumentParser()

parser.add_argument('features', type=str, help='path to feature file in .f32 format')
parser.add_argument('signal', type=str, help='path to signal file (.s16/.pcm/.sw for fargan, .u8 for ac32)')
parser.add_argument('output', type=str, help='path to output folder')

parser.add_argument('--suffix', type=str, help="model name suffix", default="")
parser.add_argument('--cuda-visible-devices', type=str, help="comma separates list of cuda visible device indices, default: CUDA_VISIBLE_DEVICES", default=None)
parser.add_argument('--data-format', choices=['fargan', 'ac32', 'ac32-fargan'], default='fargan', help='training data format, default: fargan')


model_group = parser.add_argument_group(title="model parameters")
model_group.add_argument('--cond-size', type=int, help="first conditioning size, default: 256", default=256)
model_group.add_argument('--gamma', type=float, help="Use A(z/gamma), default: 0.9", default=0.9)
model_group.add_argument('--softquant', action="store_true", help="enables soft quantization during training")

training_group = parser.add_argument_group(title="training parameters")
training_group.add_argument('--batch-size', type=int, help="batch size, default: 128", default=128)
training_group.add_argument('--lr', type=float, help='learning rate, default: 5e-4', default=5e-4)
training_group.add_argument('--epochs', type=int, help='number of training epochs, default: 50', default=50)
training_group.add_argument('--sequence-length', type=int, help='sequence length, default: 60', default=60)
training_group.add_argument('--lr-decay', type=float, help='learning rate decay factor, default: 0.0', default=0.0)
training_group.add_argument('--initial-checkpoint', type=str, help='initial checkpoint to start training from, default: None', default=None)
training_group.add_argument('--reg-weight', type=float, help='regression loss weight, default: 1.0', default=1.0)
training_group.add_argument('--fmap-weight', type=float, help='feature matching loss weight, default: 1.0', default=1.)
training_group.add_argument('--metrics-dir', type=str, help='metric output directory, default: <output>/metrics', default=None)
training_group.add_argument('--metrics-interval', type=int, help='parameter/optimizer metric interval in steps, default: 1', default=1)
training_group.add_argument('--activation-metrics-interval', type=int, help='activation RMS interval in steps, default: 100', default=100)

args = parser.parse_args()

if args.cuda_visible_devices != None:
    os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda_visible_devices

# checkpoints
checkpoint_dir = os.path.join(args.output, 'checkpoints')
checkpoint = dict()
os.makedirs(checkpoint_dir, exist_ok=True)


# training parameters
batch_size = args.batch_size
lr = args.lr
epochs = args.epochs
sequence_length = args.sequence_length
lr_decay = args.lr_decay

adam_betas = [0.8, 0.99]
adam_eps = 1e-8
features_file = args.features
signal_file = args.signal

# model parameters
cond_size  = args.cond_size


checkpoint['batch_size'] = batch_size
checkpoint['lr'] = lr
checkpoint['lr_decay'] = lr_decay
checkpoint['epochs'] = epochs
checkpoint['sequence_length'] = sequence_length
checkpoint['adam_betas'] = adam_betas


device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

checkpoint['model_args']    = ()
checkpoint['model_kwargs']  = {'cond_size': cond_size, 'gamma': args.gamma, 'softquant': args.softquant}
if args.data_format == 'ac32':
    checkpoint['model_kwargs'].update({'subframe_size': 20, 'nb_subframes': 4, 'feature_dim': 38})
elif args.data_format == 'ac32-fargan':
    checkpoint['model_kwargs'].update({'subframe_size': 20, 'nb_subframes': 4, 'feature_dim': 20})
print(checkpoint['model_kwargs'])
model = fargan.FARGAN(*checkpoint['model_args'], **checkpoint['model_kwargs'])


#discriminator
disc_name = 'fdmresdisc'
disc_kwargs = {
    'architecture': 'free',
    'design': 'f_down',
    'fft_sizes_16k': [2**n for n in range(6, 12)],
    'freq_roi': [0, 7400],
    'max_channels': 128,
    'noise_gain': 0.0,
}
if args.data_format in ('ac32', 'ac32-fargan'):
    disc_kwargs.update({'fs': 8000, 'freq_roi': [0, 3700]})
disc = osce_models.model_dict[disc_name](**disc_kwargs)

loaded_checkpoint = None
start_epoch = 1
if args.initial_checkpoint is not None:
    loaded_checkpoint = torch.load(args.initial_checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(loaded_checkpoint['state_dict'], strict=False)
    checkpoint.update(loaded_checkpoint)

checkpoint['batch_size'] = batch_size
checkpoint['lr'] = lr
checkpoint['lr_decay'] = lr_decay
checkpoint['epochs'] = epochs
checkpoint['sequence_length'] = sequence_length
checkpoint['adam_betas'] = adam_betas
checkpoint['model_args'] = ()
checkpoint['model_kwargs'] = {'cond_size': cond_size, 'gamma': args.gamma, 'softquant': args.softquant}
if args.data_format == 'ac32':
    checkpoint['model_kwargs'].update({'subframe_size': 20, 'nb_subframes': 4, 'feature_dim': 38})
elif args.data_format == 'ac32-fargan':
    checkpoint['model_kwargs'].update({'subframe_size': 20, 'nb_subframes': 4, 'feature_dim': 20})
checkpoint['state_dict'] = model.state_dict()


if args.data_format == 'ac32':
    dataset = AC32FARGANDataset(features_file, signal_file, sequence_length=sequence_length)
elif args.data_format == 'ac32-fargan':
    dataset = FARGANDataset(features_file, signal_file, frame_size=80, sequence_length=sequence_length, nb_used_features=20, nb_features=20)
else:
    dataset = FARGANDataset(features_file, signal_file, sequence_length=sequence_length)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4)
frame_size = model.frame_size


optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=adam_betas, eps=adam_eps)
optimizer_disc = torch.optim.AdamW([p for p in disc.parameters() if p.requires_grad], lr=lr, betas=adam_betas, eps=adam_eps)


# learning rate scheduler
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer=optimizer, lr_lambda=lambda x : 1 / (1 + lr_decay * x))
scheduler_disc = torch.optim.lr_scheduler.LambdaLR(optimizer=optimizer_disc, lr_lambda=lambda x : 1 / (1 + lr_decay * x))

resume_adv = False
batch_count = 0
if loaded_checkpoint is not None:
    disc_state = loaded_checkpoint.get('disc_state_dict', loaded_checkpoint.get('disc_sate_dict'))
    if disc_state is not None:
        disc.load_state_dict(disc_state, strict=True)
        resume_adv = True
    if 'optimizer_state_dict' in loaded_checkpoint:
        optimizer.load_state_dict(loaded_checkpoint['optimizer_state_dict'])
        resume_adv = True
    if 'optimizer_disc_state_dict' in loaded_checkpoint:
        optimizer_disc.load_state_dict(loaded_checkpoint['optimizer_disc_state_dict'])
        resume_adv = True
    if 'scheduler_state_dict' in loaded_checkpoint:
        scheduler.load_state_dict(loaded_checkpoint['scheduler_state_dict'])
    if 'scheduler_disc_state_dict' in loaded_checkpoint:
        scheduler_disc.load_state_dict(loaded_checkpoint['scheduler_disc_state_dict'])
    if resume_adv:
        start_epoch = int(loaded_checkpoint.get('epoch', 0)) + 1
        batch_count = int(loaded_checkpoint.get('batch_count', 0))
        set_rng_state(loaded_checkpoint.get('rng_state'))
        print(f"resuming adversarial training from epoch {start_epoch} using {args.initial_checkpoint}")
    else:
        print(f"initializing generator from {args.initial_checkpoint}")

states = None

sample_rate = 8000 if args.data_format in ['ac32', 'ac32-fargan'] else 16000
print(f"STFT loss sample_rate: {sample_rate}")
spect_loss =  MultiResolutionSTFTLoss(device, sample_rate=sample_rate).to(device)

set_adv_trainable(model, resume_adv)
if __name__ == '__main__':
    metrics_dir = args.metrics_dir if args.metrics_dir is not None else os.path.join(args.output, 'metrics')
    metrics = MetricLogger(metrics_dir)
    activation_rms = ActivationRMS()
    activation_hooks = register_activation_hooks(model, activation_rms)

    model.to(device)
    disc.to(device)
    if resume_adv:
        optimizer_to(optimizer, device)
        optimizer_to(optimizer_disc, device)

    last_step_end = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.perf_counter()

        m_r = 0
        m_f = 0
        s_r = 1
        s_f = 1

        running_cont_loss = 0
        running_disc_loss = 0
        running_gen_loss = 0
        running_fmap_loss = 0
        running_reg_loss = 0
        running_wc = 0

        print(f"training epoch {epoch}...")
        with tqdm.tqdm(dataloader, unit='batch') as tepoch:
            for i, (features, periods, target, lpc) in enumerate(tepoch):
                current_step = batch_count
                step_start = time.perf_counter()
                data_time = step_start - last_step_end
                sample_param_metrics = args.metrics_interval > 0 and current_step % args.metrics_interval == 0
                sample_activation_metrics = args.activation_metrics_interval > 0 and current_step % args.activation_metrics_interval == 0
                activation_rms.enabled = sample_activation_metrics

                if not resume_adv and epoch == 1 and i == 400:
                    set_adv_trainable(model, True)

                optimizer.zero_grad()
                features = features.to(device)
                #lpc = lpc.to(device)
                #lpc = lpc*(args.gamma**torch.arange(1,17, device=device))
                #lpc = fargan.interp_lpc(lpc, 4)
                periods = periods.to(device)
                if True:
                    target = target[:, :sequence_length*frame_size]
                    #lpc = lpc[:,:sequence_length*4,:]
                    features = features[:,:sequence_length+4,:]
                    periods = periods[:,:sequence_length+4]
                else:
                    target=target[::2, :]
                    #lpc=lpc[::2,:]
                    features=features[::2,:]
                    periods=periods[::2,:]
                target = target.to(device)
                #target = fargan.analysis_filter(target, lpc[:,:,:], nb_subframes=1, gamma=args.gamma)

                #nb_pre = random.randrange(1, 6)
                nb_pre = 2
                pre = target[:, :nb_pre*frame_size]
                output, _ = model(features, periods, target.size(1)//frame_size - nb_pre, pre=pre, states=None)
                output = torch.cat([pre, output], -1)
                forward_end = time.perf_counter()


                # discriminator update
                scores_gen = disc(output.detach().unsqueeze(1))
                scores_real = disc(target.unsqueeze(1))

                disc_loss = 0
                for scale in scores_gen:
                    disc_loss += ((scale[-1]) ** 2).mean()
                    m_f = 0.9 * m_f + 0.1 * scale[-1].detach().mean().cpu().item()
                    s_f = 0.9 * s_f + 0.1 * scale[-1].detach().std().cpu().item()

                for scale in scores_real:
                    disc_loss += ((1 - scale[-1]) ** 2).mean()
                    m_r = 0.9 * m_r + 0.1 * scale[-1].detach().mean().cpu().item()
                    s_r = 0.9 * s_r + 0.1 * scale[-1].detach().std().cpu().item()

                disc_loss = 0.5 * disc_loss / len(scores_gen)
                winning_chance = 0.5 * m.erfc( (m_r - m_f) / m.sqrt(2 * (s_f**2 + s_r**2)) )
                running_wc += winning_chance

                disc.zero_grad()
                disc_before = snapshot_params(disc) if sample_param_metrics else None
                disc_backward_start = time.perf_counter()
                disc_loss.backward()
                disc_backward_end = time.perf_counter()
                optimizer_disc.step()
                disc_optimizer_end = time.perf_counter()

                # model update
                scores_gen = disc(output.unsqueeze(1))
                if False: # todo: check whether that makes a difference
                    with torch.no_grad():
                        scores_real = disc(target.unsqueeze(1))

                cont_loss = fargan.sig_loss(target[:, nb_pre*frame_size:nb_pre*frame_size+frame_size//2], output[:, nb_pre*frame_size:nb_pre*frame_size+frame_size//2])
                specc_loss = spect_loss(output, target.detach())
                reg_loss = (.00*cont_loss + specc_loss)

                loss_gen = 0
                for scale in scores_gen:
                    loss_gen += ((1 - scale[-1]) ** 2).mean() / len(scores_gen)

                feat_loss = args.fmap_weight * fmap_loss(scores_real, scores_gen)

                reg_weight = args.reg_weight# + 15./(1 + (batch_count/7600.))
                gen_loss = reg_weight * reg_loss +  feat_loss + loss_gen
                forward_end = time.perf_counter()

                model.zero_grad()

                model_before = snapshot_params(model) if sample_param_metrics else None
                gen_backward_start = time.perf_counter()
                gen_loss.backward()
                gen_backward_end = time.perf_counter()
                optimizer.step()
                gen_optimizer_end = time.perf_counter()

                #model.clip_weights()

                scheduler.step()
                scheduler_disc.step()

                running_cont_loss += cont_loss.detach().cpu().item()
                running_gen_loss += loss_gen.detach().cpu().item()
                running_disc_loss += disc_loss.detach().cpu().item()
                running_fmap_loss += feat_loss.detach().cpu().item()
                running_reg_loss += reg_loss.detach().cpu().item()

                metrics.write('loss/adversarial', current_step, gen_loss.detach().cpu().item())
                metrics.write('loss/content', current_step, cont_loss.detach().cpu().item())
                metrics.write('loss/signal', current_step, cont_loss.detach().cpu().item())
                metrics.write('loss/spectral', current_step, specc_loss.detach().cpu().item())
                metrics.write('loss/generator', current_step, loss_gen.detach().cpu().item())
                metrics.write('loss/discriminator', current_step, disc_loss.detach().cpu().item())
                metrics.write('loss/feature_matching', current_step, feat_loss.detach().cpu().item())
                metrics.write('loss/regularization', current_step, reg_loss.detach().cpu().item())

                metrics.write('generator/output_rms', current_step, tensor_rms(output))
                metrics.write('generator/output_peak', current_step, torch.max(torch.abs(output.detach())).cpu().item())
                metrics.write('generator/clipping_fraction', current_step, torch.mean((torch.abs(output.detach()) >= 0.999).float()).cpu().item())
                metrics.write('generator/residual_rms', current_step, tensor_rms(output - target))

                metrics.write('discriminator/real_score', current_step, m_r)
                metrics.write('discriminator/fake_score', current_step, m_f)
                metrics.write('discriminator/real_score_std', current_step, s_r)
                metrics.write('discriminator/fake_score_std', current_step, s_f)

                metrics.write('optimizer/lr_generator', current_step, optimizer.param_groups[0]['lr'])
                metrics.write('optimizer/lr_discriminator', current_step, optimizer_disc.param_groups[0]['lr'])
                metrics.write('optimizer/batch_count', current_step, batch_count)

                step_end = time.perf_counter()
                metrics.write('runtime/step_time', current_step, step_end - step_start)
                metrics.write('runtime/data_time', current_step, data_time)
                metrics.write('runtime/forward_time', current_step, forward_end - step_start)
                metrics.write('runtime/backward_time_discriminator', current_step, disc_backward_end - disc_backward_start)
                metrics.write('runtime/backward_time_generator', current_step, gen_backward_end - gen_backward_start)
                metrics.write('runtime/optimizer_time_discriminator', current_step, disc_optimizer_end - disc_backward_end)
                metrics.write('runtime/optimizer_time_generator', current_step, gen_optimizer_end - gen_backward_end)
                metrics.write('runtime/samples_per_second', current_step, target.numel() / max(step_end - step_start, 1e-12))
                if torch.cuda.is_available():
                    metrics.write('runtime/gpu_memory/cuda0/allocated_mb', current_step, torch.cuda.memory_allocated() / (1024 * 1024))
                    metrics.write('runtime/gpu_memory/cuda0/reserved_mb', current_step, torch.cuda.memory_reserved() / (1024 * 1024))

                if sample_param_metrics:
                    log_param_metrics(metrics, current_step, model, optimizer, model_before)
                    log_param_metrics(metrics, current_step, disc, optimizer_disc, disc_before, include_frozen=False)

                if sample_activation_metrics:
                    activation_rms.write(metrics, current_step)
                    log_discriminator_activation_metrics(metrics, current_step, scores_real, scores_gen)
                else:
                    activation_rms.stats.clear()



                tepoch.set_postfix(cont_loss=f"{running_cont_loss/(i+1):8.5f}",
                                   reg_weight=f"{reg_weight:8.5f}",
                                   gen_loss=f"{running_gen_loss/(i+1):8.5f}",
                                   disc_loss=f"{running_disc_loss/(i+1):8.5f}",
                                   fmap_loss=f"{running_fmap_loss/(i+1):8.5f}",
                                   reg_loss=f"{running_reg_loss/(i+1):8.5f}",
                                   wc = f"{running_wc/(i+1):8.5f}",
                                   )
                batch_count = batch_count + 1
                last_step_end = time.perf_counter()

        # save checkpoint
        checkpoint_start = time.perf_counter()
        checkpoint_path = os.path.join(checkpoint_dir, f'fargan{args.suffix}_adv_{epoch}.pth')
        checkpoint['state_dict'] = model.state_dict()
        checkpoint['disc_state_dict'] = disc.state_dict()
        checkpoint['disc_sate_dict'] = checkpoint['disc_state_dict']
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        checkpoint['optimizer_disc_state_dict'] = optimizer_disc.state_dict()
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        checkpoint['scheduler_disc_state_dict'] = scheduler_disc.state_dict()
        checkpoint['batch_count'] = batch_count
        checkpoint['rng_state'] = get_rng_state()
        checkpoint['loss'] = {
            'cont': running_cont_loss / len(dataloader),
            'gen': running_gen_loss / len(dataloader),
            'disc': running_disc_loss / len(dataloader),
            'fmap': running_fmap_loss / len(dataloader),
            'reg': running_reg_loss / len(dataloader)
        }
        checkpoint['epoch'] = epoch
        torch.save(checkpoint, checkpoint_path)
        checkpoint_end = time.perf_counter()
        metrics.write('runtime/checkpoint_time', batch_count, checkpoint_end - checkpoint_start)
        metrics.write('runtime/epoch_time', batch_count, checkpoint_end - epoch_start)

    for hook in activation_hooks:
        hook.remove()
    metrics.close()
