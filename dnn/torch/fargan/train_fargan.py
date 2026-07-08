import os
import argparse
import random
import re
import numpy as np

import torch
from torch import nn
import torch.nn.functional as F
import tqdm

import fargan
from dataset import AC32FARGANDataset, FARGANDataset
from stft_loss import *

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


def find_latest_checkpoint(checkpoint_dir, suffix):
    if not os.path.isdir(checkpoint_dir):
        return None
    pattern = re.compile(rf'^fargan{re.escape(suffix)}_(\d+)\.pth$')
    best = None
    for name in os.listdir(checkpoint_dir):
        match = pattern.match(name)
        if match is None:
            continue
        epoch = int(match.group(1))
        path = os.path.join(checkpoint_dir, name)
        if best is None or epoch > best[0]:
            best = (epoch, path)
    return None if best is None else best[1]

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
training_group.add_argument('--batch-size', type=int, help="batch size, default: 512", default=512)
training_group.add_argument('--lr', type=float, help='learning rate, default: 1e-3', default=1e-3)
training_group.add_argument('--epochs', type=int, help='number of training epochs, default: 20', default=20)
training_group.add_argument('--sequence-length', type=int, help='sequence length, default: 15', default=15)
training_group.add_argument('--lr-decay', type=float, help='learning rate decay factor, default: 1e-4', default=1e-4)
training_group.add_argument('--initial-checkpoint', type=str, help='initial checkpoint to start training from, default: None', default=None)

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

adam_betas = [0.8, 0.95]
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

#model = fargan.FARGAN()
#model = nn.DataParallel(model)

loaded_checkpoint = None
start_epoch = 1
batch_count = 0
checkpoint_path = args.initial_checkpoint
if checkpoint_path is None:
    checkpoint_path = find_latest_checkpoint(checkpoint_dir, args.suffix)
    if checkpoint_path is not None:
        print(f"auto-resuming from latest checkpoint: {checkpoint_path}")
if checkpoint_path is not None:
    loaded_checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    checkpoint = loaded_checkpoint
    model.load_state_dict(loaded_checkpoint['state_dict'], strict=False)
    start_epoch = int(loaded_checkpoint.get('epoch', 0)) + 1
    batch_count = int(loaded_checkpoint.get('batch_count', 0))

checkpoint['state_dict']    = model.state_dict()


if args.data_format == 'ac32':
    dataset = AC32FARGANDataset(features_file, signal_file, sequence_length=sequence_length)
elif args.data_format == 'ac32-fargan':
    dataset = FARGANDataset(features_file, signal_file, frame_size=80, sequence_length=sequence_length, nb_used_features=20, nb_features=20)
else:
    dataset = FARGANDataset(features_file, signal_file, sequence_length=sequence_length)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4)
frame_size = model.frame_size


optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=adam_betas, eps=adam_eps)


# learning rate scheduler
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer=optimizer, lr_lambda=lambda x : 1 / (1 + lr_decay * x))

if loaded_checkpoint is not None:
    if 'optimizer_state_dict' in loaded_checkpoint:
        optimizer.load_state_dict(loaded_checkpoint['optimizer_state_dict'])
    if 'scheduler_state_dict' in loaded_checkpoint:
        scheduler.load_state_dict(loaded_checkpoint['scheduler_state_dict'])
    set_rng_state(loaded_checkpoint.get('rng_state'))

states = None

sample_rate = 8000 if args.data_format in ['ac32', 'ac32-fargan'] else 16000
print(f"STFT loss sample_rate: {sample_rate}")
spect_loss =  MultiResolutionSTFTLoss(device, sample_rate=sample_rate).to(device)

if __name__ == '__main__':
    model.to(device)
    if loaded_checkpoint is not None and 'optimizer_state_dict' in loaded_checkpoint:
        optimizer_to(optimizer, device)

    for epoch in range(start_epoch, epochs + 1):

        running_specc = 0
        running_cont_loss = 0
        running_loss = 0

        print(f"training epoch {epoch}...")
        with tqdm.tqdm(dataloader, unit='batch') as tepoch:
            for i, (features, periods, target, lpc) in enumerate(tepoch):
                optimizer.zero_grad()
                features = features.to(device)
                #lpc = torch.tensor(fargan.interp_lpc(lpc.numpy(), 4))
                #print("interp size", lpc.shape)
                #lpc = lpc.to(device)
                #lpc = lpc*(args.gamma**torch.arange(1,17, device=device))
                #lpc = fargan.interp_lpc(lpc, 4)
                periods = periods.to(device)
                if (np.random.rand() > 0.1):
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
                #print(target.shape, lpc.shape)
                #target = fargan.analysis_filter(target, lpc[:,:,:], nb_subframes=1, gamma=args.gamma)

                #nb_pre = random.randrange(1, 6)
                nb_pre = 2
                pre = target[:, :nb_pre*frame_size]
                sig, states = model(features, periods, target.size(1)//frame_size - nb_pre, pre=pre, states=None)
                sig = torch.cat([pre, sig], -1)

                cont_loss = fargan.sig_loss(target[:, nb_pre*frame_size:nb_pre*frame_size+frame_size], sig[:, nb_pre*frame_size:nb_pre*frame_size+frame_size])
                specc_loss = spect_loss(sig, target.detach())
                loss = .03*cont_loss + specc_loss

                loss.backward()
                optimizer.step()

                #model.clip_weights()

                scheduler.step()
                batch_count += 1

                running_specc += specc_loss.detach().cpu().item()
                running_cont_loss += cont_loss.detach().cpu().item()

                running_loss += loss.detach().cpu().item()
                tepoch.set_postfix(loss=f"{running_loss/(i+1):8.5f}",
                                   cont_loss=f"{running_cont_loss/(i+1):8.5f}",
                                   specc=f"{running_specc/(i+1):8.5f}",
                                   )

        # save checkpoint
        checkpoint_path = os.path.join(checkpoint_dir, f'fargan{args.suffix}_{epoch}.pth')
        checkpoint['state_dict'] = model.state_dict()
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        checkpoint['batch_count'] = batch_count
        checkpoint['rng_state'] = get_rng_state()
        checkpoint['loss'] = running_loss / len(dataloader)
        checkpoint['epoch'] = epoch
        torch.save(checkpoint, checkpoint_path)
