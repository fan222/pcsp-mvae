"""Train PCSP-MVAE on CUB with the local MMVAE+ controlled evaluation protocol."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch import optim


def build_parser():
    parser = argparse.ArgumentParser(description='PCSP-MVAE Image-Captions on CUB')
    parser.add_argument('--obj', default='elbo', choices=['elbo'])
    parser.add_argument('--K', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--eval-interval', '--eval_interval', type=int, default=50)
    parser.add_argument('--eval-batch-size', type=int, default=32)
    parser.add_argument('--eval-seed', type=int, default=2026)
    parser.add_argument('--eval-artifacts', choices=['compact', 'full'], default='compact')
    parser.add_argument('--eval-control-permutations', type=int, default=1000)
    parser.add_argument('--tb-sample-count', type=int, default=12)
    parser.add_argument('--eval-limit', type=int, choices=[2933], default=2933)
    parser.add_argument('--kid-subset-size', type=int, default=1000)
    parser.add_argument('--kid-subsets', type=int, default=100)
    parser.add_argument('--fixed-pairs', default='../../data_cub/cub_test_fixed_pairs.csv')
    parser.add_argument('--clip-path', '--clip_path', default='../../data_cub/clip_vit_base_patch16')
    parser.add_argument('--latent-dim-w', type=int, default=32)
    parser.add_argument('--latent-dim-z', type=int, default=64)
    parser.add_argument('--prototypes-z', type=int, default=40,
                        help='Number of PCSP shared-latent prototype components')
    parser.add_argument('--warmup-epochs', type=int, default=15,
                        help='Standard shared prior warmup before initializing PCSP prototypes')
    parser.add_argument('--transition-epochs', type=int, default=2,
                        help='Linear transition from standard to prototype-conditioned shared prior')
    parser.add_argument('--prototype-batches', type=int, default=160,
                        help='Random train batches used to initialize/update shared prototype centers')
    parser.add_argument('--prototype-momentum', type=float, default=0.2)
    parser.add_argument('--clip-grad-norm', type=float, default=5.0,
                        help='Maximum global gradient norm; set 0 to disable clipping')
    parser.add_argument('--print-freq', type=int, default=500)
    parser.add_argument('--device', choices=['cuda:0', 'cuda:1', 'cpu'], default='cuda:0')
    parser.add_argument('--seed', type=int, default=None,
                        help='training seed; omitted means generate a random seed')
    parser.add_argument('--beta', type=float, default=2.5)
    parser.add_argument('--llik-scaling-sent', type=float, default=5.0)
    parser.add_argument('--datadir', default='../../data_cub')
    parser.add_argument('--outputdir', default='./outputs')
    parser.add_argument('--inception-path', default='../../data_ICLR_2/pt_inception-2015-12-05-6726825d.pth')
    return parser


def resolve_device(name):
    device = torch.device(name)
    if device.type == 'cuda':
        if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
            raise ValueError(f'Requested {name} is unavailable; select an available GPU or --device cpu')
        torch.cuda.set_device(device)
    return device


def resolve_input_paths(args):
    package = Path(__file__).resolve().parent
    defaults = build_parser().parse_args([])
    for name in ('datadir', 'fixed_pairs', 'clip_path', 'inception_path'):
        value = getattr(args, name)
        p = Path(value)
        if not p.exists() and value == getattr(defaults, name):
            relative = Path(*p.parts[2:])
            for parent in package.parents:
                candidate = parent / relative
                if candidate.exists():
                    p = candidate
                    break
        setattr(args, name, str(p.resolve()))
    if args.outputdir == defaults.outputdir:
        args.outputdir = str((package / args.outputdir).resolve())


@contextmanager
def evaluation_rng(seed, device):
    device = torch.device(device)
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device.index] if device.type == 'cuda' else []):
            torch.random.default_generator.manual_seed(seed)
            if device.type == 'cuda':
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed)
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def should_evaluate(epoch, epochs, interval):
    return epoch % interval == 0 or epoch == epochs


def evaluate_checkpoint(model, test_loader, objective, device, evaluator, writer, epoch, args):
    from utils import unpack_data_cubIC
    with evaluation_rng(args.eval_seed, device), torch.no_grad():
        model.eval()
        data = unpack_data_cubIC(next(iter(test_loader)), device=device)
        grids = model.self_and_cross_modal_generation(data, num=min(10, len(data[0])), N=1)
        for source in range(2):
            for target in range(2):
                writer.add_image(f'Cross_Generation/m{source}/m{target}', grids[source][target], epoch)
        writer.add_scalar('PCSP/prototype_weight', model.prototype_weight(epoch), epoch)
        writer.add_scalar('PCSP/prototypes_initialized', float(model.prototype_initialized), epoch)
        for modality, grid in enumerate(model.generate_unconditional(N=100)):
            writer.add_image(f'Generations/m{modality}', grid, epoch)
        evaluator.evaluate(model, epoch, writer)
    return None


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.seed is None:
        args.seed = random.SystemRandom().randrange(1, 2**32 - 1)
        print('No seed supplied; generated random seed:', args.seed)
    if args.obj != 'elbo' or args.K != 1:
        parser.error('The controlled CUB comparison requires --obj elbo --K 1')
    if args.epochs <= args.warmup_epochs or min(args.batch_size, args.eval_batch_size, args.eval_interval,
                                                args.epochs, args.prototypes_z, args.prototype_batches,
                                                args.transition_epochs, args.kid_subsets) < 1:
        parser.error('Require positive sizes and epochs > warmup_epochs')
    if not 0.0 <= args.prototype_momentum < 1.0:
        parser.error('prototype-momentum must be in [0,1)')
    if args.clip_grad_norm < 0.0:
        parser.error('clip-grad-norm must be non-negative')
    if args.eval_control_permutations < 2 or not 1 <= args.tb_sample_count <= 2933:
        parser.error('Require eval-control-permutations >= 2 and 1 <= tb-sample-count <= 2933')
    if args.eval_limit != 2933 or not 2 <= args.kid_subset_size <= 2933:
        parser.error('CUB evaluation requires all 2933 fixed test pairs')
    try:
        device = resolve_device(args.device)
    except ValueError as error:
        parser.error(str(error))
    resolve_input_paths(args)

    from torch.utils.tensorboard import SummaryWriter
    from models import PCSP_CUB
    from objectives import m_pcsp_elbo
    from utils import Logger, Timer, save_model_light, unpack_data_cubIC

    args.latent_dim_u = args.latent_dim_w + args.latent_dim_z
    torch.backends.cudnn.benchmark = device.type == 'cuda'
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    model = PCSP_CUB(args, device).to(device)
    run_id = f'{args.latent_dim_w}_{args.latent_dim_z}_{args.beta}_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    run_path = Path(args.outputdir) / model.modelName / 'checkpoints' / run_id
    run_path.mkdir(parents=True, exist_ok=False)
    original_stdout = sys.stdout
    logger = Logger(str(run_path / 'run.log'))
    sys.stdout = logger
    writer = evaluator = None
    try:
        print('Device:', device)
        print('Run:', run_path)
        (run_path / 'args.json').write_text(json.dumps(vars(args), indent=2) + '\n', encoding='utf-8')
        torch.save(args, run_path / 'args.rar')
        writer = SummaryWriter(log_dir=str(run_path / 'tensorboard'))
        writer.add_text('Configuration/args', json.dumps(vars(args), indent=2), 0)
        writer.add_text('Configuration/algorithm',
                        'PCSP shared prototype-conditioned p(z|c); 40 prototypes; standard-prior warmup; '
                        'nearest-prototype assignment; epoch KMeans center updates; no private prototypes', 0)
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, amsgrad=True)
        train_loader, test_loader = model.getDataLoaders(args.batch_size, device=device)
        from evaluation import CUBEvaluation
        with evaluation_rng(args.eval_seed, device):
            evaluator = CUBEvaluation(args, run_path, model.test_sentences)
            evaluator.log_reference(writer)

        with Timer('PCSP-MVAE CUB'):
            for epoch in range(1, args.epochs + 1):
                model.train()
                model.set_epoch(epoch)
                if epoch == args.warmup_epochs:
                    # Match the PolyMNIST PCSP order: initialize centers after
                    # the standard-prior warm-up, before this epoch's updates.
                    init_indices = set(random.sample(range(len(train_loader)),
                                                      min(args.prototype_batches, len(train_loader))))
                    init_features = []
                    with torch.no_grad():
                        for iteration, batch in enumerate(train_loader):
                            if iteration not in init_indices:
                                continue
                            data = unpack_data_cubIC(batch, device=device)
                            _, _, _, _, features = model(data, K=1)
                            init_features.append(torch.stack(features, dim=0).mean(0).cpu())
                    if not init_features:
                        raise RuntimeError('No CUB features collected for PCSP prototype initialization')
                    model.initialize_prototypes(torch.cat(init_features, dim=0))
                    print(f'Initialized {args.prototypes_z} shared prototypes from '
                          f'{sum(len(x) for x in init_features)} features before epoch {epoch}')

                indices = set(np.random.choice(len(train_loader), min(args.prototype_batches, len(train_loader)),
                                               replace=False).tolist())
                total_loss = 0.0
                for iteration, batch in enumerate(train_loader):
                    data = unpack_data_cubIC(batch, device=device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = -m_pcsp_elbo(model, data, epoch=epoch, K=1, test=False)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Non-finite training loss at epoch {epoch}, batch {iteration}')
                    loss.backward()
                    if args.clip_grad_norm > 0.0:
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            model.parameters(), args.clip_grad_norm, error_if_nonfinite=True)
                    optimizer.step()
                    total_loss += loss.item()
                    if epoch >= args.warmup_epochs and iteration in indices:
                        # Reuse the shared pre-head features computed in this
                        # PCSP forward pass, before any extra evaluation pass.
                        model.accumulate_out_zs(model._last_shared_features)
                    if args.print_freq > 0 and iteration % args.print_freq == 0:
                        print(f'iteration {iteration:04d}: loss: {loss.item()/len(data[0]):.3f}')

                if epoch >= args.warmup_epochs:
                    model.epoch_end_update_prototypes(momentum=args.prototype_momentum)
                train_loss = total_loss / len(train_loader.dataset)
                writer.add_scalar('Loss/train', train_loss, epoch)
                writer.add_scalar('PCSP/prototype_weight', model.prototype_weight(epoch), epoch)
                writer.add_scalar('PCSP/prototypes_initialized', float(model.prototype_initialized), epoch)
                print(f'====> Epoch: {epoch:03d} Train loss: {train_loss:.4f}')
                if not should_evaluate(epoch, args.epochs, args.eval_interval):
                    writer.flush(); logger.flush(); continue
                save_model_light(model, str(run_path / f'model_{epoch}.rar'))
                evaluate_checkpoint(model, test_loader, m_pcsp_elbo, device, evaluator, writer, epoch, args)
                writer.flush(); logger.flush()
    finally:
        if evaluator is not None: evaluator.close()
        if writer is not None: writer.close()
        sys.stdout = original_stdout
        logger.flush(); logger.log.close()


if __name__ == '__main__':
    main()
