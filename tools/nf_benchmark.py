"""Benchmark Normalizing Flow inference on cached object-query features.

Compares the naive per-class loop (normflows) with the stacked implementation
(projects/PETR/petr/nf_stacked.py); both are run with CUDA graphs. Uses features_cache.pt
(created by nf_fit.py) located next to the NF checkpoint.

Usage:
  python tools/nf_benchmark.py <work_dir>/train_nf_data_0.01.pt [--batch-size 300] [--fp16]
"""
import argparse
import os
import time

import normflows  # noqa: F401 - needed to unpickle the NF models
import torch

from projects.PETR.petr.nf_stacked import StackedNF  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description='Benchmark Normalizing Flow inference')
    parser.add_argument('nf_model_path', help='NF checkpoint (train_nf_data_<thr>.pt)')
    parser.add_argument('--batch-size', type=int, default=300, help='objects per batch (PETR/SECOND: max 300 per frame)')
    parser.add_argument('--fp16', action='store_true', help='also benchmark the stacked flows in FP16')
    parser.add_argument('--iters', type=int, default=500, help='number of timed batches')
    return parser.parse_args()


def benchmark(fn, x, iters):
    """Capture fn(x) in a CUDA graph and return the mean / std time per batch in ms."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn(x)

    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        graph.replay()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    times = torch.tensor(times)
    return times.mean().item(), times.std().item()


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device('cuda')

    nf_data = torch.load(args.nf_model_path, map_location=device, weights_only=False)
    nf_models = [m.to(device).eval() for m in nf_data['nf_models']]
    prior = nf_data['prior_log_prob'].to(device)
    min_lp, max_lp = float(nf_data['min_log_prob']), float(nf_data['max_log_prob'])

    cache = os.path.join(os.path.dirname(args.nf_model_path), 'features_cache.pt')
    features = torch.load(cache, map_location='cpu', weights_only=False)['val_features']
    x = features[:args.batch_size].to(device)

    def loop(x):
        log_probs = torch.stack([m.log_prob(x) for m in nf_models], dim=1)
        return torch.logsumexp(log_probs + prior, dim=-1)

    stacked = StackedNF(nf_models, prior).to(device)
    variants = [('per-class loop (fp32)', loop, x), ('stacked (fp32)', stacked, x)]
    if args.fp16:
        variants.append(('stacked (fp16)', StackedNF(nf_models, prior).to(device, torch.half), x.half()))

    # Correctness on all validation features (normalized density is what the detector uses)
    def normalized(v):
        return ((v.float() - min_lp) / (max_lp - min_lp)).clamp(0, 1)

    reference = torch.cat([loop(f.to(device)) for f in features.split(4096)])
    print(f'NF: {args.nf_model_path}')
    print(f'{len(nf_models)} classes, {stacked.num_layers} coupling layers, '
          f'{sum(p.numel() for m in nf_models for p in m.parameters()):,} parameters')
    print(f'Batch size: {args.batch_size}, timed batches: {args.iters}\n')
    print(f'{"variant":<24}{"ms/batch":>16}{"us/object":>12}{"speedup":>10}{"max |diff| (normalized)":>26}')
    base_ms = None
    for name, fn, inp in variants:
        mean_ms, std_ms = benchmark(fn, inp, args.iters)
        base_ms = base_ms or mean_ms
        dtype = inp.dtype
        out = torch.cat([fn(f.to(device, dtype)) for f in features.split(4096)])
        diff = (normalized(out) - normalized(reference)).abs().max().item()
        print(f'{name:<24}{mean_ms:>9.3f} ± {std_ms:<5.3f}{mean_ms / args.batch_size * 1000:>11.2f}'
              f'{base_ms / mean_ms:>9.1f}x{diff:>26.2e}')


if __name__ == '__main__':
    main()
