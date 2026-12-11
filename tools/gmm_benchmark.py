"""Benchmark GMM inference on cached object-query features.

Compares the GMM log density on the CPU (as computed by gmm_fit.py and the detector's
GMM coders) with the same computation on the GPU, eager and with a CUDA graph.
Uses features_cache.pt (created by gmm_fit.py / nf_fit.py) located next to the GMM checkpoint.

Usage:
  python tools/gmm_benchmark.py <work_dir>/train_gmm_data_0.01.pt [--batch-size 300]
"""
import argparse
import os
import time

import torch


def parse_args():
    parser = argparse.ArgumentParser(description='Benchmark GMM inference')
    parser.add_argument('gmm_model_path', help='GMM checkpoint (train_gmm_data_<thr>.pt)')
    parser.add_argument('--batch-size', type=int, default=300, help='objects per batch (PETR/SECOND: max 300 per frame)')
    parser.add_argument('--iters', type=int, default=500, help='number of timed batches')
    return parser.parse_args()


def benchmark(fn, x, iters, cuda_graph=False):
    """Mean / std time per batch in ms, optionally replaying fn(x) as a CUDA graph."""
    cuda = x.is_cuda
    for _ in range(3):
        fn(x)
    run = lambda: fn(x)  # noqa: E731
    if cuda_graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(x)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn(x)
        run = graph.replay

    times = []
    for _ in range(iters):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        run()
        if cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    times = torch.tensor(times)
    return times.mean().item(), times.std().item()


@torch.no_grad()
def main():
    args = parse_args()
    gmm_data = torch.load(args.gmm_model_path, map_location='cpu', weights_only=False)
    gmm_cpu, prior_cpu = gmm_data['gmm'], gmm_data['prior_log_prob']
    min_lp, max_lp = float(gmm_data['min_log_prob']), float(gmm_data['max_log_prob'])
    # Same distribution on the GPU (reuse the stored Cholesky factor, gmm_fit.py may have added jitter)
    gmm_gpu = torch.distributions.MultivariateNormal(gmm_cpu.loc.cuda(), scale_tril=gmm_cpu.scale_tril.cuda(),
                                                     validate_args=False)  # no host sync (CUDA graph capture)
    prior_gpu = prior_cpu.cuda()

    cache = os.path.join(os.path.dirname(args.gmm_model_path), 'features_cache.pt')
    features = torch.load(cache, map_location='cpu', weights_only=False)['val_features']

    def log_density(gmm, prior):
        return lambda x: torch.logsumexp(gmm.log_prob(x[:, None, :]) + prior, dim=-1)

    cpu_fn, gpu_fn = log_density(gmm_cpu, prior_cpu), log_density(gmm_gpu, prior_gpu)
    x_cpu = features[:args.batch_size]
    variants = [('CPU (as in detector)', cpu_fn, x_cpu, False),
                ('GPU eager', gpu_fn, x_cpu.cuda(), False),
                ('GPU + CUDA graph', gpu_fn, x_cpu.cuda(), True)]

    # Correctness on all validation features (normalized density is what the detector uses)
    def normalized(v):
        return ((v.float() - min_lp) / (max_lp - min_lp)).clamp(0, 1)

    reference = torch.cat([cpu_fn(f) for f in features.split(65536)])
    num_params = gmm_cpu.loc.numel() + gmm_cpu.covariance_matrix.numel()
    print(f'GMM: {args.gmm_model_path}')
    print(f'{gmm_cpu.loc.shape[0]} classes, {gmm_cpu.loc.shape[1]}-d features, {num_params:,} parameters')
    print(f'Batch size: {args.batch_size}, timed batches: {args.iters}\n')
    print(f'{"variant":<24}{"ms/batch":>16}{"us/object":>12}{"speedup":>10}{"max |diff| (normalized)":>26}')
    base_ms = None
    for name, fn, inp, graph in variants:
        mean_ms, std_ms = benchmark(fn, inp, args.iters, cuda_graph=graph)
        base_ms = base_ms or mean_ms
        out = torch.cat([fn(f.to(inp.device)).cpu() for f in features.split(65536)])
        diff = (normalized(out) - normalized(reference)).abs().max().item()
        print(f'{name:<24}{mean_ms:>9.3f} ± {std_ms:<5.3f}{mean_ms / args.batch_size * 1000:>11.2f}'
              f'{base_ms / mean_ms:>9.1f}x{diff:>26.2e}')


if __name__ == '__main__':
    main()
