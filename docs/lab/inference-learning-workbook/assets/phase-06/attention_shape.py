"""Observe the CPU backend's SDPA tensor shapes on synthetic inputs, including partial hits."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from unittest.mock import patch

import torch
from sglang.srt.layers.attention import torch_native_backend as native


def example(prefix, suffix, heads=2, dim=16):
    total = prefix + suffix
    q = torch.randn(suffix, heads, dim)
    k = torch.randn(total, heads, dim)
    v = torch.randn(total, heads, dim)
    output = torch.empty_like(q)
    observed = []
    sdpa = native.scaled_dot_product_attention

    def trace(query, keys, values, **kwargs):
        observed.append(dict(query=list(query.shape), key=list(keys.shape),
                             value=list(values.shape), causal=kwargs["is_causal"]))
        return sdpa(query, keys, values, **kwargs)

    # The single-sequence, full-attention branch never reads the runner's pools.
    # Supply all tensors directly and use the original class's sliding-mask helper.
    backend = object.__new__(native.TorchNativeAttnBackend)
    with patch.object(native, "scaled_dot_product_attention", trace):
        backend._run_sdpa_forward_extend(
            query=q, output=output, k_cache=k, v_cache=v, causal=True,
            req_to_token=torch.arange(total).view(1,total),
            req_pool_indices=torch.tensor([0]), seq_lens=torch.tensor([total]),
            extend_prefix_lens=torch.tensor([prefix]), extend_seq_lens=torch.tensor([suffix]))
    # Independently evaluate each suffix row against its valid causal key range.
    rows = torch.arange(prefix,total)[:,None]
    allowed = torch.arange(total)[None,:] <= rows
    scores = torch.einsum("thd,shd->hts", q, k) * (dim ** -0.5)
    weights = scores.masked_fill(~allowed[None,:,:], -torch.inf).softmax(dim=-1)
    reference = torch.einsum("hts,shd->thd", weights, v)
    torch.testing.assert_close(reference, output, atol=1e-5, rtol=1e-5)
    assert len(observed) == 1 and observed[0]["query"][2] == total
    return dict(prefix=prefix, fresh=suffix, input=list(q.shape), sdpa=observed[0],
                returned=list(output.shape), max_abs_error=float((output-reference).abs().max()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    opt = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(41)
    results = {"scope":"SGLang TorchNativeAttnBackend on synthetic CPU float32 tensors",
               "sglang":version("sglang"), "torch":version("torch"),
               "examples":[example(0,8),example(1024,8),example(1032,1)]}
    with opt.output.open("x") as out:
        print(json.dumps(results, indent=2), file=out)
    print(json.dumps(results))
