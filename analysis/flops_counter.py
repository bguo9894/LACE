"""Operator-aware FLOPs and active/raw parameter breakdown (pure PyTorch, no torchvision required at import)."""
from collections import defaultdict
import copy
import re
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode

UPSTREAM_MODULES = (
    "model_evt_rec",
    "efnet",
    "forward_rnn_encoder",
    "backward_rnn_encoder",
    "CTCA_evt_rec_evt_deblur",
)
SHARED_FUSION_MODULES = (
    "fusion_enc_vis",
    "fusion_enc_inf",
    "align_dws_conv_inf",
    "align_dws_conv_vis",
    "fusion_dec",
)
FUSION_OP_MODULES = (
    "fusion_transformers",
    "experimental_fusion_blocks",
)
EVIF_MI_MIN_MODULES = ("mi_minimizers",)
EVIF_MI_MAX_MODULES = ("mi_maximizers_inf", "mi_maximizers_vis")
EVIF_MI_MODULES = EVIF_MI_MIN_MODULES + EVIF_MI_MAX_MODULES

HEAVY_OP_EXACT_TOKENS = frozenset({"mm", "addmm", "bmm", "matmul", "linear", "sdpa"})
HEAVY_OP_PREFIXES = ("conv", "deform", "attention", "scaled_dot_product")


def deform_conv2d_flops_formula(
    input_shape,
    weight_shape,
    output_shape,
    groups=1,
    has_mask=False,
    has_bias=False,
):
    """
    Exact FLOPs formula for 2D modulated/unmodulated deformable convolution.

    Conventions (2 FLOPs per MAC):
    - conv_flops: 2 * N * C_out * H_out * W_out * (C_in // groups) * kH * kW
    - bilinear_flops: 8 * N * C_in * H_out * W_out * kH * kW
      (4-corner bilinear interpolation per sampled input element ≈ 4 MACs = 8 FLOPs)
    - mask_flops: N * C_in * H_out * W_out * kH * kW if has_mask else 0
    - bias_flops: N * C_out * H_out * W_out if has_bias else 0
    """
    n, c_in, _, _ = map(int, input_shape)
    c_out, c_in_per_group, kh, kw = map(int, weight_shape)
    _, _, h_out, w_out = map(int, output_shape)
    groups = max(1, int(groups or (c_in // max(1, c_in_per_group))))
    eff_c_in = c_in // groups

    spatial_out = n * h_out * w_out
    kernel_elems = kh * kw
    conv_flops = 2 * spatial_out * c_out * eff_c_in * kernel_elems
    bilinear_flops = 8 * spatial_out * c_in * kernel_elems
    mask_flops = (spatial_out * c_in * kernel_elems) if has_mask else 0
    bias_flops = (spatial_out * c_out) if has_bias else 0
    total_flops = conv_flops + bilinear_flops + mask_flops + bias_flops
    return {
        "conv_flops": int(conv_flops),
        "bilinear_flops": int(bilinear_flops),
        "mask_flops": int(mask_flops),
        "bias_flops": int(bias_flops),
        "total_flops": int(total_flops),
    }


def _torchvision_deform_conv2d_flop(
    input_shape,
    weight_shape,
    _offset_shape=None,
    _mask_shape=None,
    bias_shape=None,
    _stride_h=1,
    _stride_w=1,
    _pad_h=0,
    _pad_w=0,
    _dilation_h=1,
    _dilation_w=1,
    n_weight_grps=1,
    _n_offset_grps=1,
    use_mask=False,
    *args,
    out_shape=None,
    **kwargs,
):
    if out_shape is None or input_shape is None or weight_shape is None:
        return 0
    groups = n_weight_grps if isinstance(n_weight_grps, int) and n_weight_grps > 0 else 1
    has_bias = isinstance(bias_shape, (tuple, list)) and len(bias_shape) > 0 and int(bias_shape[0]) > 0
    return deform_conv2d_flops_formula(
        input_shape=input_shape,
        weight_shape=weight_shape,
        output_shape=out_shape,
        groups=groups,
        has_mask=bool(use_mask),
        has_bias=has_bias,
    )["total_flops"]


def build_custom_flop_mapping(extra_mapping=None):
    """Build FlopCounterMode custom_mapping with torchvision.deform_conv2d when available."""
    mapping = {}
    try:
        import torchvision  # noqa: F401
        if hasattr(torch.ops, "torchvision") and hasattr(torch.ops.torchvision, "deform_conv2d"):
            pkt = torch.ops.torchvision.deform_conv2d
            mapping[pkt] = _torchvision_deform_conv2d_flop
            if hasattr(pkt, "default"):
                mapping[pkt.default] = _torchvision_deform_conv2d_flop
    except Exception:
        pass

    if extra_mapping:
        for op, fn in extra_mapping.items():
            mapping[op] = fn
            if hasattr(op, "_overloadpacket"):
                mapping[op._overloadpacket] = fn
    return mapping


class _LeafOpAuditMode(TorchDispatchMode):
    """Audit leaf ATen / custom operators actually dispatched inside FlopCounterMode."""

    def __init__(self, flop_registry):
        super().__init__()
        self.flop_registry = flop_registry
        self.leaf_ops = defaultdict(int)
        self.unhandled_ops = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs if kwargs is not None else {}
        pkt = getattr(func, "_overloadpacket", func)
        name = str(pkt)
        self.leaf_ops[name] += 1
        if pkt not in self.flop_registry and func not in self.flop_registry:
            self.unhandled_ops.add(name)
        return func(*args, **kwargs)


def _is_heavy_op_name(op_name):
    lowered = op_name.lower()
    if any(skip in lowered for skip in ("convolution_backward", "_assert", "layout", "stride")):
        return False
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", lowered) if tok]
    return any(tok in HEAVY_OP_EXACT_TOKENS or tok.startswith(HEAVY_OP_PREFIXES) for tok in tokens)


def _snapshot_module_flops(flop_counts_dict):
    return {mod: sum(int(v) for v in ops.values()) for mod, ops in flop_counts_dict.items()}


def _sum_attr_prefix(module_flops, root_name, attr_name):
    """
    Sum FLOPs under `<root>.<attr>` recursively across the ModuleTracker key trie.

    When a module is invoked both via `__call__` (e.g. `transformers(...)`) and via
    a bypassed helper method (e.g. `transformers.fuse(...)`), `ModuleTracker` omits
    the bypassed call from `prefix` itself while still attributing child calls under
    `<prefix>.*`. Taking `max(self_flops, sum(direct_children_totals))` recovers exact totals.
    """
    prefix = f"{root_name}.{attr_name}"
    present = sorted(
        (k for k in module_flops if k == prefix or k.startswith(prefix + ".")),
        key=len,
    )
    if not present:
        return 0

    nodes = set(present)
    nodes.add(prefix)
    children = defaultdict(list)
    for k in sorted(nodes, key=len):
        if k == prefix:
            continue
        cur = k
        parent = prefix
        while "." in cur:
            cand = cur.rsplit(".", 1)[0]
            if len(cand) < len(prefix):
                break
            if cand in nodes:
                parent = cand
                break
            cur = cand
        children[parent].append(k)

    def _subtree_total(node):
        child_sum = sum(_subtree_total(c) for c in children.get(node, ()))
        return max(int(module_flops.get(node, 0)), child_sum)

    return _subtree_total(prefix)


def count_model_flops(model, inputs, extra_mapping=None):
    """Run model forward pass with no_grad and audit all FLOPs + unhandled heavy ops."""
    custom_mapping = build_custom_flop_mapping(extra_mapping)
    fc = FlopCounterMode(depth=16, display=False, custom_mapping=custom_mapping)
    audit = _LeafOpAuditMode(fc.flop_registry)

    pre_dec_snapshot = {}
    hook_handle = None
    if hasattr(model, "fusion_dec") and isinstance(model.fusion_dec, torch.nn.Module):
        def _on_fusion_dec(_mod, _inp, _out):
            pre_dec_snapshot["module_flops"] = _snapshot_module_flops(fc.get_flop_counts())
            pre_dec_snapshot["total_flops"] = int(fc.get_total_flops())

        hook_handle = model.fusion_dec.register_forward_hook(_on_fusion_dec)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), audit, fc:
            _ = model(*inputs)
    finally:
        if hook_handle is not None:
            hook_handle.remove()
        model.train(was_training)

    raw_counts = fc.get_flop_counts()
    total_flops = int(fc.get_total_flops())
    per_module_flops = _snapshot_module_flops(raw_counts)
    per_op_flops = {str(op): int(val) for op, val in raw_counts.get("Global", {}).items()}
    unhandled_heavy_ops = sorted(op for op in audit.unhandled_ops if _is_heavy_op_name(op))

    if "total_flops" in pre_dec_snapshot:
        flops_through_decoder = pre_dec_snapshot["total_flops"]
        pre_decoder_module_flops = pre_dec_snapshot["module_flops"]
    else:
        flops_through_decoder = total_flops
        pre_decoder_module_flops = copy.deepcopy(per_module_flops)

    return {
        "total_flops": total_flops,
        "flops_through_decoder": int(flops_through_decoder),
        "per_module_flops": per_module_flops,
        "pre_decoder_module_flops": pre_decoder_module_flops,
        "per_op_flops": per_op_flops,
        "leaf_ops": dict(sorted(audit.leaf_ops.items())),
        "unhandled_heavy_ops": unhandled_heavy_ops,
    }


def _unique_param_count(modules):
    seen = set()
    total = 0
    for mod in modules:
        if not isinstance(mod, torch.nn.Module):
            continue
        for p in mod.parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                total += int(p.numel())
    return total


def summarize_model_params_and_flops(model, inputs, extra_mapping=None):
    """
    Separate active vs. raw parameters and inference-essential vs. MI-loss-only FLOPs.

    `ExperimentalFusionModel` inherits dead EVIF submodules (`fusion_transformers`,
    `mi_minimizers`, `mi_maximizers_*`) that are neither in `fusion_trainable_modules()`
    nor executed in `forward()`. `Full_fusion_model.forward()` also executes post-decoder
    `mi_maximizers_*` and a second encoder pass on `fused_img` after `fusion_dec`.
    """
    raw_module_params = _unique_param_count([model])
    upstream_mods = [getattr(model, k) for k in UPSTREAM_MODULES if hasattr(model, k)]

    if hasattr(model, "fusion_trainable_modules"):
        fusion_mods = list(model.fusion_trainable_modules())
    else:
        fusion_mods = [m for k, m in model.named_children() if k not in UPSTREAM_MODULES]

    fusion_ids = {id(m) for m in fusion_mods}
    named_children = dict(model.named_children())

    def _active_named(names):
        return [named_children[n] for n in names if n in named_children and id(named_children[n]) in fusion_ids]

    upstream_params = _unique_param_count(upstream_mods)
    shared_mods = _active_named(SHARED_FUSION_MODULES)
    op_mods = _active_named(FUSION_OP_MODULES)
    mi_mods = _active_named(EVIF_MI_MODULES)

    shared_enc_dec_align_params = _unique_param_count(shared_mods)
    fusion_operator_params = _unique_param_count(op_mods)
    evif_mi_loss_only_params = _unique_param_count(mi_mods)
    active_fusion_params = _unique_param_count(fusion_mods)
    other_active_fusion_params = max(
        0,
        active_fusion_params - _unique_param_count(shared_mods + op_mods + mi_mods),
    )
    active_total_params = _unique_param_count(upstream_mods + fusion_mods)

    flop_res = count_model_flops(model, inputs, extra_mapping=extra_mapping)
    root_name = type(model).__name__
    pre_mod = flop_res["pre_decoder_module_flops"]
    full_mod = flop_res["per_module_flops"]

    upstream_flops = sum(_sum_attr_prefix(pre_mod, root_name, k) for k in UPSTREAM_MODULES if k in named_children)
    shared_flops = sum(_sum_attr_prefix(pre_mod, root_name, k) for k in SHARED_FUSION_MODULES if k in named_children)
    fusion_op_flops = sum(_sum_attr_prefix(pre_mod, root_name, k) for k in FUSION_OP_MODULES if k in named_children)
    evif_mi_min_flops = sum(_sum_attr_prefix(pre_mod, root_name, k) for k in EVIF_MI_MIN_MODULES if k in named_children)
    evif_post_decoder_mi_max_flops = max(0, flop_res["total_flops"] - flop_res["flops_through_decoder"])
    inference_essential_flops = flop_res["flops_through_decoder"]
    total_flops = flop_res["total_flops"]
    other_inf_flops = max(
        0,
        inference_essential_flops - (upstream_flops + shared_flops + fusion_op_flops + evif_mi_min_flops),
    )

    to_gflops = lambda x: round(float(x) / 1e9, 6)
    return {
        "arch": root_name,
        "params": {
            "active_total_params": active_total_params,
            "raw_module_params": raw_module_params,
            "unused_inherited_params": raw_module_params - active_total_params,
            "upstream_params": upstream_params,
            "active_fusion_params": active_fusion_params,
            "shared_enc_dec_align_params": shared_enc_dec_align_params,
            "fusion_operator_params": fusion_operator_params,
            "evif_mi_loss_only_params": evif_mi_loss_only_params,
            "other_active_fusion_params": other_active_fusion_params,
        },
        "flops": {
            "total_forward_flops": total_flops,
            "inference_essential_flops": inference_essential_flops,
            "upstream_task1_task2_flops": upstream_flops,
            "shared_enc_dec_align_flops": shared_flops,
            "fusion_operator_flops": fusion_op_flops,
            "evif_mi_min_flops": evif_mi_min_flops,
            "evif_post_decoder_mi_max_flops": evif_post_decoder_mi_max_flops,
            "other_inference_flops": other_inf_flops,
            "total_forward_gflops": to_gflops(total_flops),
            "inference_essential_gflops": to_gflops(inference_essential_flops),
            "upstream_task1_task2_gflops": to_gflops(upstream_flops),
            "shared_enc_dec_align_gflops": to_gflops(shared_flops),
            "fusion_operator_gflops": to_gflops(fusion_op_flops),
            "evif_mi_min_gflops": to_gflops(evif_mi_min_flops),
            "evif_post_decoder_mi_max_gflops": to_gflops(evif_post_decoder_mi_max_flops),
            "other_inference_gflops": to_gflops(other_inf_flops),
        },
        "full_module_flops_gflops": {
            k: to_gflops(_sum_attr_prefix(full_mod, root_name, k)) for k in named_children
        },
        "unhandled_heavy_ops": flop_res["unhandled_heavy_ops"],
        "leaf_ops": flop_res["leaf_ops"],
    }
