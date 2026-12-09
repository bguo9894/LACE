"""Fail closed if native EVIF's internal MI exception handler returned zeros."""

def attach(model):
    def check(module, inputs, output):
        expected = inputs[0].shape[0]*200  # Original MI_Maximization_reg sample count.
        if output['latent_loss'].numel()!=expected or tuple(output['dist'].shape)!=(expected,1):
            raise RuntimeError('EVIF MI maximization returned its internal fallback; aborting')
    for key in ('mi_maximizers_inf','mi_maximizers_vis'):
        for module in getattr(model,key,[]):
            module.register_forward_hook(check)
