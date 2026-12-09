"""Expose the existing residual calculation without changing its sum or gradients."""
import types
import torch
import torch.nn.functional as F


def components(block, x, y, xr, yr, common, joined):
    idem = (F.l1_loss(block.soft_meet(x, x), x) + F.l1_loss(block.soft_meet(y, y), y)
            + F.l1_loss(block.soft_join(x, x), x) + F.l1_loss(block.soft_join(y, y), y))
    absorption = (F.l1_loss(block.soft_meet(x, block.soft_join(x, y)), x)
                  + F.l1_loss(block.soft_join(x, block.soft_meet(x, y)), x)
                  + F.l1_loss(block.soft_meet(y, block.soft_join(y, x)), y)
                  + F.l1_loss(block.soft_join(y, block.soft_meet(y, x)), y))
    boundedness = (F.relu(common-x).mean() + F.relu(common-y).mean()
                   + F.relu(xr-joined).mean() + F.relu(yr-joined).mean())
    return dict(idempotency=idem, absorption=absorption, boundedness=boundedness,
                partial_order=F.relu(common-joined).mean())


def attach(model):
    for block in getattr(model, 'experimental_fusion_blocks', []):
        if not hasattr(block, 'lattice_regularization'):
            continue
        def instrumented(self, *args):
            terms = components(self, *args)
            self._diagnostic_terms = terms
            return terms['idempotency'] + terms['absorption'] + terms['boundedness'] + terms['partial_order']
        block.lattice_regularization = types.MethodType(instrumented, block)


def collect(model, output):
    terms = {}
    for block in getattr(model, 'experimental_fusion_blocks', []):
        for k, v in getattr(block, '_diagnostic_terms', {}).items():
            terms.setdefault(k, []).append(v)
        block._diagnostic_terms = {}
    if terms:
        output['lattice_terms'] = {k: torch.stack(v).mean() for k, v in terms.items()}
    return output
