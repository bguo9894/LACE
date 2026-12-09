"""Read only clean sharp references, reproducing native float32/255 conversion."""
import bisect
import os
from pathlib import Path
import h5py
import numpy as np
import torch


class CleanGTReader:
    def __init__(self, args):
        kw = args.get('dataset_kwargs', {})
        if kw.get('transforms') or kw.get('noise_kwargs') or kw.get('hot_pixel_kwargs') or kw.get('crop_size') is not None:
            raise ValueError('Direct GT requires full-resolution, unaugmented validation')
        self.skip = kw.get('skip_size', 15)
        self.paths = [Path(x.strip()) for x in Path(args['data_file_deblur']).read_text().splitlines() if x.strip()]
        self.ends, total = [], 0
        for p in self.paths:
            with h5py.File(p, 'r') as h:
                total += int(h.attrs['num_imgs'])-self.skip
                if not all(k in h for k in ('gt_images', 'vis_images')):
                    raise ValueError('Missing clean references')
            self.ends.append(total)
        self.handles, self.pid = {}, os.getpid()

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.pid != os.getpid():
            raise RuntimeError('GT handles cannot cross processes')
        s = bisect.bisect_right(self.ends, index)
        local = index-(self.ends[s-1] if s else 0)+self.skip
        if s not in self.handles:
            self.handles[s] = h5py.File(self.paths[s], 'r')
        h = self.handles[s];name = 'image%09d' % local
        def read(group):
            return torch.from_numpy(np.squeeze(h[group][name][:])).float().unsqueeze(0)/255
        return dict(sharp_vis_frame=read('vis_images'), sharp_frame=read('gt_images'))

    def close(self):
        for h in self.handles.values():
            h.close()
        self.handles = {}
