import torch.utils.data as Data
import h5py
import numpy as np
import torch

class H5Dataset(Data.Dataset):
    def __init__(self, h5file_path):
        self.h5file_path = h5file_path
        h5f = h5py.File(h5file_path, 'r')
        self.keys = list(h5f['ir_patchs'].keys())
        h5f.close()

    def __len__(self):
        return len(self.keys)
    
    def __getitem__(self, index):
        h5f = h5py.File(self.h5file_path, 'r')
        key = self.keys[index]
        IR = np.array(h5f['ir_patchs'][key])
        VIS = np.array(h5f['vis_patchs'][key])
        h5f.close()
        visible = torch.from_numpy(VIS).float()
        infrared = torch.from_numpy(IR).float()

        if torch.rand(()) < 0.5:
            visible = torch.flip(visible, dims=(-1,))
            infrared = torch.flip(infrared, dims=(-1,))
        if torch.rand(()) < 0.5:
            visible = torch.flip(visible, dims=(-2,))
            infrared = torch.flip(infrared, dims=(-2,))
        rotations = int(torch.randint(0, 4, ()).item())
        visible = torch.rot90(visible, rotations, dims=(-2, -1))
        infrared = torch.rot90(infrared, rotations, dims=(-2, -1))
        return visible, infrared