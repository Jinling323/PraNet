import torch
import torch.nn.functional as F
import numpy as np
import os, argparse
from pathlib import Path
from PIL import Image
from lib.PraNet_Res2Net import PraNet
from utils.dataloader import test_dataset

project_root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--testsize', type=int, default=352, help='testing size')
parser.add_argument('--pth_path', type=str,
                    default=str(project_root / 'snapshots/KvasirSEG/PraNet-19.pth'))
opt = parser.parse_args()

for _data_name in ['Kvasir']:
    data_path = str(project_root / 'data/TestDataset' / _data_name)
    save_path = str(project_root / 'results/PraNet' / _data_name)
    model = PraNet()
    model.load_state_dict(torch.load(opt.pth_path, map_location='cpu', weights_only=True))
    model.cuda()
    model.eval()

    os.makedirs(save_path, exist_ok=True)
    image_root = '{}/images/'.format(data_path)
    gt_root = '{}/masks/'.format(data_path)
    test_loader = test_dataset(image_root, gt_root, opt.testsize)
    if not test_loader.size or len(test_loader.images) != len(test_loader.gts):
        raise ValueError('The test dataset must contain paired images and masks.')
    if any(Path(image).stem != Path(mask).stem
           for image, mask in zip(test_loader.images, test_loader.gts)):
        raise ValueError('Test image and mask filenames do not match.')

    for i in range(test_loader.size):
        image, gt, name = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()

        with torch.no_grad():
            res5, res4, res3, res2 = model(image)
        res = res2
        res = F.interpolate(res, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().detach().cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        # Match scipy.misc.imsave's scaling of floating-point maps to 8-bit PNG.
        value_range = float(res.max() - res.min())
        scale = 255.0 / (value_range if value_range != 0 else 1.0)
        pixels = np.clip((res - res.min()) * scale, 0, 255)
        Image.fromarray((pixels + 0.5).astype(np.uint8)).save(os.path.join(save_path, name))

    print('Saved {} prediction maps to {}'.format(test_loader.size, save_path))
