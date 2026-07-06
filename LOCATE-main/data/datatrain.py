import os
import torch
import random
import numpy as np
import cv2
from PIL import Image
from torch.utils import data
from torchvision import transforms

from data.synth_occlusion import OcclusionSynthesizer


class TrainData(data.Dataset):
    def __init__(self, exocentric_root, egocentric_root, resize_size=256, crop_size=224, divide="Seen"):

        self.exocentric_root = exocentric_root
        self.egocentric_root = egocentric_root

        self.image_list = []
        self.exo_image_list = []
        self.resize_size = resize_size
        self.crop_size = crop_size
        if divide == "Seen":
            self.aff_list = ['beat', "boxing", "brush_with", "carry", "catch", "cut", "cut_with", "drag", 'drink_with',
                             "eat", "hit", "hold", "jump", "kick", "lie_on", "lift", "look_out", "open", "pack", "peel",
                             "pick_up", "pour", "push", "ride", "sip", "sit_on", "stick", "stir", "swing", "take_photo",
                             "talk_on", "text_on", "throw", "type_on", "wash", "write"]
            self.obj_list = ['apple', 'axe', 'badminton_racket', 'banana', 'baseball', 'baseball_bat',
                             'basketball', 'bed', 'bench', 'bicycle', 'binoculars', 'book', 'bottle',
                             'bowl', 'broccoli', 'camera', 'carrot', 'cell_phone', 'chair', 'couch',
                             'cup', 'discus', 'drum', 'fork', 'frisbee', 'golf_clubs', 'hammer', 'hot_dog',
                             'javelin', 'keyboard', 'knife', 'laptop', 'microwave', 'motorcycle', 'orange',
                             'oven', 'pen', 'punching_bag', 'refrigerator', 'rugby_ball', 'scissors',
                             'skateboard', 'skis', 'snowboard', 'soccer_ball', 'suitcase', 'surfboard',
                             'tennis_racket', 'toothbrush', 'wine_glass']
        else:
            self.aff_list = ["carry", "catch", "cut", "cut_with", 'drink_with',
                             "eat", "hit", "hold", "jump", "kick", "lie_on", "open", "peel",
                             "pick_up", "pour", "push", "ride", "sip", "sit_on", "stick",
                             "swing", "take_photo", "throw", "type_on", "wash"]
            self.obj_list = ['apple', 'axe', 'badminton_racket', 'banana', 'baseball', 'baseball_bat',
                             'basketball', 'bed', 'bench', 'bicycle', 'binoculars', 'book', 'bottle',
                             'bowl', 'broccoli', 'camera', 'carrot', 'cell_phone', 'chair', 'couch',
                             'cup', 'discus', 'drum', 'fork', 'frisbee', 'golf_clubs', 'hammer', 'hot_dog',
                             'javelin', 'keyboard', 'knife', 'laptop', 'microwave', 'motorcycle', 'orange',
                             'oven', 'pen', 'punching_bag', 'refrigerator', 'rugby_ball', 'scissors',
                             'skateboard', 'skis', 'snowboard', 'soccer_ball', 'suitcase', 'surfboard',
                             'tennis_racket', 'toothbrush', 'wine_glass']

        self.transform = transforms.Compose([
            transforms.Resize(resize_size),
            transforms.RandomCrop(crop_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406),
                                 std=(0.229, 0.224, 0.225))])

        # image list for egocentric images
        files = os.listdir(self.exocentric_root)
        for file in files:
            file_path = os.path.join(self.exocentric_root, file)
            obj_files = os.listdir(file_path)
            for obj_file in obj_files:
                obj_file_path = os.path.join(file_path, obj_file)
                images = os.listdir(obj_file_path)
                for img in images:
                    img_path = os.path.join(obj_file_path, img)
                    self.image_list.append(img_path)

        # multiple affordance labels for exo-centric samples

    def __getitem__(self, item):

        # load egocentric image
        exocentric_image_path = self.image_list[item]
        names = exocentric_image_path.split("/")
        aff_name, object = names[-3], names[-2]
        exocentric_image = self.load_img(exocentric_image_path)
        aff_label = self.aff_list.index(aff_name)

        ego_path = os.path.join(self.egocentric_root, aff_name, object)
        obj_images = os.listdir(ego_path)
        idx = random.randint(0, len(obj_images) - 1)
        egocentric_image_path = os.path.join(ego_path, obj_images[idx])
        egocentric_image = self.load_img(egocentric_image_path)

        # pick one available affordance, and then choose & load exo-centric images
        num_exo = 3
        exo_dir = os.path.dirname(exocentric_image_path)
        exocentrics = os.listdir(exo_dir)
        exo_img_name = [os.path.basename(exocentric_image_path)]
        exocentric_images = [exocentric_image]
        # exocentric_labels = []

        if len(exocentrics) > num_exo:
            for i in range(num_exo - 1):
                exo_img_ = random.choice(exocentrics)
                while exo_img_ in exo_img_name:
                    exo_img_ = random.choice(exocentrics)
                exo_img_name.append(exo_img_)
                tmp_exo = self.load_img(os.path.join(exo_dir, exo_img_))
                exocentric_images.append(tmp_exo)
        else:
            for i in range(num_exo - 1):
                exo_img_ = random.choice(exocentrics)
                # while exo_img_ in exo_img_name:
                #     exo_img_ = random.choice(exocentrics)
                exo_img_name.append(exo_img_)
                tmp_exo = self.load_img(os.path.join(exo_dir, exo_img_))
                exocentric_images.append(tmp_exo)

        exocentric_images = torch.stack(exocentric_images, dim=0)  # n x 3 x 224 x 224

        return exocentric_images, egocentric_image, aff_label

    def load_img(self, path):
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        return img

    def __len__(self):

        return len(self.image_list)


# ============================================================================ #
#  遮挡训练数据集(设计方案 §4.3)
#  按 amodal 伪标签索引 ego → 在线合成遮挡 → 产出:
#    exo[3,3,224,224] | ego_dino[3,224,224](遮挡图,ImageNet归一化) | aff_label
#    ego_sam[3,1024,1024](遮挡图,0-255,SAM用) | amodal[1,64,64] | hidden[1,64,64]
#  输入永远是"遮挡图"(DINO与SAM同源);GT是完整 amodal;hidden 只给 loss 加权。
# ============================================================================ #
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


class TrainDataOcc(data.Dataset):
    def __init__(self, exocentric_root, egocentric_root, amodal_root,
                 resize_size=256, crop_size=224, sam_size=1024, out_size=64,
                 divide="Seen", num_exo=3,
                 iou_range=(0.2, 0.7), same_cat_prob=0.0, feather=True):
        self.exocentric_root = exocentric_root
        self.egocentric_root = egocentric_root
        self.amodal_root = amodal_root
        self.resize_size = resize_size
        self.crop_size = crop_size
        self.sam_size = sam_size
        self.out_size = out_size
        self.num_exo = num_exo
        self.same_cat_prob = same_cat_prob

        if divide == "Seen":
            self.aff_list = ['beat', "boxing", "brush_with", "carry", "catch", "cut", "cut_with", "drag",
                             'drink_with', "eat", "hit", "hold", "jump", "kick", "lie_on", "lift", "look_out",
                             "open", "pack", "peel", "pick_up", "pour", "push", "ride", "sip", "sit_on", "stick",
                             "stir", "swing", "take_photo", "talk_on", "text_on", "throw", "type_on", "wash", "write"]
        else:
            self.aff_list = ["carry", "catch", "cut", "cut_with", 'drink_with', "eat", "hit", "hold", "jump",
                             "kick", "lie_on", "open", "peel", "pick_up", "pour", "push", "ride", "sip", "sit_on",
                             "stick", "swing", "take_photo", "throw", "type_on", "wash"]

        # 只索引"有 amodal 伪标签"的 ego(QC 丢弃的不参与)
        self.samples = []            # (aff, obj, name)
        self.by_aff = {}             # aff -> list[idx]  用于同类诱饵采样
        for aff in sorted(os.listdir(amodal_root)):
            aff_dir = os.path.join(amodal_root, aff)
            if not os.path.isdir(aff_dir) or aff not in self.aff_list:
                continue
            for obj in sorted(os.listdir(aff_dir)):
                for png in os.listdir(os.path.join(aff_dir, obj)):
                    if not png.endswith(".png"):
                        continue
                    name = png[:-4]
                    ego_jpg = os.path.join(egocentric_root, aff, obj, name + ".jpg")
                    if not os.path.exists(ego_jpg):
                        continue
                    self.by_aff.setdefault(aff, []).append(len(self.samples))
                    self.samples.append((aff, obj, name))

        self.exo_tf = transforms.Compose([
            transforms.Resize(resize_size), transforms.RandomCrop(crop_size),
            transforms.RandomHorizontalFlip(), transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
        self.syn = OcclusionSynthesizer(iou_range=iou_range, feather=feather)

    def __len__(self):
        return len(self.samples)

    # --- 图/掩码联动的几何变换(resize→randomcrop→hflip) --- #
    def _geo(self, img, amodal):
        S, C = self.resize_size, self.crop_size
        img = cv2.resize(img, (S, S), interpolation=cv2.INTER_LINEAR)
        amodal = cv2.resize(amodal, (S, S), interpolation=cv2.INTER_NEAREST)
        x0 = random.randint(0, S - C); y0 = random.randint(0, S - C)
        img = img[y0:y0 + C, x0:x0 + C]
        amodal = amodal[y0:y0 + C, x0:x0 + C]
        if random.random() < 0.5:
            img = img[:, ::-1].copy(); amodal = amodal[:, ::-1].copy()
        return img, amodal

    def _sample_same_cat_occluder(self, aff, self_idx):
        """从同类(相同 aff)另一样本裁其 amodal 区域当诱饵遮挡物(§3.3)。"""
        cands = [i for i in self.by_aff.get(aff, []) if i != self_idx]
        if not cands:
            return None
        a2, o2, n2 = self.samples[random.choice(cands)]
        img2 = np.array(Image.open(os.path.join(self.egocentric_root, a2, o2, n2 + ".jpg")).convert("RGB"))
        m2 = cv2.imread(os.path.join(self.amodal_root, a2, o2, n2 + ".png"), cv2.IMREAD_GRAYSCALE)
        if m2 is None:
            return None
        m2 = (cv2.resize(m2, (img2.shape[1], img2.shape[0]), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
        ys, xs = np.where(m2)
        if len(ys) < 16:
            return None
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        return img2[y0:y1, x0:x1].copy(), m2[y0:y1, x0:x1].copy()

    def _to_tensors(self, ego_occ, amodal, hidden):
        # DINO 输入(224,ImageNet 归一化)
        d = ego_occ.astype(np.float32) / 255.0
        d = (d - IMAGENET_MEAN) / IMAGENET_STD
        ego_dino = torch.from_numpy(d.transpose(2, 0, 1)).float()
        # SAM 输入(1024,0-255)
        s = cv2.resize(ego_occ, (self.sam_size, self.sam_size), interpolation=cv2.INTER_LINEAR)
        ego_sam = torch.from_numpy(s.transpose(2, 0, 1).astype(np.float32))
        # 目标(64)
        am = cv2.resize(amodal, (self.out_size, self.out_size), interpolation=cv2.INTER_NEAREST)
        hd = cv2.resize(hidden, (self.out_size, self.out_size), interpolation=cv2.INTER_NEAREST)
        amodal_t = torch.from_numpy((am > 0).astype(np.float32)).unsqueeze(0)
        hidden_t = torch.from_numpy((hd > 0).astype(np.float32)).unsqueeze(0)
        return ego_dino, ego_sam, amodal_t, hidden_t

    def __getitem__(self, item):
        aff, obj, name = self.samples[item]
        label = self.aff_list.index(aff)

        ego = np.array(Image.open(os.path.join(self.egocentric_root, aff, obj, name + ".jpg")).convert("RGB"))
        amodal = cv2.imread(os.path.join(self.amodal_root, aff, obj, name + ".png"), cv2.IMREAD_GRAYSCALE)
        amodal = (amodal > 127).astype(np.uint8)

        ego_c, amodal_c = self._geo(ego, amodal)

        # 同类诱饵 or patch;失败则退化为无遮挡(hidden 为空,不影响正确性)
        occ = None
        if self.same_cat_prob > 0 and random.random() < self.same_cat_prob:
            occ = self._sample_same_cat_occluder(aff, item)
        r = self.syn.synthesize(ego_c, amodal_c, occluder=occ)
        if r is None:
            ego_occ, amodal_out, hidden = ego_c, amodal_c, np.zeros_like(amodal_c)
        else:
            ego_occ, amodal_out, hidden = r["ego_occluded"], amodal_c, r["hidden"]

        ego_dino, ego_sam, amodal_t, hidden_t = self._to_tensors(ego_occ, amodal_out, hidden)

        # exo(干净,辅助 part_proto,与原版一致)
        exo_dir = os.path.join(self.exocentric_root, aff, obj)
        exo_files = os.listdir(exo_dir)
        picks = [random.choice(exo_files) for _ in range(self.num_exo)]
        exo = torch.stack([self.exo_tf(Image.open(os.path.join(exo_dir, p)).convert("RGB")) for p in picks], 0)

        return exo, ego_dino, label, ego_sam, amodal_t, hidden_t
