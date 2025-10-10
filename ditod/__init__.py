# --------------------------------------------------------------------------------
# MPViT: Multi-Path Vision Transformer for Dense Prediction
# Copyright (c) 2022 Electronics and Telecommunications Research Institute (ETRI).
# All Rights Reserved.
# Written by Youngwan Lee
# This source code is licensed(Dual License(GPL3.0 & Commercial)) under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------------------------------

from functools import wraps

import torch


def _ensure_meshgrid_indexing():
	"""Ensure torch.meshgrid always uses the new indexing kwarg."""

	original_meshgrid = torch.meshgrid

	@wraps(original_meshgrid)
	def meshgrid_with_indexing(*tensors, **kwargs):
		kwargs.setdefault("indexing", "ij")
		return original_meshgrid(*tensors, **kwargs)

	torch.meshgrid = meshgrid_with_indexing


_ensure_meshgrid_indexing()


from .config import add_vit_config
from .VGTbackbone import build_VGT_fpn_backbone
from .dataset_mapper import DetrDatasetMapper
from .VGTTrainer import VGTTrainer
from .VGT import VGT

from .utils import eval_and_show, load_gt_from_json, pub_load_gt_from_json
