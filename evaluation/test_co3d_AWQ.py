import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "4")
import sys
awq_repo_candidates = [
    '/home/panzhizhen/Projects/QVGGT',
    '/home/panzhizhen/Projects/VGGT-awq',
]
for awq_repo_path in awq_repo_candidates:
    if os.path.isdir(awq_repo_path):
        sys.path.insert(0, awq_repo_path)
        break
# 添加awq_model_loader的导入
sys.path.insert(0, '/home/panzhizhen/Projects/vggt')
sys.path.insert(0, '/home/panzhizhen/Projects/vggt-hf/src')

import torch
import numpy as np
import gzip
import json
import random
import logging
import warnings
import time
import argparse
import tempfile
import psutil
import threading
from PIL import Image


# VGGT相关导入
from vggt.models.vggt import VGGT
from vggt.utils.rotation import mat_to_quat
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import closed_form_inverse_se3
from ba import run_vggt_with_ba

# Transformers相关导入
from transformers import VGGTForMultiTask, VGGTConfig

# 量化相关导入
from awq.quantize.quantizer import real_quantize_model_weight
from accelerate import init_empty_weights, load_checkpoint_and_dispatch, dispatch_model
from accelerate.utils import infer_auto_device_map

# Suppress DINO v2 logs
logging.getLogger("dinov2").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", message="xFormers is available")
warnings.filterwarnings("ignore", message="dinov2")

# Set computation precision
torch.set_float32_matmul_precision('highest')
torch.backends.cudnn.allow_tf32 = False

torch.set_default_dtype(torch.float16)

def force_fp16_input_hook(module, input):
    """强制将输入转换为FP16，特别处理量化模块"""
    def convert_tensor(tensor):
        if torch.is_tensor(tensor):
            if tensor.dtype in [torch.long, torch.int, torch.int32, torch.int64]:
                return tensor
            elif tensor.dtype in [torch.float32, torch.float64, torch.bfloat16]:
                return tensor.half()
            else:
                return tensor
        return tensor

    # 特别处理量化模块
    if hasattr(module, '__class__') and 'WQLinear' in str(module.__class__):
        # 确保量化参数与输入类型匹配
        for attr_name in ['scales', 'scaled_zeros', 'zeros']:
            if hasattr(module, attr_name):
                attr = getattr(module, attr_name)
                if attr is not None and hasattr(attr, 'dtype') and attr.dtype != torch.float16:
                    setattr(module, attr_name, attr.half())

    if isinstance(input, tuple):
        return tuple(convert_tensor(item) for item in input)
    elif torch.is_tensor(input):
        return convert_tensor(input)
    return input


def force_fp16_hook(module, input, output):
    """强制将输出转换为FP16，但保持整数类型张量不变"""
    def convert_tensor(tensor):
        if torch.is_tensor(tensor):
            # 如果是整数类型的张量，保持不变
            if tensor.dtype in [torch.long, torch.int, torch.int32, torch.int64]:
                return tensor
            # 如果是浮点类型，转换为FP16
            elif tensor.dtype in [torch.float32, torch.float64]:
                return tensor.half()
            # 其他类型保持不变
            else:
                return tensor
        return tensor

    if isinstance(output, torch.Tensor):
        return convert_tensor(output)
    elif isinstance(output, (list, tuple)):
        return type(output)(convert_tensor(item) for item in output)
    elif isinstance(output, dict):
        return {k: convert_tensor(v) for k, v in output.items()}
    return output


def add_fp16_hooks(model):
    """为模型添加全面的FP16强制转换钩子"""
    for module in model.modules():
        # 输入钩子：确保输入是FP16
        module.register_forward_pre_hook(force_fp16_input_hook)
        # 输出钩子：确保输出是FP16
        module.register_forward_hook(force_fp16_hook)


# 在文件开头的导入部分添加
from awq.quantize.qmodule import WQLinear
import torch.nn as nn


def convert_pt3d_RT_to_opencv(Rot, Trans):
    """
    Convert Point3D extrinsic matrices to OpenCV convention.

    Args:
        Rot: 3D rotation matrix in Point3D format
        Trans: 3D translation vector in Point3D format

    Returns:
        extri_opencv: 3x4 extrinsic matrix in OpenCV format
    """
    rot_pt3d = np.array(Rot)
    trans_pt3d = np.array(Trans)

    trans_pt3d[:2] *= -1
    rot_pt3d[:, :2] *= -1
    rot_pt3d = rot_pt3d.transpose(1, 0)
    extri_opencv = np.hstack((rot_pt3d, trans_pt3d[:, None]))
    return extri_opencv


def build_pair_index(N, B=1):
    """
    Build indices for all possible pairs of frames.

    Args:
        N: Number of frames
        B: Batch size

    Returns:
        i1, i2: Indices for all possible pairs
    """
    i1_, i2_ = torch.combinations(torch.arange(N), 2, with_replacement=False).unbind(-1)
    i1, i2 = [(i[None] + torch.arange(B)[:, None] * N).reshape(-1) for i in [i1_, i2_]]
    return i1, i2


def rotation_angle(rot_gt, rot_pred, batch_size=None, eps=1e-15):
    """
    Calculate rotation angle error between ground truth and predicted rotations.

    Args:
        rot_gt: Ground truth rotation matrices
        rot_pred: Predicted rotation matrices
        batch_size: Batch size for reshaping the result
        eps: Small value to avoid numerical issues

    Returns:
        Rotation angle error in degrees
    """
    q_pred = mat_to_quat(rot_pred)
    q_gt = mat_to_quat(rot_gt)

    loss_q = (1 - (q_pred * q_gt).sum(dim=1) ** 2).clamp(min=eps)
    err_q = torch.arccos(1 - 2 * loss_q)

    rel_rangle_deg = err_q * 180 / np.pi

    if batch_size is not None:
        rel_rangle_deg = rel_rangle_deg.reshape(batch_size, -1)

    return rel_rangle_deg


def translation_angle(tvec_gt, tvec_pred, batch_size=None, ambiguity=True):
    """
    Calculate translation angle error between ground truth and predicted translations.

    Args:
        tvec_gt: Ground truth translation vectors
        tvec_pred: Predicted translation vectors
        batch_size: Batch size for reshaping the result
        ambiguity: Whether to handle direction ambiguity

    Returns:
        Translation angle error in degrees
    """
    rel_tangle_deg = compare_translation_by_angle(tvec_gt, tvec_pred)
    rel_tangle_deg = rel_tangle_deg * 180.0 / np.pi

    if ambiguity:
        rel_tangle_deg = torch.min(rel_tangle_deg, (180 - rel_tangle_deg).abs())

    if batch_size is not None:
        rel_tangle_deg = rel_tangle_deg.reshape(batch_size, -1)

    return rel_tangle_deg


def compare_translation_by_angle(t_gt, t, eps=1e-15, default_err=1e6):
    """
    Normalize the translation vectors and compute the angle between them.

    Args:
        t_gt: Ground truth translation vectors
        t: Predicted translation vectors
        eps: Small value to avoid division by zero
        default_err: Default error value for invalid cases

    Returns:
        Angular error between translation vectors in radians
    """
    t_norm = torch.norm(t, dim=1, keepdim=True)
    t = t / (t_norm + eps)

    t_gt_norm = torch.norm(t_gt, dim=1, keepdim=True)
    t_gt = t_gt / (t_gt_norm + eps)

    loss_t = torch.clamp_min(1.0 - torch.sum(t * t_gt, dim=1) ** 2, eps)
    err_t = torch.acos(torch.sqrt(1 - loss_t))

    err_t[torch.isnan(err_t) | torch.isinf(err_t)] = default_err
    return err_t


class MemoryMonitor:
    """内存监控器，用于监控GPU和CPU内存使用情况"""

    def __init__(self):
        self.monitoring = False
        self.peak_gpu_memory = 0
        self.peak_cpu_memory = 0
        self.monitor_thread = None

    def start_monitoring(self):
        """开始监控内存使用"""
        self.monitoring = True
        self.peak_gpu_memory = 0
        self.peak_cpu_memory = 0
        self.monitor_thread = threading.Thread(target=self._monitor_memory)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()

    def stop_monitoring(self):
        """停止监控内存使用"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()

    def _monitor_memory(self):
        """内存监控线程函数"""
        while self.monitoring:
            # 监控GPU内存
            if torch.cuda.is_available():
                current_gpu_memory = torch.cuda.memory_allocated() / 1024**3  # GB
                self.peak_gpu_memory = max(self.peak_gpu_memory, current_gpu_memory)

            # 监控CPU内存
            current_cpu_memory = psutil.virtual_memory().used / 1024**3  # GB
            self.peak_cpu_memory = max(self.peak_cpu_memory, current_cpu_memory)

            time.sleep(0.01)  # 每100ms检查一次

    def get_memory_stats(self):
        """获取内存统计信息"""
        return {
            'peak_gpu_memory_gb': self.peak_gpu_memory,
            'peak_cpu_memory_gb': self.peak_cpu_memory,
            'current_gpu_memory_gb': torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0,
            'current_cpu_memory_gb': psutil.virtual_memory().used / 1024**3
        }

    def print_memory_summary(self, prefix=""):
        """打印内存使用摘要"""
        stats = self.get_memory_stats()
        print(f"{prefix}Memory Usage Summary:")
        print(f"{prefix}  Peak GPU Memory: {stats['peak_gpu_memory_gb']:.2f} GB")
        print(f"{prefix}  Peak CPU Memory: {stats['peak_cpu_memory_gb']:.2f} GB")

def calculate_auc_np(r_error, t_error, max_threshold=30):
    """
    Calculate the Area Under the Curve (AUC) for the given error arrays using NumPy.

    Args:
        r_error: numpy array representing R error values (Degree)
        t_error: numpy array representing T error values (Degree)
        max_threshold: Maximum threshold value for binning the histogram

    Returns:
        AUC value and the normalized histogram
    """
    error_matrix = np.concatenate((r_error[:, None], t_error[:, None]), axis=1)
    max_errors = np.max(error_matrix, axis=1)
    bins = np.arange(max_threshold + 1)
    histogram, _ = np.histogram(max_errors, bins=bins)
    num_pairs = float(len(max_errors))
    normalized_histogram = histogram.astype(float) / num_pairs
    return np.mean(np.cumsum(normalized_histogram)), normalized_histogram


def se3_to_relative_pose_error(pred_se3, gt_se3, num_frames):
    """
    Compute rotation and translation errors between predicted and ground truth poses.
    This function assumes the input poses are world-to-camera (w2c) transformations.

    Args:
        pred_se3: Predicted SE(3) transformations (w2c), shape (N, 4, 4)
        gt_se3: Ground truth SE(3) transformations (w2c), shape (N, 4, 4)
        num_frames: Number of frames (N)

    Returns:
        Rotation and translation angle errors in degrees
    """
    pair_idx_i1, pair_idx_i2 = build_pair_index(num_frames)

    relative_pose_gt = gt_se3[pair_idx_i1].bmm(
        closed_form_inverse_se3(gt_se3[pair_idx_i2])
    )
    relative_pose_pred = pred_se3[pair_idx_i1].bmm(
        closed_form_inverse_se3(pred_se3[pair_idx_i2])
    )

    rel_rangle_deg = rotation_angle(
        relative_pose_gt[:, :3, :3], relative_pose_pred[:, :3, :3]
    )
    rel_tangle_deg = translation_angle(
        relative_pose_gt[:, :3, 3], relative_pose_pred[:, :3, 3]
    )

    return rel_rangle_deg, rel_tangle_deg

def setup_args():
    parser = argparse.ArgumentParser(description='Test VGGT on CO3D dataset with quantization support')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode (only test on specific category)')
    parser.add_argument('--use_ba', action='store_true', default=False, help='Enable bundle adjustment')
    parser.add_argument('--fast_eval', action='store_true', default=False, help='Only evaluate 10 sequences per category')
    parser.add_argument('--min_num_images', type=int, default=50, help='Minimum number of images for a sequence')
    parser.add_argument('--num_frames', type=int, default=10, help='Number of frames to use for testing')
    parser.add_argument('--co3d_dir', type=str, required=True, help='Path to CO3D dataset')
    parser.add_argument('--co3d_anno_dir', type=str, required=True, help='Path to CO3D annotations')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for reproducibility')
    parser.add_argument('--model_path', type=str, required=True, help='Path to the VGGT model checkpoint')
    parser.add_argument('--quantized_checkpoint_path', type=str, default=None, help='Path to quantized model weights')
    # 新增参数：量化模式
    parser.add_argument('--vggt_quantize_mode', type=str, default='all', choices=['all', 'frame_only', 'global_only', 'selective', 'specific_blocks', 'layer_selective'], help='VGGT quantization mode')
    parser.add_argument('--use_mixed_precision', action='store_true', default=False, help='Use mixed precision loading for specific blocks quantization')
    parser.add_argument('--num_quantized_frame_blocks', type=int, default=None, help='Number of frame blocks to quantize (for selective mode)')
    parser.add_argument('--num_quantized_global_blocks', type=int, default=None, help='Number of global blocks to quantize (for selective mode)')
    # 新增：支持指定具体的block索引
    parser.add_argument('--specific_frame_blocks', type=str, default=None, help='Comma-separated list of specific frame block indices to quantize (e.g., "0,2,5")')
    parser.add_argument('--specific_global_blocks', type=str, default=None, help='Comma-separated list of specific global block indices to quantize (e.g., "1,3,7")')

    # 新增：层级量化控制参数
    parser.add_argument('--quantized_layers', type=str, default='all',
                       help='Specify which layer types to quantize: "all", "qkv", "proj", "fc1", "fc2", or combinations like "qkv,proj"')

    # 新增：跳过非specific blocks的fc1量化参数
    parser.add_argument('--skip_quantized_fc1', action='store_true', default=False,
                       help='Skip quantizing fc1 layers in non-specific blocks (only quantize other layers like qkv, proj, fc2)')

    # 新增：非specific blocks只量化proj层参数
    parser.add_argument('--skip_non_specific_layers', action='store_true', default=False,
                       help='For non-specific blocks, only quantize proj layers (skip qkv, fc1, fc2). Specific blocks are still fully quantized.')

    # 新增：camera head量化参数
    parser.add_argument('--quantize_camera_head', action='store_true', default=False,
                       help='Enable quantization of camera head layers')
    parser.add_argument('--disable_cict', action='store_true', default=False,
                       help='Skip injecting checkpoint CICT token into camera head during inference')

    return parser.parse_args()

def set_random_seeds(seed):
    """
    Set random seeds for reproducibility.

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def process_sequence(model, seq_name, seq_data, category, co3d_dir, min_num_images, num_frames, use_ba, device, dtype):
    """
    Process a single sequence and compute pose errors.

    Args:
        model: VGGT model
        seq_name: Sequence name
        seq_data: Sequence data
        category: Category name
        co3d_dir: CO3D dataset directory
        min_num_images: Minimum number of images required
        num_frames: Number of frames to sample
        use_ba: Whether to use bundle adjustment
        device: Device to run on
        dtype: Data type for model inference

    Returns:
        rError: Rotation errors
        tError: Translation errors
        processing_time: Time taken to process this sequence
        memory_stats: Memory usage statistics
    """
    # 创建内存监控器
    memory_monitor = MemoryMonitor()

    # 清理GPU内存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 开始监控内存
    memory_monitor.start_monitoring()

    start_time = time.time()  # 开始计时

    if len(seq_data) < min_num_images:
        memory_monitor.stop_monitoring()
        return None, None, 0.0, memory_monitor.get_memory_stats()

    metadata = []
    for data in seq_data:
        # Make sure translations are not ridiculous
        if data["T"][0] + data["T"][1] + data["T"][2] > 1e5:
            memory_monitor.stop_monitoring()
            return None, None, 0.0, memory_monitor.get_memory_stats()
        extri_opencv = convert_pt3d_RT_to_opencv(data["R"], data["T"])
        metadata.append({
            "filepath": data["filepath"],
            "extri": extri_opencv,
        })

    # Random sample num_frames images
    ids = np.random.choice(len(metadata), num_frames, replace=False)
    print("Image ids", ids)

    image_names = [os.path.join(co3d_dir, metadata[i]["filepath"]) for i in ids]
    gt_extri = [np.array(metadata[i]["extri"]) for i in ids]
    gt_extri = np.stack(gt_extri, axis=0)

    images = load_and_preprocess_images(image_names).to(device)
    # Add a batch dimension to match the input format of test_forward.py
    images = images.unsqueeze(0)

    # 确保输入数据为 FP16（如果使用量化模型）
    if hasattr(model, 'dtype') and model.dtype == torch.float16:
        images = images.half()
    elif next(model.parameters()).dtype == torch.float16:
        images = images.half()

    print(f"Input images dtype: {images.dtype}")
    print(f"Model dtype: {next(model.parameters()).dtype}")

    inference_start = time.time()

    if use_ba:
        try:
            pred_extrinsic = run_vggt_with_ba(model, images, image_names=image_names, dtype=dtype)
        except Exception as e:
            print(f"BA failed with error: {e}. Falling back to standard VGGT inference.")
            with torch.no_grad():
                with torch.cuda.amp.autocast(dtype=dtype):
                    predictions = model(images)
            with torch.cuda.amp.autocast(dtype=torch.float64):
                extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
                pred_extrinsic = extrinsic[0]
    else:
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=dtype):
                predictions = model(images)
                print(images.shape)
        with torch.cuda.amp.autocast(dtype=torch.float64):
            extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
            # print(predictions["pose_enc"])
            pred_extrinsic = extrinsic

    inference_time = time.time() - inference_start
    print(f"Inference time: {inference_time:.4f} seconds")

    with torch.cuda.amp.autocast(dtype=torch.float64):
        gt_extrinsic = torch.from_numpy(gt_extri).to(device)

        # 修复：正确处理pred_extrinsic的维度
        if len(pred_extrinsic.shape) == 4:
            pred_extrinsic = pred_extrinsic[0]

        if pred_extrinsic.shape[0] != num_frames:
            if pred_extrinsic.shape[0] < num_frames:
                last_frame = pred_extrinsic[-1:]
                repeat_count = num_frames - pred_extrinsic.shape[0]
                repeated_frames = last_frame.repeat(repeat_count, 1, 1)
                pred_extrinsic = torch.cat([pred_extrinsic, repeated_frames], dim=0)
            else:
                pred_extrinsic = pred_extrinsic[:num_frames]

        add_row = torch.tensor([0, 0, 0, 1], device=device).expand(num_frames, 1, 4)
        pred_se3 = torch.cat((pred_extrinsic, add_row), dim=1)

        gt_add_row = torch.tensor([0, 0, 0, 1], device=device).expand(gt_extrinsic.size(0), 1, 4)
        gt_se3 = torch.cat((gt_extrinsic, gt_add_row), dim=1)

        print(f"pred_se3.shape: {pred_se3.shape}")
        print(f"gt_se3.shape: {gt_se3.shape}")

        assert pred_se3.shape == gt_se3.shape, f"Shape mismatch: pred_se3 {pred_se3.shape} vs gt_se3 {gt_se3.shape}"
        assert len(pred_se3.shape) == 3, f"pred_se3 must be 3D tensor, got {len(pred_se3.shape)}D"
        assert pred_se3.shape == (num_frames, 4, 4), f"Expected shape [{num_frames}, 4, 4], got {pred_se3.shape}"

        rel_rangle_deg, rel_tangle_deg = se3_to_relative_pose_error(pred_se3, gt_se3, num_frames)

        Racc_5 = (rel_rangle_deg < 5).float().mean().item()
        Tacc_5 = (rel_tangle_deg < 5).float().mean().item()

        print(f"{category} sequence {seq_name} R_ACC@5: {Racc_5:.4f}")
        print(f"{category} sequence {seq_name} T_ACC@5: {Tacc_5:.4f}")

        processing_time = time.time() - start_time
        print(f"Total sequence processing time: {processing_time:.4f} seconds")

        # 停止内存监控
        memory_monitor.stop_monitoring()

        # 打印内存使用摘要
        memory_monitor.print_memory_summary(f"  [{seq_name}] ")

        return rel_rangle_deg.cpu().numpy(), rel_tangle_deg.cpu().numpy(), processing_time, memory_monitor.get_memory_stats()


class VGGTModelLoader:
    """VGGT模型加载器，统一管理各种加载方式"""

    def __init__(self, model_path, device='cuda', dtype=torch.float16, disable_cict_inference=False):
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.config = None
        self.disable_cict_inference = disable_cict_inference

    def _get_quantize_kwargs(self, **kwargs):
        """
        从关键字参数中提取并准备量化参数字典。
        """
        return {
            "specific_frame_blocks": kwargs.get("specific_frame_blocks"),
            "specific_global_blocks": kwargs.get("specific_global_blocks"),
            "layer_types": kwargs.get("layer_types", ["Attention", "Mlp"]),
            "num_blocks": kwargs.get("num_blocks"),
            "quantize_camera_head": kwargs.get("quantize_camera_head", False),  # 新增camera head量化选项
        }

    def _load_config(self):
        """加载模型配置"""
        if self.config is None:
            config_path = os.path.dirname(self.model_path)
            self.config = VGGTConfig.from_pretrained(config_path)
            self.config.use_cache = False
        return self.config

    def _setup_model_precision(self, model):
        """设置模型精度和设备"""
        # 设置数据类型
        if self.dtype == torch.float16:
            model = model.half()

        # 移动到设备 - 修复meta tensor问题
        if torch.cuda.is_available() and self.device == 'cuda':
            # 检查是否有meta tensor，如果有则使用to_empty
            has_meta_tensor = any(param.is_meta for param in model.parameters())
            if has_meta_tensor:
                print("Detected meta tensors, using to_empty() instead of to()")
                model = model.to_empty(device=self.device)
            else:
                model = model.cuda()

        # 添加FP16钩子（如果需要）
        if self.dtype == torch.float16:
            add_fp16_hooks(model)

        return model

    def _extract_cict_token_from_state_dict(self, state_dict):
        """从checkpoint或AWQ结果中提取CICT token。"""
        candidate_keys = [
            "camera_head.cict_token",
            "model.camera_head.cict_token",
            "cict_token",
        ]
        for key in candidate_keys:
            if key in state_dict:
                token = state_dict[key]
                if torch.is_tensor(token):
                    print(f"[INFO] Found CICT token in checkpoint: {key}")
                    return token.detach().cpu().view(-1)
        return None

    def _apply_cict_token_to_model(self, model, cict_token):
        """将CICT token注入camera head并启用补偿。"""
        if self.disable_cict_inference:
            print("[INFO] --disable_cict enabled, skipping CICT injection into camera_head")
            return
        if cict_token is None:
            return
        if not hasattr(model, "camera_head") or model.camera_head is None:
            print("[WARNING] CICT token found but model has no camera_head; skipping")
            return
        if not hasattr(model.camera_head, "set_cict_token"):
            print("[WARNING] CICT token found but camera_head does not support set_cict_token(); skipping")
            return

        model.camera_head.set_cict_token(cict_token.to(dtype=self.dtype))
        print(f"[INFO] Applied CICT token to camera_head with shape {tuple(cict_token.shape)}")

    def _create_empty_model(self):
        """创建空的原始模型"""
        print("Step 1: Creating empty original model...")

        config = self._load_config()

        # 跳过权重初始化以加速模型创建
        def skip(*args, **kwargs):
            pass

        # 保存原始初始化函数
        original_reset_linear = torch.nn.Linear.reset_parameters
        original_reset_layernorm = torch.nn.LayerNorm.reset_parameters
        original_kaiming_uniform = torch.nn.init.kaiming_uniform_
        original_kaiming_normal = torch.nn.init.kaiming_normal_
        original_uniform = torch.nn.init.uniform_
        original_normal = torch.nn.init.normal_

        # 临时替换初始化函数
        torch.nn.Linear.reset_parameters = lambda self: None
        torch.nn.LayerNorm.reset_parameters = lambda self: None
        torch.nn.init.kaiming_uniform_ = skip
        torch.nn.init.kaiming_normal_ = skip
        torch.nn.init.uniform_ = skip
        torch.nn.init.normal_ = skip

        try:
            # 使用init_empty_weights创建空模型
            with init_empty_weights():
                model = VGGTForMultiTask(config)
        finally:
            # 恢复原始初始化函数
            torch.nn.Linear.reset_parameters = original_reset_linear
            torch.nn.LayerNorm.reset_parameters = original_reset_layernorm
            torch.nn.init.kaiming_uniform_ = original_kaiming_uniform
            torch.nn.init.kaiming_normal_ = original_kaiming_normal
            torch.nn.init.uniform_ = original_uniform
            torch.nn.init.normal_ = original_normal

        print("Empty model created successfully.")
        return model

    def _replace_linear_with_wqlinear(self, module, layer_name, w_bit=4, group_size=128):
        """将线性层替换为WQLinear"""
        if isinstance(module, nn.Linear):
            # 创建WQLinear替换
            wq_linear = WQLinear.from_linear(
                module,
                w_bit=w_bit,
                group_size=group_size,
                init_only=True
            )
            return wq_linear
        return module

    def _find_linear_layers(self, module, prefix=""):
        """递归查找所有线性层"""
        layers = {}
        for name, child in module.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                layers[full_name] = child
            else:
                layers.update(self._find_linear_layers(child, full_name))
        return layers

    def _quantize_specified_blocks(self, model, w_bit=4, group_size=128,
                                 quantize_type='all', frame_blocks=None,
                                 global_blocks=None, layer_types=None,
                                 num_blocks=None, skip_quantized_fc1=False,
                                 skip_non_specific_layers=False, quantize_camera_head=False):
        """步骤2：将指定量化block内的linear层替换为WQLinear，现在支持camera head"""
        print("Step 2: Replacing linear layers with WQLinear in specified blocks...")

        # 查找所有线性层
        all_linear_layers = self._find_linear_layers(model)
        print(f"Found {len(all_linear_layers)} linear layers in total:")
        for layer_name in list(all_linear_layers.keys())[:10]:  # 只显示前10个
            print(f"  - {layer_name}")
        if len(all_linear_layers) > 10:
            print(f"  ... and {len(all_linear_layers) - 10} more layers")

        # 确定要量化的层类型
        if layer_types is None or layer_types == 'all':
            target_layer_types = ['qkv', 'proj', 'fc1', 'fc2', 'linear']  # 添加通用linear
        else:
            if isinstance(layer_types, str):
                target_layer_types = layer_types.split(',')
            else:
                target_layer_types = layer_types

        def get_layer_type_from_name(layer_name):
            """从层名称中提取层类型"""
            parts = layer_name.split('.')
            for i, part in enumerate(parts):
                if part in ['qkv', 'proj']:
                    return part
                elif part in ['fc1', 'fc2']:
                    return part
                elif part == 'attn' and i + 1 < len(parts):
                    if parts[i + 1] in ['qkv', 'proj']:
                        return parts[i + 1]
                elif part == 'mlp' and i + 1 < len(parts):
                    if parts[i + 1] in ['fc1', 'fc2']:
                        return parts[i + 1]
            # 对于camera head中的linear层，返回'linear'类型
            if 'camera_head' in layer_name or 'heads' in layer_name:
                return 'linear'
            return 'unknown'

        def should_quantize_layer(layer_name):
            """判断是否应该量化指定的层"""
            # 新增：检查camera head量化
            if quantize_camera_head and ('camera_head' in layer_name):
            # 只量化trunk中的线性层
                if 'trunk.' in layer_name:
                    # 进一步检查是否是线性层（排除normalization等其他层）
                    if not any(non_linear in layer_name for non_linear in ['norm', 'bn', 'ln', 'layernorm', 'batchnorm', 'groupnorm']):
                        print(f"  Camera head trunk linear layer found: {layer_name}")
                        return True
                return False

            # 只量化aggregator中的frame_blocks和global_blocks，排除patch_embed
            if not layer_name.startswith('aggregator.'):
                return False

            # 排除patch_embed相关的层
            if 'patch_embed' in layer_name:
                return False

            # 检查是否在frame_blocks或global_blocks中
            import re

            # 匹配aggregator.frame_blocks.X.xxx格式
            frame_match = re.search(r'aggregator\.frame_blocks\.(\d+)', layer_name)
            if frame_match:
                block_idx = int(frame_match.group(1))
                is_specific_block = frame_blocks is not None and block_idx in frame_blocks

                if is_specific_block:
                    # specific block：按照原来的逻辑全部量化
                    return True
                else:
                    # 非specific block的处理逻辑
                    if skip_non_specific_layers:
                        # 非specific block：只量化proj层，跳过qkv、fc1、fc2
                        layer_type = get_layer_type_from_name(layer_name)
                        return layer_type == 'proj'
                    elif skip_quantized_fc1:
                        # 非specific block：跳过fc1，其余层正常量化
                        layer_type = get_layer_type_from_name(layer_name)
                        return layer_type != 'fc1'
                    else:
                        # 如果没有传入skip参数，未指定的层全都不量化
                        return False

            # 匹配aggregator.global_blocks.X.xxx格式
            global_match = re.search(r'aggregator\.global_blocks\.(\d+)', layer_name)
            if global_match:
                block_idx = int(global_match.group(1))
                is_specific_block = global_blocks is not None and block_idx in global_blocks

                if is_specific_block:
                    # specific block：按照原来的逻辑全部量化
                    return True
                else:
                    # 非specific block的处理逻辑
                    if skip_non_specific_layers:
                        # 非specific block：只量化proj层，跳过qkv、fc1、fc2
                        layer_type = get_layer_type_from_name(layer_name)
                        return layer_type == 'proj'
                    elif skip_quantized_fc1:
                        # 非specific block：跳过fc1，其余层正常量化
                        layer_type = get_layer_type_from_name(layer_name)
                        return layer_type != 'fc1'
                    else:
                        # 如果没有传入skip参数，未指定的层全都不量化
                        return False

            # 其他aggregator中的层不量化
            return False

        # 替换符合条件的线性层
        quantized_layers = []
        for layer_name, linear_module in all_linear_layers.items():
            if should_quantize_layer(layer_name):
                print(f"  Quantizing layer: {layer_name}")

                # 获取父模块和属性名
                *parent_names, attr_name = layer_name.split('.')
                parent_module = model
                for parent_name in parent_names:
                    parent_module = getattr(parent_module, parent_name)

                # 替换为WQLinear
                wq_linear = WQLinear.from_linear(
                    linear_module,
                    w_bit=w_bit,
                    group_size=group_size,
                    init_only=True
                )
                setattr(parent_module, attr_name, wq_linear)
                quantized_layers.append(layer_name)

        print(f"Successfully replaced {len(quantized_layers)} linear layers with WQLinear:")
        for layer in quantized_layers[:10]:  # 只显示前10个
            print(f"    - {layer}")
        if len(quantized_layers) > 10:
            print(f"    ... and {len(quantized_layers) - 10} more layers")

        return quantized_layers

    def load_original_model(self):
        """加载原始FP16模型"""
        print(f"Loading original VGGT model from: {self.model_path}")

        config = self._load_config()
        model = VGGTForMultiTask.from_pretrained(
            self.model_path,
            config=config,
            torch_dtype=self.dtype
        )

        model = self._setup_model_precision(model)
        print("Original model loaded successfully.")
        return model

    def _merge_weights_with_selective_quantization(self, original_model_path, quantized_checkpoint_path,
                                                  quantize_type='all', specific_frame_blocks=None,
                                                  specific_global_blocks=None, quantized_layers=None,
                                                  num_quantized_frame_blocks=None, num_quantized_global_blocks=None,
                                                  skip_quantized_fc1=False, skip_non_specific_layers=False,
                                                  quantize_camera_head=False):
        """
        合并权重，支持选择性量化不同数量的frame_blocks和global_blocks，现在支持camera head
        参考merge_weights.py的实现逻辑

        Args:
            original_model_path: 原始未量化模型路径
            quantized_checkpoint_path: 量化模型路径
            quantize_type: 量化类型
            specific_frame_blocks: 指定要量化的frame_blocks索引列表
            specific_global_blocks: 指定要量化的global_blocks索引列表
            quantized_layers: 指定要量化的层类型列表
            num_quantized_frame_blocks: 要保留量化的frame_blocks数量
            num_quantized_global_blocks: 要保留量化的global_blocks数量
            skip_quantized_fc1: 是否跳过非specific blocks的fc1层量化
            skip_non_specific_layers: 是否跳过非specific blocks的非proj层量化
            quantize_camera_head: 是否量化camera head

        Returns:
            merged_state_dict: 合并后的状态字典
        """
        from safetensors.torch import load_file
        from collections import OrderedDict

        print("Starting selective weight merging...")

        # 1. 加载原始模型权重
        print(f"Loading original model weights from: {original_model_path}")
        if original_model_path.endswith('.safetensors'):
            original_state_dict = load_file(original_model_path, device="cpu")
        else:
            original_state_dict = torch.load(original_model_path, map_location="cpu")

        # 2. 加载量化模型权重
        print(f"Loading quantized model weights from: {quantized_checkpoint_path}")
        if quantized_checkpoint_path.endswith('.safetensors'):
            quantized_state_dict = load_file(quantized_checkpoint_path, device="cpu")
        else:
            quantized_state_dict = torch.load(quantized_checkpoint_path, map_location="cpu")

        cict_token = self._extract_cict_token_from_state_dict(quantized_state_dict)
        for aux_key in ["cict_token", "cict_topk"]:
            if aux_key in quantized_state_dict:
                del quantized_state_dict[aux_key]

        # 3. 创建合并后的状态字典，以原始权重为基础
        merged_state_dict = OrderedDict()
        for key, value in original_state_dict.items():
            merged_state_dict[key] = value
        if cict_token is not None:
            merged_state_dict["camera_head.cict_token"] = cict_token.to(dtype=self.dtype)

        # 4. 记录需要替换和移除的权重键
        keys_to_replace = set()
        keys_to_remove = set()

        print(f"量化模式: {quantize_type}")
        print(f"Frame blocks量化数量: {num_quantized_frame_blocks}")
        print(f"Global blocks量化数量: {num_quantized_global_blocks}")
        print(f"指定Frame blocks: {specific_frame_blocks}")
        print(f"指定Global blocks: {specific_global_blocks}")
        print(f"量化层类型: {quantized_layers if quantized_layers else 'all'}")
        print(f"量化Camera head: {quantize_camera_head}")

        def get_layer_type_from_key(key):
            """从权重键中提取层类型"""
            parts = key.split('.')
            for i, part in enumerate(parts):
                if part in ['qkv', 'proj']:
                    return part
                elif part in ['fc1', 'fc2']:
                    return part
                elif part == 'attn' and i + 1 < len(parts):
                    if parts[i + 1] in ['qkv', 'proj']:
                        return parts[i + 1]
                elif part == 'mlp' and i + 1 < len(parts):
                    if parts[i + 1] in ['fc1', 'fc2']:
                        return parts[i + 1]
            # 对于camera head中的linear层，返回'linear'类型
            if 'camera_head' in key or 'heads' in key:
                return 'linear'
            return 'unknown'

        # 5. 根据量化模式处理权重
        for key, value in quantized_state_dict.items():
            should_use_quantized = False

            # 新增：处理camera head
            if quantize_camera_head and ('camera_head' in key or 'heads' in key):
                layer_type = get_layer_type_from_key(key)
                if quantized_layers is None or layer_type in quantized_layers:
                    should_use_quantized = True

            # 处理frame_blocks
            elif key.startswith('aggregator.frame_blocks.') or key.startswith('model.aggregator.frame_blocks.'):
                # 提取block索引
                parts = key.split('.')
                block_idx = None
                for i, part in enumerate(parts):
                    if part == 'frame_blocks' and i + 1 < len(parts) and parts[i + 1].isdigit():
                        block_idx = int(parts[i + 1])
                        break

                if block_idx is not None:
                    # 检查是否应该量化这个block
                    is_specific_block = False
                    if quantize_type in ['all', 'frame_only', 'both', 'specific_blocks']:
                        # 修改：只有在指定了specific_frame_blocks时才检查是否在列表中
                        if specific_frame_blocks is not None:
                            is_specific_block = block_idx in specific_frame_blocks
                        # 如果没有指定specific_frame_blocks，则不量化任何frame_blocks
                        elif quantize_type == 'specific_blocks':
                            is_specific_block = False
                        elif num_quantized_frame_blocks is not None and block_idx < num_quantized_frame_blocks:
                            is_specific_block = True

                    # 检查是否应该量化这个层
                    if is_specific_block:
                        # specific block：按照原来的逻辑全部量化
                        layer_type = get_layer_type_from_key(key)
                        if quantized_layers is None or layer_type in quantized_layers:
                            should_use_quantized = True
                            # print(f"使用frame_block量化权重: {key} (block {block_idx}, layer {layer_type})")
                    else:
                        # 非specific block的处理逻辑
                        if skip_non_specific_layers:
                            # 非specific block：只量化proj层，跳过qkv、fc1、fc2
                            layer_type = get_layer_type_from_key(key)
                            if layer_type == 'proj' and (quantized_layers is None or layer_type in quantized_layers):
                                should_use_quantized = True
                                # print(f"使用frame_block量化权重(只proj): {key} (block {block_idx}, layer {layer_type})")
                        elif skip_quantized_fc1:
                            # 非specific block：跳过fc1，其余层正常量化
                            layer_type = get_layer_type_from_key(key)
                            if layer_type != 'fc1' and (quantized_layers is None or layer_type in quantized_layers):
                                should_use_quantized = True
                                # print(f"使用frame_block量化权重(跳过fc1): {key} (block {block_idx}, layer {layer_type})")

            # 处理global_blocks
            elif key.startswith('aggregator.global_blocks.') or key.startswith('model.aggregator.global_blocks.'):
                # 提取block索引
                parts = key.split('.')
                block_idx = None
                for i, part in enumerate(parts):
                    if part == 'global_blocks' and i + 1 < len(parts) and parts[i + 1].isdigit():
                        block_idx = int(parts[i + 1])
                        break

                if block_idx is not None:
                    # 检查是否应该量化这个block
                    is_specific_block = False
                    if quantize_type in ['all', 'global_only', 'both', 'specific_blocks']:
                        # 修改：只有在指定了specific_global_blocks时才检查是否在列表中
                        if specific_global_blocks is not None:
                            is_specific_block = block_idx in specific_global_blocks
                        # 如果没有指定specific_global_blocks，则不量化任何global_blocks
                        elif quantize_type == 'specific_blocks':
                            is_specific_block = False
                        elif num_quantized_global_blocks is not None and block_idx < num_quantized_global_blocks:
                            is_specific_block = True

                    # 检查是否应该量化这个层
                    if is_specific_block:
                        # specific block：按照原来的逻辑全部量化
                        layer_type = get_layer_type_from_key(key)
                        if quantized_layers is None or layer_type in quantized_layers:
                            should_use_quantized = True
                            # print(f"使用global_block量化权重: {key} (block {block_idx}, layer {layer_type})")
                    else:
                        # 非specific block的处理逻辑
                        if skip_non_specific_layers:
                            # 非specific block：只量化proj层，跳过qkv、fc1、fc2
                            layer_type = get_layer_type_from_key(key)
                            if layer_type == 'proj' and (quantized_layers is None or layer_type in quantized_layers):
                                should_use_quantized = True
                                # print(f"使用global_block量化权重(只proj): {key} (block {block_idx}, layer {layer_type})")
                        elif skip_quantized_fc1:
                            # 非specific block：跳过fc1，其余层正常量化
                            layer_type = get_layer_type_from_key(key)
                            if layer_type != 'fc1' and (quantized_layers is None or layer_type in quantized_layers):
                                should_use_quantized = True
                                # print(f"使用global_block量化权重(跳过fc1): {key} (block {block_idx}, layer {layer_type})")

            # 如果决定使用量化权重
            if should_use_quantized:
                merged_state_dict[key] = value
                keys_to_replace.add(key)

                # 如果这是量化权重，需要移除对应的原始权重
                if 'qweight' in key or 'scales' in key or 'zeros' in key:
                    # 找到对应的原始权重键并标记为移除
                    original_key = key.replace('.qweight', '.weight').replace('.scales', '.weight').replace('.zeros', '.weight')
                    if original_key in merged_state_dict and original_key != key:
                        keys_to_remove.add(original_key)


        # 6. 移除被量化权重替代的原始权重
        for key in keys_to_remove:
            if key in merged_state_dict:
                del merged_state_dict[key]

        # 7. 清理可能的重复键
        final_state_dict = OrderedDict()
        processed_keys = set()

        for key, value in merged_state_dict.items():
            # 处理 layernorm_before 重复问题
            if 'layernorm_before' in key:
                norm1_key = key.replace('layernorm_before', 'norm1')
                if norm1_key in merged_state_dict:
                    continue

            # 避免重复添加
            if key not in processed_keys:
                final_state_dict[key] = value
                processed_keys.add(key)

        print(f"权重合并完成:")
        print(f"  原始模型权重数量: {len(original_state_dict)}")
        print(f"  量化模型权重数量: {len(quantized_state_dict)}")
        print(f"  合并后权重数量: {len(final_state_dict)}")
        print(f"  替换的权重数量: {len(keys_to_replace)}")
        print(f"  移除的权重数量: {len(keys_to_remove)}")

        return final_state_dict

    def load_quantized_model_with_selective_merge(self, quantized_checkpoint_path, w_bit=4, group_size=128,
                                             quantize_type='all', **quantize_kwargs):
        """加载量化模型 - 使用选择性权重合并的新逻辑，现在支持camera head"""
        print(f"Loading quantized VGGT model with selective merge from: {quantized_checkpoint_path}")
        print(f"Quantization: {w_bit}-bit, group_size={group_size}, type={quantize_type}")
        print(f"Quantization config: {quantize_kwargs}")

        # 步骤1: 合并权重
        merged_state_dict = self._merge_weights_with_selective_quantization(
            original_model_path=self.model_path,
            quantized_checkpoint_path=quantized_checkpoint_path,
            quantize_type=quantize_type,
            specific_frame_blocks=quantize_kwargs.get('specific_frame_blocks'),
            specific_global_blocks=quantize_kwargs.get('specific_global_blocks'),
            quantized_layers=quantize_kwargs.get('layer_types'),
            num_quantized_frame_blocks=quantize_kwargs.get('num_blocks', {}).get('frame') if quantize_kwargs.get('num_blocks') else None,
            num_quantized_global_blocks=quantize_kwargs.get('num_blocks', {}).get('global') if quantize_kwargs.get('num_blocks') else None,
            skip_quantized_fc1=quantize_kwargs.get('skip_quantized_fc1', False),
            skip_non_specific_layers=quantize_kwargs.get('skip_non_specific_layers', False),
            quantize_camera_head=quantize_kwargs.get('quantize_camera_head', False)  # 新增camera head支持
        )
        cict_token = self._extract_cict_token_from_state_dict(merged_state_dict)

        # 步骤2: 创建空的原始模型
        model = self._create_empty_model()

        # 步骤3: 将指定量化block内的linear层替换为WQLinear
        # 修复：直接传入quantize_kwargs而不是调用_get_quantize_kwargs()
        self._quantize_specified_blocks(
            model=model,
            w_bit=w_bit,
            group_size=group_size,
            quantize_type=quantize_type,
            frame_blocks=quantize_kwargs.get('specific_frame_blocks'),
            global_blocks=quantize_kwargs.get('specific_global_blocks'),
            layer_types=quantize_kwargs.get('layer_types'),
            num_blocks=quantize_kwargs.get('num_blocks'),
            skip_quantized_fc1=quantize_kwargs.get('skip_quantized_fc1', False),
            skip_non_specific_layers=quantize_kwargs.get('skip_non_specific_layers', False),
            quantize_camera_head=quantize_kwargs.get('quantize_camera_head', False)  # 新增camera head支持
        )

        # 步骤 4: 将合并后的权重加载到模型中
        print("Loading merged state dict into the model using load_checkpoint_and_dispatch...")

        # 使用临时文件来保存合并后的权重，以便 load_checkpoint_and_dispatch 可以加载
        with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
            torch.save(merged_state_dict, tmp.name)

            # 使用 accelerate 来加载权重并分发模型
            load_checkpoint_and_dispatch(
                model,
                tmp.name,
                device_map="auto",
                no_split_module_classes=[],
                offload_folder=None,
                offload_state_dict=False,
            )

        # 确保量化参数的数据类型与模型一致
        print("Ensuring quantization parameters have the correct dtype...")
        for name, module in model.named_modules():
            if hasattr(module, '__class__') and 'WQLinear' in str(module.__class__):
                # 强制转换所有量化相关参数为float16
                if hasattr(module, 'qweight'):
                    module.qweight.data = module.qweight.data.to(self.device)
                if hasattr(module, 'scales'):
                    module.scales.data = module.scales.data.to(self.device).to(self.dtype)
                if hasattr(module, 'qzeros'):
                    module.qzeros.data = module.qzeros.data.to(self.device)
                if hasattr(module, 'g_idx'):
                    module.g_idx.data = module.g_idx.data.to(self.device)
                if hasattr(module, 'bias'):
                    if module.bias is not None:
                        module.bias.data = module.bias.data.to(self.device).to(self.dtype)

        print(f"Model loaded successfully on device: {self.device}")

        # 打印量化层的数量
        total_wqlinear = sum(1 for _, module in model.named_modules() if "WQLinear" in str(type(module)))

        # 检查模型是否在正确的设备上
        try:
            device_check = next(model.parameters()).device
            print(f"Model parameters are on device: {device_check}")
            if str(device_check) != str(self.device):
                print(f"Warning: Model device {device_check} differs from expected {self.device}")
        except StopIteration:
            print("Warning: Model has no parameters to check device")

        model = self._setup_model_precision(model)
        self._apply_cict_token_to_model(model, cict_token)

        print(f"Model loaded successfully")

        # 添加FP16 hooks确保所有计算都在FP16精度下进行
        add_fp16_hooks(model)

        return model

    def load_quantized_model(self, quantized_checkpoint_path, w_bit=4, group_size=128,
                           quantize_type='all', **quantize_kwargs):
        """加载量化模型 - 新的三步骤逻辑，现在支持camera head"""
        print(f"Loading quantized VGGT model from: {quantized_checkpoint_path}")
        print(f"Quantization: {w_bit}-bit, group_size={group_size}, type={quantize_type}")
        print(f"Quantization config: {quantize_kwargs}")

        # 步骤1: 创建空的原始模型
        model = self._create_empty_model()

        # 步骤2: 将指定量化block内的linear层替换为WQLinear
        quantized_layers = self._quantize_specified_blocks(
            model=model,
            w_bit=w_bit,
            group_size=group_size,
            quantize_type=quantize_type,
            frame_blocks=quantize_kwargs.get('specific_frame_blocks'),
            global_blocks=quantize_kwargs.get('specific_global_blocks'),
            layer_types=quantize_kwargs.get('layer_types'),
            num_blocks=quantize_kwargs.get('num_blocks'),
            quantize_camera_head=quantize_kwargs.get('quantize_camera_head', False)  # 新增camera head支持
        )

        # 步骤3: 加载模型权重
        print("Step 3: Loading model weights...")
        print(f"Loading checkpoint from: {quantized_checkpoint_path}")
        cict_token = None
        if quantized_checkpoint_path.endswith('.safetensors'):
            from safetensors.torch import load_file
            checkpoint_state_dict = load_file(quantized_checkpoint_path, device="cpu")
            cict_token = self._extract_cict_token_from_state_dict(checkpoint_state_dict)
            del checkpoint_state_dict
        else:
            checkpoint_state_dict = torch.load(quantized_checkpoint_path, map_location="cpu")
            cict_token = self._extract_cict_token_from_state_dict(checkpoint_state_dict)
            del checkpoint_state_dict

        # 使用accelerate进行权重分发和加载
        device_map = infer_auto_device_map(
            model,
            no_split_module_classes=[
                "Block",  # VGGT模型中的主要Transformer块
                "Aggregator",  # VGGT的聚合器模块
                "AttnBlock",  # 注意力块
                "FeatureFusionBlock",  # 特征融合块
            ],
        )

        model = load_checkpoint_and_dispatch(
            model,
            checkpoint=quantized_checkpoint_path,
            device_map=device_map,
            offload_state_dict=True,
        )

        # 确保量化参数的数据类型一致性
        print("Ensuring quantization parameter data type consistency...")
        for name, module in model.named_modules():
            if hasattr(module, '__class__') and 'WQLinear' in str(module.__class__):
                # 强制转换所有量化相关参数为float16
                for attr_name in ['scales', 'scaled_zeros', 'zeros', '_scales', 'qzeros']:
                    if hasattr(module, attr_name):
                        attr = getattr(module, attr_name)
                        if attr is not None and hasattr(attr, 'half'):
                            setattr(module, attr_name, attr.half())
                        elif attr is not None and hasattr(attr, 'data') and attr.data.dtype != torch.float16:
                            attr.data = attr.data.half()

        print(f"Model loaded successfully on device: {next(model.parameters()).device}")
        print(f"Total quantized layers: {len(quantized_layers)}")
        self._apply_cict_token_to_model(model, cict_token)

        # 添加FP16 hooks确保所有计算都在FP16精度下进行
        add_fp16_hooks(model)

        return model

def main():
    """Main function to evaluate VGGT on CO3D dataset."""
    # Parse command-line arguments
    args = setup_args()

    # Set device and data type
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16  # 强制使用FP16，避免bfloat16导致类型不匹配

    # Load model using VGGTModelLoader class
    model_load_start = time.time()

    # 创建模型加载器实例
    model_loader = VGGTModelLoader(
        model_path=args.model_path,
        device=device,
        dtype=dtype,
        disable_cict_inference=args.disable_cict,
    )

    if args.quantized_checkpoint_path:
        print("Loading quantized VGGT model...")

        # 准备量化参数 - 简化参数传递
        quantize_kwargs = {}

        # 设置量化类型和具体blocks
        if args.vggt_quantize_mode == 'specific_blocks':
            if hasattr(args, 'specific_frame_blocks') and args.specific_frame_blocks:
                quantize_kwargs['specific_frame_blocks'] = [int(x) for x in args.specific_frame_blocks.split(',')]
                print(f"Frame blocks to quantize: {quantize_kwargs['specific_frame_blocks']}")
            if hasattr(args, 'specific_global_blocks') and args.specific_global_blocks:
                quantize_kwargs['specific_global_blocks'] = [int(x) for x in args.specific_global_blocks.split(',')]
                print(f"Global blocks to quantize: {quantize_kwargs['specific_global_blocks']}")

        # 设置量化层数
        if args.num_quantized_frame_blocks is not None:
            if 'num_blocks' not in quantize_kwargs:
                quantize_kwargs['num_blocks'] = {}
            quantize_kwargs['num_blocks']['frame'] = args.num_quantized_frame_blocks
        if args.num_quantized_global_blocks is not None:
            if 'num_blocks' not in quantize_kwargs:
                quantize_kwargs['num_blocks'] = {}
            quantize_kwargs['num_blocks']['global'] = args.num_quantized_global_blocks

        # 设置量化层类型
        if args.quantized_layers != 'all':
            quantize_kwargs['layer_types'] = args.quantized_layers.split(',')

        # 设置跳过fc1参数
        if args.skip_quantized_fc1:
            quantize_kwargs['skip_quantized_fc1'] = True

        # 设置跳过非specific layers参数
        if args.skip_non_specific_layers:
            quantize_kwargs['skip_non_specific_layers'] = True

        # 新增：设置camera head量化参数
        if args.quantize_camera_head:
            quantize_kwargs['quantize_camera_head'] = True
            print("Camera head quantization enabled")

        # 使用新的选择性权重合并方法
        model = model_loader.load_quantized_model_with_selective_merge(
            quantized_checkpoint_path=args.quantized_checkpoint_path,
            w_bit=4,
            group_size=128,
            quantize_type=args.vggt_quantize_mode,
            **quantize_kwargs
        )

        import gc
        gc.collect()
        torch.cuda.empty_cache()

        print("Successfully loaded quantized VGGT model with selective weight merging")

    else:
        # 使用VGGTModelLoader加载原始模型
        print("Loading original VGGT model...")
        model = model_loader.load_original_model()
        print("Successfully loaded original VGGT model using VGGTModelLoader")

    # 确保模型在评估模式
    model.eval()

    model_load_time = time.time() - model_load_start
    print(f"Model loading time: {model_load_time:.4f} seconds")
    print(f"Model loaded on device: {next(model.parameters()).device}")
    print(f"Model parameters dtype: {next(model.parameters()).dtype}")

    # Set random seeds
    set_random_seeds(args.seed)

    # Categories to evaluate
    SEEN_CATEGORIES = [
        "apple", "backpack", "banana", "baseballbat", "baseballglove",
        "bench", "bicycle", "bottle", "bowl", "broccoli",
        "cake", "car", "carrot", "cellphone", "chair",
        "cup", "donut", "hairdryer", "handbag", "hydrant",
        "keyboard", "laptop", "microwave", "motorcycle", "mouse",
        "orange", "parkingmeter", "pizza", "plant", "stopsign",
        "teddybear", "toaster", "toilet", "toybus", "toyplane",
        "toytrain", "toytruck", "tv", "umbrella", "vase", "wineglass",
    ]

    if args.debug:
        SEEN_CATEGORIES = ["parkingmeter"]

    per_category_results = {}
    total_evaluation_start = time.time()  # 总评估开始时间
    all_processing_times = []  # 存储所有序列的处理时间

    for category in SEEN_CATEGORIES:
        category_start_time = time.time()  # 类别开始时间
        print(f"Loading annotation for {category} test set")
        annotation_file = os.path.join(args.co3d_anno_dir, f"{category}_test.jgz")

        try:
            with gzip.open(annotation_file, "r") as fin:
                annotation = json.loads(fin.read())
        except FileNotFoundError:
            print(f"Annotation file not found for {category}, skipping")
            continue

        rError = []
        tError = []
        category_processing_times = []  # 当前类别的处理时间

        seq_names = sorted(list(annotation.keys()))
        if args.fast_eval and len(seq_names)>=10:
            seq_names = random.sample(seq_names, 10)
        seq_names = sorted(seq_names)

        print("Testing Sequences: ")
        print(seq_names)

        for seq_name in seq_names:
            seq_data = annotation[seq_name]
            print("-" * 50)
            print(f"Processing {seq_name} for {category} test set")
            if args.debug and not os.path.exists(os.path.join(args.co3d_dir, category, seq_name)):
                print(f"Skipping {seq_name} (not found)")
                continue

            seq_rError, seq_tError, seq_processing_time, seq_memory_stats = process_sequence(
                model, seq_name, seq_data, category, args.co3d_dir,
                args.min_num_images, args.num_frames, args.use_ba, device, dtype,
            )

            print("-" * 50)

            if seq_rError is not None and seq_tError is not None:
                rError.extend(seq_rError)
                tError.extend(seq_tError)
                category_processing_times.append(seq_processing_time)
                all_processing_times.append(seq_processing_time)

                # 打印内存统计信息
                print(f"Sequence {seq_name} memory stats:")
                print(f"  Peak GPU Memory: {seq_memory_stats['peak_gpu_memory_gb']:.2f} GB")
                print(f"  Peak CPU Memory: {seq_memory_stats['peak_cpu_memory_gb']:.2f} GB")

        if not rError:
            print(f"No valid sequences found for {category}, skipping")
            continue

        rError = np.array(rError)
        tError = np.array(tError)

        Auc_30, _ = calculate_auc_np(rError, tError, max_threshold=30)
        Auc_15, _ = calculate_auc_np(rError, tError, max_threshold=15)
        Auc_5, _ = calculate_auc_np(rError, tError, max_threshold=5)
        Auc_3, _ = calculate_auc_np(rError, tError, max_threshold=3)

        # 计算当前类别的平均处理时间
        category_avg_time = np.mean(category_processing_times) if category_processing_times else 0.0
        category_total_time = time.time() - category_start_time

        per_category_results[category] = {
            "rError": rError,
            "tError": tError,
            "Auc_30": Auc_30,
            "Auc_15": Auc_15,
            "Auc_5": Auc_5,
            "Auc_3": Auc_3,
            "avg_processing_time": category_avg_time,
            "total_category_time": category_total_time,
            "num_sequences": len(category_processing_times)
        }

        print("="*80)
        # Print results with colors
        GREEN = "\033[92m"
        RED = "\033[91m"
        BLUE = "\033[94m"
        BOLD = "\033[1m"
        RESET = "\033[0m"

        print(f"{BOLD}{BLUE}AUC of {category} test set:{RESET} {GREEN}{Auc_30:.4f} (AUC@30), {Auc_15:.4f} (AUC@15), {Auc_5:.4f} (AUC@5), {Auc_3:.4f} (AUC@3){RESET}")
        print(f"{BOLD}{BLUE}Timing for {category}:{RESET} {GREEN}Avg sequence time: {category_avg_time:.4f}s, Total category time: {category_total_time:.4f}s, Sequences: {len(category_processing_times)}{RESET}")

        mean_AUC_30_by_now = np.mean([per_category_results[category]["Auc_30"] for category in per_category_results])
        mean_AUC_15_by_now = np.mean([per_category_results[category]["Auc_15"] for category in per_category_results])
        mean_AUC_5_by_now = np.mean([per_category_results[category]["Auc_5"] for category in per_category_results])
        mean_AUC_3_by_now = np.mean([per_category_results[category]["Auc_3"] for category in per_category_results])
        print(f"{BOLD}{BLUE}Mean AUC of categories by now:{RESET} {RED}{mean_AUC_30_by_now:.4f} (AUC@30), {mean_AUC_15_by_now:.4f} (AUC@15), {mean_AUC_5_by_now:.4f} (AUC@5), {mean_AUC_3_by_now:.4f} (AUC@3){RESET}")
        print("="*80)

    total_evaluation_time = time.time() - total_evaluation_start

    # Print summary results
    print("\nSummary of AUC results:")
    print("-"*50)
    for category in sorted(per_category_results.keys()):
        result = per_category_results[category]
        print(f"{category:<15}: {result['Auc_30']:.4f} (AUC@30), {result['Auc_15']:.4f} (AUC@15), {result['Auc_5']:.4f} (AUC@5), {result['Auc_3']:.4f} (AUC@3) | Avg time: {result['avg_processing_time']:.4f}s")

    if per_category_results:
        mean_AUC_30 = np.mean([per_category_results[category]["Auc_30"] for category in per_category_results])
        mean_AUC_15 = np.mean([per_category_results[category]["Auc_15"] for category in per_category_results])
        mean_AUC_5 = np.mean([per_category_results[category]["Auc_5"] for category in per_category_results])
        mean_AUC_3 = np.mean([per_category_results[category]["Auc_3"] for category in per_category_results])

        # 计算时间统计
        overall_avg_time = np.mean(all_processing_times) if all_processing_times else 0.0
        total_sequences = len(all_processing_times)

        print("-"*50)
        print(f"Mean AUC: {mean_AUC_30:.4f} (AUC@30), {mean_AUC_15:.4f} (AUC@15), {mean_AUC_5:.4f} (AUC@5), {mean_AUC_3:.4f} (AUC@3)")
        print("-"*50)
        print(f"Timing Summary:")
        print(f"  Model loading time: {model_load_time:.4f} seconds")
        print(f"  Total evaluation time: {total_evaluation_time:.4f} seconds")
        print(f"  Average sequence processing time: {overall_avg_time:.4f} seconds")
        print(f"  Total sequences processed: {total_sequences}")
        print(f"  Sequences per second: {total_sequences / total_evaluation_time:.4f}")

    print(args.model_path)

if __name__ == "__main__":
    main()
