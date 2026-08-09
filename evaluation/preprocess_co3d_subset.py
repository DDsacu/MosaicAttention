# Modified from https://github.com/amyxlase/relpose-plus-plus/blob/main/preprocess/preprocess_co3d.py


"""
Usage:
    python -m preprocess.preprocess_co3d --category all \
        --co3d_v2_dir /path/to/co3d_v2
"""
import argparse
import gzip
import json
import os
import os.path as osp
from glob import glob

import ipdb
import matplotlib.pyplot as plt
import numpy as np
from tqdm.auto import tqdm

# fmt: off
CATEGORIES = [
    "apple", "backpack", "ball", "banana", "baseballbat", "baseballglove",
    "bench", "bicycle", "book", "bottle", "bowl", "broccoli", "cake", "car", "carrot",
    "cellphone", "chair", "couch", "cup", "donut", "frisbee", "hairdryer", "handbag",
    "hotdog", "hydrant", "keyboard", "kite", "laptop", "microwave", "motorcycle",
    "mouse", "orange", "parkingmeter", "pizza", "plant", "remote", "sandwich",
    "skateboard", "stopsign", "suitcase", "teddybear", "toaster", "toilet", "toybus",
    "toyplane", "toytrain", "toytruck", "tv", "umbrella", "vase", "wineglass",
]
# fmt: on


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, default="apple")
    parser.add_argument("--output_dir", type=str, default="data/co3d_v2_annotations")
    parser.add_argument("--co3d_v2_dir", type=str, default="data/co3d_v2")
    parser.add_argument(
        "--min_quality",
        type=float,
        default=0.5,
        help="Minimum viewpoint quality score.",
    )
    parser.add_argument(
        "--prefer_dev",
        action="store_true",
        help="优先使用dev集合的文件，否则使用test集合",
    )
    return parser


def find_set_lists_file(category_dir):
    """查找可用的set_lists文件"""
    set_lists_dir = osp.join(category_dir, "set_lists")
    if not osp.exists(set_lists_dir):
        return None

    # 按优先级查找文件
    # 1. 首先尝试找fewview_dev文件（原始脚本使用的）
    fewview_dev = osp.join(set_lists_dir, "set_lists_fewview_dev.json")
    if osp.exists(fewview_dev):
        return fewview_dev

    # 2. 查找所有可用的set_lists文件
    all_files = glob(osp.join(set_lists_dir, "set_lists_*.json"))
    if not all_files:
        return None

    # 3. 优先选择dev文件
    dev_files = [f for f in all_files if "dev" in f]
    if dev_files:
        return dev_files[0]  # 返回第一个dev文件

    # 4. 如果没有dev文件，返回任何可用的文件
    return all_files[0]


def process_poses(co3d_dir, category, output_dir, min_quality, prefer_dev=True):
    category_dir = osp.join(co3d_dir, category)
    print(f"Processing category: {category}")

    # 检查必要的文件是否存在
    frame_file = osp.join(category_dir, "frame_annotations.jgz")
    sequence_file = osp.join(category_dir, "sequence_annotations.jgz")

    if not osp.exists(frame_file) or not osp.exists(sequence_file):
        print(f"  Warning: Missing required files for {category}, skipping...")
        return False

    # 动态查找set_lists文件
    subset_lists_file = find_set_lists_file(category_dir)
    if not subset_lists_file:
        print(f"  Warning: No set_lists files found for {category}, skipping...")
        return False

    print(f"  Using set_lists file: {osp.basename(subset_lists_file)}")

    try:
        # 加载数据
        with open(subset_lists_file) as f:
            subset_lists_data = json.load(f)

        with gzip.open(sequence_file, "r") as fin:
            sequence_data = json.loads(fin.read())

        with gzip.open(frame_file, "r") as fin:
            frame_data = json.loads(fin.read())

        # 处理帧数据
        frame_data_processed = {}
        for f_data in frame_data:
            sequence_name = f_data["sequence_name"]
            if sequence_name not in frame_data_processed:
                frame_data_processed[sequence_name] = {}
            frame_data_processed[sequence_name][f_data["frame_number"]] = f_data

        # 筛选高质量序列
        good_quality_sequences = set()
        for seq_data in sequence_data:
            if seq_data["viewpoint_quality_score"] > min_quality:
                good_quality_sequences.add(seq_data["sequence_name"])

        # 确定可用的子集
        available_subsets = list(subset_lists_data.keys())
        if not available_subsets:
            print(f"  Warning: No subsets found in {osp.basename(subset_lists_file)} for {category}")
            return False

        # 确定要处理的子集
        subsets_to_process = []
        if "train" in available_subsets:
            subsets_to_process.append("train")
        if "test" in available_subsets:
            subsets_to_process.append("test")

        # 如果没有标准子集，使用可用的任何子集
        if not subsets_to_process and available_subsets:
            print(f"  Note: Using non-standard subsets: {available_subsets}")
            subsets_to_process = available_subsets

        # 处理每个子集
        for subset in subsets_to_process:
            category_data = {}  # {sequence_name: [{filepath, R, T}]}
            processed_count = 0

            for item in subset_lists_data[subset]:
                # 处理不同格式的数据
                if isinstance(item, list) and len(item) >= 3:
                    seq_name, frame_number, filepath = item[0], item[1], item[2]
                elif isinstance(item, dict) and "sequence_name" in item and "frame_number" in item and "filepath" in item:
                    seq_name = item["sequence_name"]
                    frame_number = item["frame_number"]
                    filepath = item["filepath"]
                else:
                    continue  # 跳过无法识别的格式

                if seq_name not in good_quality_sequences:
                    continue

                if seq_name not in category_data:
                    category_data[seq_name] = []

                # 检查帧数据是否存在
                if seq_name not in frame_data_processed or frame_number not in frame_data_processed[seq_name]:
                    continue

                frame_data = frame_data_processed[seq_name][frame_number]

                # 检查视点数据是否完整
                if "viewpoint" not in frame_data or not all(k in frame_data["viewpoint"] for k in ["R", "T", "focal_length", "principal_point"]):
                    continue

                category_data[seq_name].append(
                    {
                        "filepath": filepath,
                        "R": frame_data["viewpoint"]["R"],
                        "T": frame_data["viewpoint"]["T"],
                        "focal_length": frame_data["viewpoint"]["focal_length"],
                        "principal_point": frame_data["viewpoint"]["principal_point"],
                    }
                )
                processed_count += 1

            # 只有当处理了足够的数据时才保存
            if processed_count > 0:
                # 创建输出目录（如果不存在）
                os.makedirs(output_dir, exist_ok=True)

                output_file = osp.join(output_dir, f"{category}_{subset}.jgz")
                with gzip.open(output_file, "w") as f:
                    f.write(json.dumps(category_data).encode("utf-8"))
                print(f"  Saved {processed_count} frames for {category}/{subset} to {output_file}")
            else:
                print(f"  Warning: No valid frames processed for {category}/{subset}")

        return True

    except Exception as e:
        print(f"  Error processing {category}: {str(e)}")
        return False


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    if args.category == "all":
        categories = CATEGORIES
    else:
        categories = [args.category]

    successful = 0
    failed = 0

    for category in tqdm(categories, desc="Processing categories"):
        result = process_poses(
            co3d_dir=args.co3d_v2_dir,
            category=category,
            output_dir=args.output_dir,
            min_quality=args.min_quality,
            prefer_dev=args.prefer_dev,
        )
        if result:
            successful += 1
        else:
            failed += 1

    print(f"\nProcessing complete: {successful} categories successful, {failed} categories failed")