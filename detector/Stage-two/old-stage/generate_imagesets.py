"""
生成 refer-kitti 数据集的 ImageSets 文件
"""
import os
from pathlib import Path
import random


def generate_imagesets(data_root, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """
    自动扫描 refer-kitti 数据集并生成 train/val/test 划分
    
    Args:
        data_root: refer-kitti 数据集根目录
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
    """
    data_root = Path(data_root)
    kitti_root = data_root / 'KITTI'
    velodyne_path = kitti_root / 'training' / 'velodyne'
    
    if not velodyne_path.exists():
        print(f"Error: {velodyne_path} does not exist!")
        return
    
    # 收集所有样本
    all_samples = []
    
    print("Scanning dataset...")
    for seq_dir in sorted(velodyne_path.iterdir()):
        if not seq_dir.is_dir():
            continue
        
        seq_id = seq_dir.name
        bin_files = sorted(seq_dir.glob('*.bin'))
        
        print(f"  Sequence {seq_id}: {len(bin_files)} frames")
        
        for bin_file in bin_files:
            frame_id = bin_file.stem
            sample_id = f"{seq_id}/{frame_id}"
            all_samples.append(sample_id)
    
    print(f"\nTotal samples found: {len(all_samples)}")
    
    # 打乱样本
    random.seed(42)  # 固定随机种子以保证可重复性
    random.shuffle(all_samples)
    
    # 计算划分点
    total = len(all_samples)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    train_samples = all_samples[:train_end]
    val_samples = all_samples[train_end:val_end]
    test_samples = all_samples[val_end:]
    
    print(f"\nSplit statistics:")
    print(f"  Train: {len(train_samples)} samples ({len(train_samples)/total*100:.1f}%)")
    print(f"  Val:   {len(val_samples)} samples ({len(val_samples)/total*100:.1f}%)")
    print(f"  Test:  {len(test_samples)} samples ({len(test_samples)/total*100:.1f}%)")
    
    # 创建 ImageSets 目录
    imagesets_dir = data_root / 'ImageSets'
    imagesets_dir.mkdir(exist_ok=True)
    
    # 保存文件
    def save_imageset(samples, filename):
        filepath = imagesets_dir / filename
        with open(filepath, 'w') as f:
            for sample in samples:
                f.write(sample + '\n')
        print(f"  Saved: {filepath}")
    
    print("\nSaving ImageSets...")
    save_imageset(train_samples, 'train.txt')
    save_imageset(val_samples, 'val.txt')
    save_imageset(test_samples, 'test.txt')
    
    # 保存 trainval
    trainval_samples = train_samples + val_samples
    save_imageset(trainval_samples, 'trainval.txt')
    
    print("\nDone! ImageSets created successfully.")
    
    # 打印示例
    print("\nExample entries in train.txt:")
    for i, sample in enumerate(train_samples[:5]):
        print(f"  {sample}")
    if len(train_samples) > 5:
        print(f"  ...")


def generate_imagesets_by_sequence(data_root, train_seqs=None, val_seqs=None, test_seqs=None):
    """
    按序列划分数据集（更推荐的方式，避免时序信息泄露）
    
    Args:
        data_root: refer-kitti 数据集根目录
        train_seqs: 训练集序列列表，如 ['0000', '0001', '0002']
        val_seqs: 验证集序列列表
        test_seqs: 测试集序列列表
    """
    data_root = Path(data_root)
    kitti_root = data_root / 'KITTI'
    velodyne_path = kitti_root / 'training' / 'velodyne'
    
    if not velodyne_path.exists():
        print(f"Error: {velodyne_path} does not exist!")
        return
    
    # 获取所有序列
    all_sequences = sorted([d.name for d in velodyne_path.iterdir() if d.is_dir()])
    print(f"Found {len(all_sequences)} sequences: {all_sequences}")
    
    # 如果没有指定划分，自动划分
    if train_seqs is None:
        total_seqs = len(all_sequences)
        train_count = int(total_seqs * 0.7)
        val_count = int(total_seqs * 0.15)
        
        train_seqs = all_sequences[:train_count]
        val_seqs = all_sequences[train_count:train_count+val_count]
        test_seqs = all_sequences[train_count+val_count:]
    
    print(f"\nSequence split:")
    print(f"  Train sequences: {train_seqs}")
    print(f"  Val sequences:   {val_seqs}")
    print(f"  Test sequences:  {test_seqs}")
    
    # 收集每个划分的样本
    def collect_samples(sequences):
        samples = []
        for seq_id in sequences:
            seq_dir = velodyne_path / seq_id
            if not seq_dir.exists():
                print(f"Warning: sequence {seq_id} not found")
                continue
            
            bin_files = sorted(seq_dir.glob('*.bin'))
            for bin_file in bin_files:
                frame_id = bin_file.stem
                samples.append(f"{seq_id}/{frame_id}")
        return samples
    
    train_samples = collect_samples(train_seqs)
    val_samples = collect_samples(val_seqs)
    test_samples = collect_samples(test_seqs)
    
    total = len(train_samples) + len(val_samples) + len(test_samples)
    print(f"\nSample statistics:")
    print(f"  Train: {len(train_samples)} samples ({len(train_samples)/total*100:.1f}%)")
    print(f"  Val:   {len(val_samples)} samples ({len(val_samples)/total*100:.1f}%)")
    print(f"  Test:  {len(test_samples)} samples ({len(test_samples)/total*100:.1f}%)")
    
    # 创建 ImageSets 目录
    imagesets_dir = data_root / 'ImageSets'
    imagesets_dir.mkdir(exist_ok=True)
    
    # 保存文件
    def save_imageset(samples, filename):
        filepath = imagesets_dir / filename
        with open(filepath, 'w') as f:
            for sample in samples:
                f.write(sample + '\n')
        print(f"  Saved: {filepath}")
    
    print("\nSaving ImageSets...")
    save_imageset(train_samples, 'train.txt')
    save_imageset(val_samples, 'val.txt')
    save_imageset(test_samples, 'test.txt')
    
    # 保存 trainval
    trainval_samples = train_samples + val_samples
    save_imageset(trainval_samples, 'trainval.txt')
    
    print("\nDone! ImageSets created successfully.")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate ImageSets for refer-kitti dataset')
    parser.add_argument('--data_root', type=str, required=True,
                        help='Path to refer-kitti dataset root')
    parser.add_argument('--split_method', type=str, default='sequence', choices=['random', 'sequence'],
                        help='Split method: random or sequence')
    parser.add_argument('--train_ratio', type=float, default=0.7,
                        help='Train ratio for random split (default: 0.7)')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                        help='Val ratio for random split (default: 0.15)')
    parser.add_argument('--train_seqs', type=str, nargs='+', default=None,
                        help='Train sequences for sequence split (e.g., 0000 0001 0002)')
    parser.add_argument('--val_seqs', type=str, nargs='+', default=None,
                        help='Val sequences for sequence split')
    parser.add_argument('--test_seqs', type=str, nargs='+', default=None,
                        help='Test sequences for sequence split')
    
    args = parser.parse_args()
    
    if args.split_method == 'random':
        test_ratio = 1.0 - args.train_ratio - args.val_ratio
        generate_imagesets(
            args.data_root,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=test_ratio
        )
    else:
        generate_imagesets_by_sequence(
            args.data_root,
            train_seqs=args.train_seqs,
            val_seqs=args.val_seqs,
            test_seqs=args.test_seqs
        )