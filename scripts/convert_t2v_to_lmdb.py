"""
将 Wan2.1-T2V 生成的视频数据转换为 Causal-Forcing 训练所需的 LMDB 格式。

用法:
    python scripts/convert_t2v_to_lmdb.py --data_dir /path/to/merged --output_dir /path/to/lmdb
    torchrun --nproc_per_node=8 scripts/convert_t2v_to_lmdb.py --data_dir /path/to/merged --output_dir /path/to/lmdb
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import lmdb
import imageio

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)
os.chdir(PROJECT_DIR)

from utils.wan_wrapper import WanVAEWrapper

def log(msg):
    rank = os.environ.get("RANK", "0")
    print(f"[{time.strftime('%F %T')}] [rank={rank}] {msg}", flush=True)

def load_metadata(data_dir):
    metadata_path = os.path.join(data_dir, "metadata.jsonl")
    samples = []
    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            samples.append({"prompt": item["prompt"], "video_file": item["video_file"]})
    return samples

def read_video_frames(video_path, num_frames=81):
    reader = imageio.get_reader(video_path, "ffmpeg")
    frames = []
    for i, frame in enumerate(reader):
        if i >= num_frames:
            break
        frames.append(frame)
    reader.close()
    if len(frames) < num_frames:
        log(f"警告: {video_path} 只有 {len(frames)} 帧，期望 {num_frames} 帧，跳过")
        return None
    video = np.stack(frames, axis=0)
    video = torch.from_numpy(video).float()
    video = video.permute(0, 3, 1, 2)  # [T, C, H, W]
    video = video.permute(1, 0, 2, 3)  # [C, T, H, W]
    video = video / 127.5 - 1.0
    return video

def write_shard(shard_dir, latents_list, prompts_list):
    os.makedirs(shard_dir, exist_ok=True)
    map_size = len(latents_list) * 5 * 1024 * 1024 + 100 * 1024 * 1024
    env = lmdb.open(shard_dir, map_size=map_size)
    with env.begin(write=True) as txn:
        for i, (latent, prompt) in enumerate(zip(latents_list, prompts_list)):
            txn.put(f"latents_{i}_data".encode(), latent.tobytes())
            txn.put(f"prompts_{i}_data".encode(), prompt.encode("utf-8"))
        n = len(latents_list)
        if n > 0:
            sample_shape = latents_list[0].shape
            full_shape = (n,) + sample_shape
            shape_str = " ".join(map(str, full_shape))
            txn.put(b"latents_shape", shape_str.encode())
            txn.put(b"prompts_shape", shape_str.encode())
    env.close()
    log(f"  写入 shard: {shard_dir}, 样本数: {n}")

def main():
    parser = argparse.ArgumentParser(description="Wan2.1-T2V -> LMDB")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--shard_size", type=int, default=600)
    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--local_rank", type=int, default=-1)
    args = parser.parse_args()

    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed:
        torch.distributed.init_process_group(backend="nccl")
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        world_size = 1
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    log(f"初始化完成: rank={rank}, world_size={world_size}, device={device}")

    samples = load_metadata(args.data_dir)
    total_samples = len(samples)
    log(f"总样本数: {total_samples}")

    my_indices = list(range(rank, total_samples, world_size))
    log(f"本 rank 负责 {len(my_indices)} 个样本")

    log("加载 Wan VAE ...")
    vae = WanVAEWrapper()
    vae = vae.to(device=device, dtype=torch.bfloat16)
    vae.eval()
    log("VAE 加载完成")

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
    if distributed:
        torch.distributed.barrier()

    video_dir = os.path.join(args.data_dir, "videos")
    latents_buffer = []
    prompts_buffer = []
    shard_counter = 0
    processed_count = 0
    error_count = 0

    with torch.no_grad():
        for step, idx in enumerate(my_indices):
            sample = samples[idx]
            video_path = os.path.join(video_dir, sample["video_file"])
            prompt = sample["prompt"]
            try:
                video = read_video_frames(video_path, num_frames=args.num_frames)
                if video is None:
                    error_count += 1
                    continue
                video = video.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                latent = vae.encode_to_latent(video)
                latent = latent.squeeze(0).cpu().to(torch.float16).numpy()
                latents_buffer.append(latent)
                prompts_buffer.append(prompt)
                processed_count += 1
                if len(latents_buffer) >= args.shard_size:
                    shard_name = f"shard_r{rank}_{shard_counter:04d}"
                    shard_dir = os.path.join(args.output_dir, shard_name)
                    write_shard(shard_dir, latents_buffer, prompts_buffer)
                    latents_buffer = []
                    prompts_buffer = []
                    shard_counter += 1
            except Exception as e:
                log(f"处理 {video_path} 时出错: {e}")
                error_count += 1
                continue
            if (step + 1) % 10 == 0:
                log(f"进度: {step+1}/{len(my_indices)}, 已处理: {processed_count}, 错误: {error_count}, 缓冲: {len(latents_buffer)}")

    if len(latents_buffer) > 0:
        shard_name = f"shard_r{rank}_{shard_counter:04d}"
        shard_dir = os.path.join(args.output_dir, shard_name)
        write_shard(shard_dir, latents_buffer, prompts_buffer)
        shard_counter += 1

    log(f"完成! 已处理: {processed_count}, 错误: {error_count}, 写入 {shard_counter} 个 shard")

    if distributed:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()

if __name__ == "__main__":
    main()
