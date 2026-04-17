import lmdb
import numpy as np

env = lmdb.open('/apdcephfs/wx_feature/home/cedricnie/data/lmdb_1219/shard_0/', readonly=True, lock=False)
txn = env.begin()

latents_shape = txn.get(b'latents_shape')
prompts_shape = txn.get(b'prompts_shape')
print("latents_shape:", latents_shape.decode() if latents_shape else None)
print("prompts_shape:", prompts_shape.decode() if prompts_shape else None)

prompt_data = txn.get(b'prompts_0_data')
print("prompt_0:", prompt_data.decode()[:200] if prompt_data else None)

# 检查latent数据
latent_data = txn.get(b'latents_0_data')
if latent_data:
    arr = np.frombuffer(latent_data, dtype=np.float16)
    print("latent_0 total elements:", arr.shape[0])
    shape_str = latents_shape.decode()
    shape = tuple(map(int, shape_str.split()))
    print("per-sample shape:", shape[1:])
    print("expected elements per sample:", np.prod(shape[1:]))

env.close()
