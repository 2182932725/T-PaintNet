import pickle
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

# === 输入/输出路径 ===
input_pkl = "data/kitti/kitti_infos_val_with_text.pkl"
output_pkl = "data/kitti/kitti_infos_val_with_text_feat_bert.pkl"

# === 加载 BERT 模型 ===
device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "sentence-transformers/all-MiniLM-L6-v2"  # 推荐轻量高效模型
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).to(device)
model.eval()

def encode_texts_bert(texts):
    """将多条文本编码成特征向量"""
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        # 使用 [CLS] token 的输出或平均池化（Sentence-BERT推荐平均池化）
        embeddings = outputs.last_hidden_state.mean(dim=1)
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
    return embeddings.cpu().numpy()

# === 加载 infos ===
with open(input_pkl, "rb") as f:
    infos = pickle.load(f)

# === 提取特征 ===
for info in tqdm(infos, desc="Encoding BERT text features"):
    annos = info["annos"]
    if "texts" not in annos or len(annos["texts"]) == 0:
        continue
    annos["text_features"] = encode_texts_bert(annos["texts"])

# === 保存新的 pkl ===
with open(output_pkl, "wb") as f:
    pickle.dump(infos, f)

print(f"✅ 已保存带BERT特征的文件到: {output_pkl}")
