# import pickle
# import torch
# from tqdm import tqdm
# from transformers import AutoTokenizer, AutoModel

# # === 输入/输出路径 ===
# input_pkl = "data/kitti/kitti_infos_val_with_text.pkl"
# output_pkl = "data/kitti/kitti_infos_val_with_text_word_feat_bert.pkl"

# # === 加载 BERT 模型 ===
# device = "cuda" if torch.cuda.is_available() else "cpu"
# model_name = "bert-base-uncased"  # 更适合提取 token-level
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModel.from_pretrained(model_name).to(device)
# model.eval()

# def encode_texts_with_tokens(texts):
#     """返回每条文本的 [句级特征, 词级特征]"""
#     batch_inputs = tokenizer(
#         texts,
#         padding=True,
#         truncation=True,
#         return_tensors="pt",
#         return_attention_mask=True
#     ).to(device)

#     with torch.no_grad():
#         outputs = model(**batch_inputs)

#     # outputs.last_hidden_state: [B, seq_len, hidden_dim]
#     # outputs.pooler_output: [B, hidden_dim] -> CLS向量
#     last_hidden = outputs.last_hidden_state  # 词级
#     cls_feat = outputs.pooler_output         # 句级
#     last_hidden = torch.nn.functional.normalize(last_hidden, dim=-1)
#     cls_feat = torch.nn.functional.normalize(cls_feat, dim=-1)

#     # 转为 numpy，返回 list 形式（每条句子一个 list）
#     token_features = []
#     for i, text in enumerate(texts):
#         # 获取有效 token 长度（去掉 padding）
#         mask = batch_inputs['attention_mask'][i].bool()
#         tokens = tokenizer.convert_ids_to_tokens(batch_inputs['input_ids'][i][mask])
#         feats = last_hidden[i][mask].cpu().numpy()  # [valid_len, hidden_dim]
#         token_features.append({
#             "tokens": tokens,
#             "features": feats
#         })

#     return cls_feat.cpu().numpy(), token_features


# # === 加载 infos ===
# with open(input_pkl, "rb") as f:
#     infos = pickle.load(f)

# # === 提取特征 ===
# for info in tqdm(infos, desc="Encoding BERT sentence & token features"):
#     annos = info["annos"]
#     if "texts" not in annos or len(annos["texts"]) == 0:
#         continue

#     texts = annos["texts"]

#     # 生成句子级特征 + token级特征
#     sent_feats, token_feats = encode_texts_with_tokens(texts)

#     # 存入 annos
#     annos["text_features_sentence"] = sent_feats           # shape [N, hidden_dim]
#     annos["text_features_tokens"] = token_feats            # list of dicts [{"tokens": [...], "features": np.ndarray}, ...]

# # === 保存新的 pkl ===
# with open(output_pkl, "wb") as f:
#     pickle.dump(infos, f)

# print(f"✅ 已保存带句级+词级BERT特征的文件到: {output_pkl}")






import pickle
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
import numpy as np

# === 输入/输出路径 ===
input_pkl = "data/kitti/kitti_infos_train_with_text.pkl"
output_pkl = "data/kitti/kitti_infos_train_with_text_word_feat_bert.pkl"

device = "cuda" if torch.cuda.is_available() else "cpu"

# === 模型加载 ===
# 1️⃣ 句子级模型（Sentence-BERT / MiniLM）
sent_model_name = "sentence-transformers/all-MiniLM-L6-v2"
sent_tokenizer = AutoTokenizer.from_pretrained(sent_model_name)
sent_model = AutoModel.from_pretrained(sent_model_name).to(device).eval()

# 2️⃣ 词级模型（BERT-base）
token_model_name = "bert-base-0uncased"
token_tokenizer = AutoTokenizer.from_pretrained(token_model_name)
token_model = AutoModel.from_pretrained(token_model_name).to(device).eval()


# === 特征提取函数 ===
def encode_sentence_features(texts):
    """提取句子级特征"""
    inputs = sent_tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = sent_model(**inputs)
        embeddings = outputs.last_hidden_state.mean(dim=1)  # [B, 384]
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
    return embeddings.cpu().numpy()


def encode_token_features(text):
    """提取单句的词级特征"""
    inputs = token_tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        outputs = token_model(**inputs)
        token_embeds = outputs.last_hidden_state.squeeze(0)  # [L, 768]
        token_embeds = torch.nn.functional.normalize(token_embeds, dim=-1)
    return token_embeds.cpu().numpy()


# === 加载 infos ===
with open(input_pkl, "rb") as f:
    infos = pickle.load(f)

# === 遍历每帧数据 ===
for info in tqdm(infos, desc="Encoding sentence & token BERT features"):
    annos = info["annos"]
    if "texts" not in annos or len(annos["texts"]) == 0:
        continue

    # 提取句级特征
    sent_feats = encode_sentence_features(annos["texts"])

    # 提取词级特征（每句一个矩阵）
    token_feats = [encode_token_features(t) for t in annos["texts"]]

    # 存入 annotation
    annos["text_sentence_features"] = sent_feats
    annos["text_token_features"] = np.array(token_feats, dtype=object)

# === 保存结果 ===
with open(output_pkl, "wb") as f:
    pickle.dump(infos, f)

print(f"✅ 已保存带句级+词级BERT特征的文件到: {output_pkl}")




