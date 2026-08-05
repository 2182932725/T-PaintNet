# 验证BLIP2是否能正常加载
from transformers import Blip2Processor, Blip2ForConditionalGeneration
import torch

# 检查量化支持
print("8位量化支持:", hasattr(torch, 'int8'))
print("CUDA可用:", torch.cuda.is_available())

# 测试加载小模型
try:
    processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
    print("Processor加载成功")
    
    # 测试模型加载（使用量化减少内存）
    model = Blip2ForConditionalGeneration.from_pretrained(
        "Salesforce/blip2-opt-2.7b",
        torch_dtype=torch.float16,
        device_map="auto",
        load_in_8bit=True  # 使用8位量化
    )
    print("BLIP2模型加载成功！")
    
except Exception as e:
    print(f"加载失败: {e}")