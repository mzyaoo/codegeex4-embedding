from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np

# 设置设备
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class EmbeddingModel:
    def __init__(self, model_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).to(device)
        self.model.eval()

    def get_embedding(self, text: str) -> np.ndarray:
        import time
        start_time = time.time()

        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            embedding = outputs.last_hidden_state[:, 0, :]

        embedding_np = embedding[0].cpu().numpy()
        print(f"生成嵌入耗时：{time.time() - start_time:.4f} 秒")
        return embedding_np
