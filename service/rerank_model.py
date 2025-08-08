import time

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

class RerankModel:
    def __init__(self, model_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
        self.model.eval()

    def rerank(self, query: str, docs: list[str]) -> list[tuple[str, float]]:
        if not docs:
            return []

        start_time = time.time()
        pairs = [(query, doc) for doc in docs]

        inputs = self.tokenizer.batch_encode_plus(
            pairs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits

        scores = logits.squeeze(-1).tolist()
        results = list(zip(docs, scores))

        print(f"rerank 计算耗时：{time.time() - start_time:.4f} 秒")

        return sorted(results, key=lambda x: x[1], reverse=True)
