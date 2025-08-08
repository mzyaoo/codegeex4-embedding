import json

import uvicorn
from fastapi import FastAPI, Request
from pydantic import BaseModel
from typing import List
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

# 读取配置
with open("config/config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

# embedding 模型路径地址
embedding_model_path = config["embedding_model_path"]

# rerank 模型路径地址
rerank_model_path = config["rerank_model_path"]

app = FastAPI()

# embedding 模型
EMBEDDING_SIZE = 1024

embedding_tokenizer = AutoTokenizer.from_pretrained(embedding_model_path)
embedding_model = AutoModel.from_pretrained(embedding_model_path)
embedding_model.eval()

# rerank 模型
rerank_tokenizer = AutoTokenizer.from_pretrained(rerank_model_path)
rerank_model = AutoModelForSequenceClassification.from_pretrained(rerank_model_path)
rerank_model.eval()


def get_embedding(text: str) -> List[float]:
    inputs = embedding_tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = embedding_model(**inputs)
        embeddings = outputs.last_hidden_state[:, 0, :]
        return embeddings[0].numpy().tolist()


# embeddings 模型调用
@app.post("/zp_embed/v1/embeddings")
async def generate_embedding(request: Request):
    try:
        body = await request.json()
        # 模式 1: {"inputs": "..."} 返回 list[list[float]]
        if "inputs" in body:
            text = str(body["inputs"]).strip()
            if not text:
                return [[0.0] * EMBEDDING_SIZE]
            vec = get_embedding(text)
            return [vec]

        # 模式 2: {"input": "..."} 返回 OpenAI 格式
        elif "input" in body:
            text = str(body["input"]).strip()
            index = 0
            if not text:
                return {"data": [{"embedding": [0.0] * EMBEDDING_SIZE, "index": index}]}
            vec = get_embedding(text)
            return {
                "data": [{
                    "embedding": vec,
                    "index": index
                }]
            }

        else:
            return {"error": "Missing required field: 'inputs' or 'input'."}

    except Exception as e:
        return {"error": f"Failed to process embedding: {str(e)}"}


class RerankRequest(BaseModel):
    query: str
    texts: List[str]
    truncate: bool = True


# rerank 模型调用
@app.post("/bce_rerank/rerank")
async def rerank(req: RerankRequest):
    query = req.query.strip()
    texts = req.texts
    results = []

    for i, doc in enumerate(texts):
        try:
            inputs = rerank_tokenizer(query, doc, return_tensors="pt", truncation=req.truncate, padding=True,
                                      max_length=512)
            with torch.no_grad():
                logits = rerank_model(**inputs).logits
                score = logits[0].item()
            results.append({"index": i, "score": score})
        except Exception as e:
            results.append({"index": i, "score": 0.0})

    return results

# 启动入口
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=28080, reload=False)
