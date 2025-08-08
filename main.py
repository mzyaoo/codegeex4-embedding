import json
import sys

import uvicorn
from fastapi import FastAPI, Request
from pydantic import BaseModel
from typing import List

# 导入service中的模型
from service.embedding_model import EmbeddingModel
from service.rerank_model import RerankModel

# 读取配置
with open("config/config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

# embedding 模型路径地址
embedding_model_path = config["embedding_model_path"]

# rerank 模型路径地址
rerank_model_path = config["rerank_model_path"]

app = FastAPI()

# 全局模型实例
embedding_model_instance = None
rerank_model_instance = None


@app.on_event("startup")
async def startup_event():
    global embedding_model_instance, rerank_model_instance
    print("正在加载embedding模型...")
    embedding_model_instance = EmbeddingModel(embedding_model_path)
    print("正在加载rerank模型...")
    rerank_model_instance = RerankModel(rerank_model_path)
    print("模型加载完成！")


# embeddings 模型调用
@app.post("/zp_embed/v1/embeddings")
async def generate_embedding(request: Request):
    try:
        body = await request.json()
        # 模式 1: {"inputs": "..."} 返回 list[list[float]]
        if "inputs" in body:
            text = str(body["inputs"]).strip()
            if not text:
                return [[0.0] * 1024]  # EMBEDDING_SIZE
            vec = embedding_model_instance.get_embedding(text).tolist()
            return [vec]

        # 模式 2: {"input": "..."} 返回 OpenAI 格式
        elif "input" in body:
            text = str(body["input"]).strip()
            index = 0
            if not text:
                return {"data": [{"embedding": [0.0] * 1024, "index": index}]}
            vec = embedding_model_instance.get_embedding(text).tolist()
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
    
    try:
        # 使用service中的rerank方法
        rerank_results = rerank_model_instance.rerank(query, texts)
        
        # 创建doc到score的映射，保持原始顺序
        doc_score_map = {doc: score for doc, score in rerank_results}
        
        # 按原始顺序返回结果
        results = []
        for i, doc in enumerate(texts):
            score = doc_score_map.get(doc, 0.0)
            results.append({"index": i, "score": score})
        
        return results
    except Exception as e:
        # 如果出错，返回默认结果
        results = []
        for i in range(len(texts)):
            results.append({"index": i, "score": 0.0})
        return results

# 启动入口
if __name__ == "__main__":
    # 添加config和service目录到Python路径
    sys.path.extend(["service"])
    uvicorn.run("main:app", host="0.0.0.0", port=28080, reload=False)