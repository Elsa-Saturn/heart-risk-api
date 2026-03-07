from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, List
import numpy as np
from transformers import pipeline
import shap
import os

app = FastAPI(title="NYUTron Heart Attack Risk API")

MODEL_REPO = "zzzxh112/nyutron"  # 你的 Hugging Face 私有模型

hf_token = os.getenv("HF_TOKEN", "")  # 从 Railway 环境变量读取 token

print("Loading NYUTron model...")
classifier = None
try:
    classifier = pipeline(
        "text-classification",
        model=MODEL_REPO,
        tokenizer=MODEL_REPO,
        return_all_scores=True,
        token=hf_token if hf_token else None,
        device="cpu"
    )
    print("Model loaded successfully.")
except Exception as e:
    print(f"Model loading failed: {str(e)}")

class PatientText(BaseModel):
    text: str

def get_positive_prob(result: List[Dict]):
    for item in result:
        label = item.get("label", "").upper()
        if label in ["LABEL_1", "POSITIVE", "1", "HIGH_RISK"]:
            return float(item["score"])
    return max(float(item["score"]) for item in result) if result else 0.0

@app.post("/predict")
async def predict_risk(input_data: PatientText):
    if classifier is None:
        raise HTTPException(500, "模型加载失败")

    text = input_data.text.strip()
    if not text:
        raise HTTPException(400, "患者描述不能为空")

    try:
        raw_result = classifier(text)[0]
        prob = get_positive_prob(raw_result)
    except Exception as e:
        raise HTTPException(500, f"预测失败: {str(e)}")

    if prob < 0.3:
        level = "低风险"
    elif prob < 0.6:
        level = "中风险"
    else:
        level = "高风险"

    # SHAP 部分（可选，如果内存够）
    explanation = "模型重点关注的关键词："
    try:
        def predict_fn(texts):
            return np.array([get_positive_prob(classifier(t)[0]) for t in texts])
        explainer = shap.Explainer(predict_fn, masker=shap.maskers.Text())
        shap_values = explainer([text])
        # 简化处理，实际可扩展
        explanation += "（SHAP 计算成功，但简化输出）"
    except:
        explanation += "SHAP 计算失败（可忽略）"

    return {
        "heart_attack_probability": round(prob, 4),
        "risk_level": level,
        "model_explanation": explanation,
        "input_text": text
    }
