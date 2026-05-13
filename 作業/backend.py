import os
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

# ⚠️ 確保這裡是 import 你的 rag.py 裡面的 FubonConsultant
from rag import FubonConsultant 

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 初始化機器人
bot = FubonConsultant("sp-trwa-rss-1.xml")

# 定義要接收的所有欄位 (對應前端的 JSON)
class ChatRequest(BaseModel):
    country: str
    region: str = "無"
    age: int
    job: str
    activity: str
    dates: str
    conditions: str = "無"

@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    # 💡 關鍵修正：將前端傳來的資料轉成「字典 (dict)」
    info_dict = req.model_dump()
    
    # 將字典傳給 rag.py
    reply = bot.get_response_for_web(info_dict) 
    
    return {"reply": reply}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000 ,reload=False)