from langchain_chroma import Chroma
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
import os

# 設定你的環境變數
os.environ["NVIDIA_API_KEY"] = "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"

# 初始化 Embedding
embeddings = NVIDIAEmbeddings(model="nvidia/nv-embed-v1")

# 載入資料庫
vector_db = Chroma(
    persist_directory="./fubon_vector_db", 
    embedding_function=embeddings
)

# 💡 關鍵指令：獲取資料庫內所有資料的數量
count = vector_db._collection.count()
print(f"📊 目前資料庫中共有 {count} 筆方案資料。")

all_data = vector_db.get()
metadatas = all_data['metadatas']

# 假設你在匯入時有設定 'plan_name' 這個標籤
unique_plans = set([m['plan_name'] for m in metadatas if 'plan_name' in m])

print(f"✨ 發現不重複的方案共有 {len(unique_plans)} 個：")
for plan in unique_plans:
    print(f" - {plan}")

    # 1. 抓取資料庫中的所有內容
all_contents = vector_db.get()

# 2. 檢查第一筆資料的標籤到底叫什麼名字
if all_contents['metadatas']:
    first_metadata = all_contents['metadatas'][0]
    print(f"🔍 發現資料中的標籤欄位有：{list(first_metadata.keys())}")
    print(f"📄 第一筆資料的標籤內容範例：{first_metadata}")
else:
    print("⚠️ 警告：這 76 筆資料完全沒有標籤！")