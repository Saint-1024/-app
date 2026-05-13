import os
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

# 1. 設定你的 NVIDIA API Key
os.environ["NVIDIA_API_KEY"] = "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"

# 2. 結構化所有方案 (A ~ F)
fubon_docs = [
    Document(
        page_content="""富邦旅平險 方案A (旗艦型)：
        - 身故失能保障：1200~1500萬
        - 傷害醫療費用：120~150萬
        - 海外突發疾病(含法定傳染病)：住院100萬、門診2.4萬、急診6萬
        - 班機延誤：6,000元 (延誤4小時以上)
        - 旅程取消/更改：實支實付10萬
        - 行李延誤/損失：6,000元
        - 特色保障：包含行動電話被竊(3000)、信用卡盜用(3萬)、居家火災臨時住宿(2萬)。
        - 適合對象：高保額需求、長程旅行、或前往治安較差地區的旅客。""",
        metadata={"plan": "A", "type": "Flagship"}
    ),
    Document(
        page_content="""富邦旅平險 方案B (小資入門型)：
        - 身故失能保障：200~1500萬
        - 傷害醫療費用：20~150萬
        - 海外突發疾病(含法定傳染病)：住院16~120萬、門診3200元~2.4萬、急診8000元~6萬
        - 班機延誤：1,000元 (延誤4小時以上)
        - 旅程取消/更改：1萬
        - 行李延誤/損失：1,000元~2,000元
        - 特色保障：保費最便宜，基本意外與醫療保障。
        - 適合對象：預算有限、短程旅行、或前往低風險國家的旅客。""",
        metadata={"plan": "B", "type": "Basic"}
    ),
    Document(
        page_content="""富邦旅平險 方案C (進階平衡型)：
        - 身故失能保障：300~1500萬
        - 傷害醫療費用：30~150萬
        - 海外突發疾病(含法定傳染病)：住院24~120萬、門診4800元~2.4萬、急診1.2萬~6萬
        - 班機延誤：3,000元 (延誤4小時以上)
        - 旅程取消/更改：3萬
        - 行李延誤/損失：3,000元 / 5,000元
        - 特色保障：包含食物中毒(3000)、居家火災(1萬)。
        - 適合對象：追求CP值、希望有適度旅遊不便險保障的旅客。""",
        metadata={"plan": "C", "type": "Standard"}
    ),
    Document(
        page_content="""富邦旅平險 方案D (申根推薦型)：
        - 限制條件：限滿18歲。
        - 身故失能保障：600~1500萬
        - 傷害醫療費用：60~150萬
        - 海外突發疾病(含法定傳染病)：住院48~120萬、門診9600元~2.4萬、急診2.4萬~6萬
        - 班機延誤：6,000元 (延誤4小時以上)
        - 旅程取消/更改：6萬
        - 緊急救援費用：100萬 (實支實付)
        - 特色保障：符合申根區醫療保險要求，高額緊急救援。
        - 適合對象：前往歐洲申根國家、需要符合簽証保險證明的旅客。""",
        metadata={"plan": "D", "type": "Schengen"}
    ),
    Document(
        page_content="""富邦旅平險 方案E (15足歲以下孩童專用)：
        - 身故保障：喪葬費用69萬
        - 傷害醫療費用：5萬
        - 海外突發疾病(含法定傳染病)：住院5萬、門診1000元、急診2500元
        - 班機延誤：3,000元 (延誤4小時以上)
        - 旅程取消/更改：3萬
        - 行李延誤/損失：3,000元 / 5,000元
        - 特色保障：針對孩童設計，包含食物中毒(3000)。
        - 適合對象：15足歲以下孩童，家庭旅遊隨行。""",
        metadata={"plan": "E", "type": "Youth_Premium"}
    ),
    Document(
        page_content="""富邦旅平險 方案F (15足歲以下基礎型)：
        - 身故保障：喪葬費用69萬
        - 傷害醫療費用：5萬
        - 海外突發疾病(含法定傳染病)：住院5萬、門診1000元、急診2500元
        - 班機延誤：3,000元
        - 旅程取消/更改：3萬
        - 特色保障：最基礎的孩童保障，無行動電話被竊等雜項。
        - 5天4夜保費：約163元 (最便宜)。
        - 適合對象：15足歲以下孩童，僅需基本保障者。""",
        metadata={"plan": "F", "type": "Youth_Basic"}
    )
]

# 3. 初始化 Embedding 模型
embeddings = NVIDIAEmbeddings(model="nvidia/nv-embed-v1")

# 4. 建立並儲存向量資料庫
print("正在建立包含所有方案 (A-F) 的向量資料庫...")
vector_db = Chroma.from_documents(
    documents=fubon_docs,
    embedding=embeddings,
    persist_directory="./fubon_vector_db"
)

print("✅ 資料庫建立完成！已包含 A、B、C、D、E、F 方案。")

# 5. 測試各種情境檢索
print("\n--- 檢索測試 ---")
test_queries = [
    "我想要班機延誤賠最多的方案",
    "幫 10 歲小孩投保哪一個適合？",
    "去歐洲要用哪一個？"
]

for q in test_queries:
    res = vector_db.similarity_search(q, k=1)
    print(f"\n問題: {q}\n推薦結果:\n{res[0].page_content}")