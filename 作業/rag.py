import os
import json
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime
import re

# 1. 系統環境設定
warnings.filterwarnings("ignore", category=UserWarning, module="langchain_nvidia_ai_endpoints")

# 設定你的 NVIDIA API Key
os.environ["NVIDIA_API_KEY"] = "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"

try:
    from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
    from langchain_chroma import Chroma
    from langchain_core.messages import SystemMessage, HumanMessage
except ImportError:
    print("❌ 缺失必要套件，請執行：pip install langchain-nvidia-ai-endpoints langchain-chroma")

# 2. 全域初始化 (模型與向量資料庫)
print("🧠 系統初始化中，請稍候...")
try:
    llm = ChatNVIDIA(
        model="qwen/qwen3.5-397b-a17b", 
        temperature=0.6, 
        max_completion_tokens=4096
    )
    embeddings = NVIDIAEmbeddings(model="nvidia/nv-embed-v1")
    
    if os.path.exists("./fubon_vector_db"):
        vector_db = Chroma(
            persist_directory="./fubon_vector_db", 
            embedding_function=embeddings
        )
    else:
        print("⚠️ 找不到 ./fubon_vector_db，請先執行建立資料庫的腳本！")
        vector_db = None
except Exception as e:
    print(f"❌ 初始化發生錯誤: {e}")

class FubonConsultant:
    def __init__(self, xml_path):
        self.xml_path = xml_path
        self.country_mapping = {
            "美國": "United States of America", "維吉尼亞州西南部": "United States of America", "加拿大": "Canada", "墨西哥": "Mexico",
            "日本": "Japan", "韓國": "South Korea", "南韓": "South Korea", "北韓": "North Korea", "中國": "China", "蒙古": "Mongolia", 
            "菲律宾": "Philippines", "菲律賓": "Philippines", "民答那峨島": "Philippines", "越南": "Vietnam", "泰國": "Thailand", "印尼": "Indonesia", "馬來西亞": "Malaysia", "新加坡": "Singapore",
            "緬甸": "Myanmar", "仰光省": "Myanmar", "克欽邦": "Myanmar", "柬埔寨": "Cambodia", "柏威夏省": "Cambodia", "奧多棉芷省": "Cambodia", "班達棉芷省": "Cambodia", "寮國": "Laos", "汶萊": "Brunei", "東帝汶": "East Timor",
            "印度": "India", "西孟加拉州": "India", "巴基斯坦": "Pakistan", "孟加拉": "Bangladesh", "斯里蘭卡": "Sri Lanka", "馬爾地夫": "Maldives", "尼泊爾": "Nepal", "不丹": "Bhutan",
            "沙烏地阿拉伯": "Saudi Arabia", "伊朗": "Iran", "伊拉克": "Iraq", "敘利亞": "Syria", "黎巴嫩": "Lebanon", "以色列": "Israel", "約旦": "Jordan", "約旦河西岸地區": "West Bank", "加薩走廊": "Palestine",
            "科威特": "Kuwait", "阿聯": "United Arab Emirates", "阿拉伯聯合大公國": "United Arab Emirates", "卡達": "Qatar", "巴林": "Bahrain", "巴林王國": "Bahrain", "阿曼": "Oman", "葉門": "Yemen",
            "土耳其": "Turkey", "賽普勒斯": "Cyprus", "阿富汗": "Afghanistan", "哈薩克": "Kazakhstan", "烏茲別克": "Uzbekistan", "土庫曼": "Turkmenistan", "塔吉克": "Tajikistan", "吉爾吉斯": "Kyrgyzstan",
            "喬治亞": "Georgia", "亞美尼亞": "Armenia", "亞塞拜然共和國": "Azerbaijan",
            "英國": "United Kingdom", "愛爾蘭": "Ireland", "法國": "France", "德國": "Germany", "荷蘭": "Netherlands", "比利時": "Belgium", "盧森堡": "Luxembourg",
            "義大利": "Italy", "教廷": "Vatican", "聖馬利諾": "San Marino", "摩納哥": "Monaco", "安道爾": "Andorra", "西班牙": "Spain", "葡萄牙": "Portugal", "希臘": "Greece", "馬爾他": "Malta", 
            "瑞士": "Switzerland", "列支敦斯登": "Liechtenstein", "奧地利": "Austria", "捷克": "Czech Republic", "斯洛伐克": "Slovakia", "波蘭": "Poland", "匈牙利": "Hungary",
            "瑞典": "Sweden", "挪威": "Norway", "丹麥": "Denmark", "芬蘭": "Finland", "冰島": "Iceland", "俄羅斯": "Russia", "烏克蘭": "Ukraine", "白俄羅斯": "Belarus", "摩爾多瓦共和國": "Moldova",
            "羅馬尼亞": "Romania", "保加利亞": "Bulgaria", "塞爾維亞共和國": "Republic of Serbia", "克羅埃西亞": "Croatia", "波士尼亞與赫塞哥維納": "Bosnia and Herzegovina", "阿爾巴尼亞": "Albania", "斯洛維尼亞": "Slovenia", "北馬其頓": "Macedonia", "蒙特內哥羅": "Montenegro", "科索沃共和國": "Kosovo",
            "立陶宛": "Lithuania", "拉脫維亞": "Latvia", "愛沙尼亞": "Estonia",
            "瓜地馬拉": "Guatemala", "貝里斯": "Belize", "宏都拉斯": "Honduras", "薩爾瓦多": "El Salvador", "尼加拉瓜": "Nicaragua", "哥斯大黎加": "Costa Rica", "巴拿馬": "Panama", "巴拿馬共和國": "Panama",
            "古巴": "Cuba", "牙買加": "Jamaica", "海地": "Haiti", "多明尼加": "Dominican Republic", "巴哈馬": "The Bahamas", "百慕達": "Bermuda",
            "安地卡及巴布達": "Antigua and Barbuda", "巴貝多": "Barbados", "多米尼克": "Dominica", "格瑞那達": "Grenada", "聖露西亞": "Saint Lucia", "聖文森及格瑞那丁": "Saint Vincent and the Grenadines", "聖克里斯多福及尼維斯": "Saint Kitts and Nevis", "千里達及托巴哥": "Trinidad and Tobago",
            "巴西": "Brazil", "阿根廷": "Argentina", "智利": "Chile", "秘魯": "Peru", "哥倫比亞": "Colombia", "委內瑞拉": "Venezuela", "厄瓜多": "Ecuador", "玻利維亞": "Bolivia", "巴拉圭": "Paraguay", "烏拉圭共和國": "Uruguay", "蓋亞那共和國": "Guyana", "蘇利南": "Suriname",
            "法屬圭亞那": "French Guiana", "法屬馬丁尼克": "Martinique", "法屬瓜地洛普": "Guadeloupe", "法屬留尼旺島": "Reunion", "法屬馬約特島": "Mayotte", "法屬聖巴瑟米": "Saint Barthelemy", "法屬玻里尼西亞": "French Polynesia", "新喀里多尼亞": "New Caledonia", "瓦利斯群島和富圖那群島": "Wallis and Futuna",
            "美屬波多黎各": "Puerto Rico", "美屬維京群島": "United States Virgin Islands", "英屬蒙哲臘": "Montserrat", "英屬開曼群島": "Cayman Islands", "英屬安吉拉": "Anguilla", "荷屬阿魯巴": "Aruba", "荷屬古拉索": "Curacao", "荷屬聖佑達修斯": "Sint Eustatius", "荷屬沙巴": "Saba", "聖馬丁": "Saint Martin",
            "埃及": "Egypt", "阿拉伯埃及共和國": "Egypt", "利比亞": "Libya", "突尼西亞": "Tunisia", "阿爾及利亞": "Algeria", "摩洛哥": "Morocco",
            "南非": "South Africa", "開普敦": "South Africa", "奈及利亞": "Nigeria", "肯亞": "Kenya", "衣索比亞": "Ethiopia", "坦尚尼亞": "United Republic of Tanzania", "烏干達": "Uganda",
            "索馬利亞": "Somalia", "索馬利蘭共和國": "Somaliland", "蘇丹": "Sudan", "南蘇丹共和國": "South Sudan", "吉布地共和國": "Djibouti", "厄利垂亞": "Eritrea",
            "安哥拉": "Angola", "莫三比克": "Mozambique", "Cabo Delgado省": "Mozambique", "馬達加斯加": "Madagascar", "辛巴威": "Zimbabwe", "尚比亞": "Zambia", "馬拉威": "Malawi", "納米比亞": "Namibia", "波札那共和國": "Botswana", "賴索托": "Lesotho", "史瓦帝尼王國": "Swaziland",
            "塞內加爾": "Senegal", "迦納": "Ghana", "象牙海岸": "Ivory Coast", "喀麥隆": "Cameroon", "剛果民主共和國": "Democratic Republic of the Congo", "剛果共和國": "Republic of the Congo", "盧安達": "Rwanda", "蒲隆地": "Burundi", "馬利": "Mali", "尼日": "Niger", "查德": "Chad", "中非": "Central African Republic",
            "幾內亞": "Guinea", "赤道幾內亞": "Equatorial Guinea", "幾內亞比索": "Guinea Bissau", "加彭": "Gabon", "多哥": "Togo", "貝南共和國": "Benin", "布吉納法索": "Burkina Faso", "賴比瑞亞": "Liberia", "獅子山": "Sierra Leone", "甘比亞": "Gambia", "茅利塔尼亞": "Mauritania",
            "維德角": "Cape Verde", "聖多美普林西比": "Sao Tome and Principe", "塞席爾": "Seychelles", "葛摩聯盟": "Comoros", "模里西斯": "Mauritius",
            "澳洲": "Australia", "澳大利亞": "Australia", "紐西蘭": "New Zealand", "巴布亞紐幾內亞": "Papua New Guinea", "斐濟": "Fiji", "索羅門群島": "Solomon Islands", "萬那杜": "Vanuatu", "薩摩亞": "Samoa", "東加王國": "Tonga", "吐瓦魯": "Tuvalu", "吉里巴斯": "Kiribati", "馬紹爾群島共和國": "Marshall Islands", "帛琉": "Palau", "諾魯": "Nauru", "密克羅尼西亞聯邦": "Micronesia", "庫克群島": "Cook Islands", "紐埃": "Niue"
        }
        self.risk_data = self._load_risk_from_xml()

    def _load_risk_from_xml(self):
        try:
            tree = ET.parse(self.xml_path)
            root = tree.getroot()
            data = {}
            for item in root.findall('.//item'):
                title = item.find('title').text or ""
                desc = item.find('description').text or ""
                level = "灰色"
                for color in ["紅色", "橙色", "黃色"]:
                    if color in title: level = color; break
                data[title] = {"level": level, "desc": desc[:200]}
            return data
        except Exception as e:
            return {}

    def validate_country(self, user_input):
        prompt = f"請判斷這是不是一個真實的國家名稱：'{user_input}'。如果是，回傳該國中文名（如：日本）；如果不是或是亂填，回傳 'INVALID'。請只回傳結果。"
        try:
            raw_res = llm.invoke([HumanMessage(content=prompt)]).content
            print(f"DEBUG: AI 原始回傳內容：{repr(raw_res)}")
            res = raw_res.strip()
            res = "".join(re.findall(r'[\u4e00-\u9fa5]+', res))
            if not res or "INVALID" in res or len(res) > 10:
                return None
            print(f"DEBUG: 最終判定國家：[{res}]")
            return res 
        except:
            print(f"DEBUG: 呼叫 NVIDIA API 發生錯誤：{e}")
            return None

    def get_response_for_web(self, info_dict):
        """執行 RAG 檢索並生成建議"""
        dest = info_dict.get('country', '未知')
        region = info_dict.get('region', '無')
        age = info_dict.get('age', '未知')
        job = info_dict.get('job', '一般人員')
        activity = info_dict.get('activity', '一般觀光')
        dates = info_dict.get('dates', '未提供日期')
        conds = info_dict.get('conditions', '無')

        # 1. 檢索風險數據
        risk_level = "灰色 (目前無特別警示)"
        risk_reason = "官方目前暫無更新。"
        for title, info in self.risk_data.items():
            if region != "無" and region in title:
                risk_level = info['level']; risk_reason = info['desc']; break
            elif dest in title:
                risk_level = info['level']; risk_reason = info['desc']

        # 2. 檢索保險方案 (加入年齡與活動)
        search_query = f"前往{dest}{activity}，旅客{age}歲，職業{job}，需求：{conds}。"
        relevant_plans = vector_db.similarity_search(search_query, k=3)
        plan_context = "\n".join([doc.page_content for doc in relevant_plans])

        # 3. 組合專業 Prompt
        sys_msg = f"""
        你是一位極具專業度且親切的『富邦產險旅遊平安險顧問』。
        
        【客戶詳情】目的地：{dest} ({region}) | 日期：{dates} | 旅客：{age}歲 | 職業：{job} | 活動：{activity}
        【目的地風險】警示等級：{risk_level} | 原因：{risk_reason}
        【參考方案庫】{plan_context}

        請遵守規範回答：
        1. 開場請先針對{dest}的安全狀況給予關心。
        2. 針對客戶年齡（{age}歲）、職業（{job}）與活動（{activity}）給予具體保險提醒。
        3. 從資料庫的方案中精選 2 個方案（不可重複），也不可以自己生成方案。解釋理由需對應客戶條件。如果成年就不要推薦E和F方案了
        4. 禁止提到『資料庫』、『檢索』。字數控制在 500 字內，口吻要像熱情的業務。
        5. 結尾加上免責聲明。
        6. 當國家在戰亂請告訴使用者們這裡發生戰亂保險不給付之類的訊息
        """

        try:
            res = llm.invoke([SystemMessage(content=sys_msg), HumanMessage(content="請規劃")])
            return res.content
        except Exception as e:
            return f"🤖：連線異常 ({str(e)})"

# --- 執行入口 ---
def main():
    if not vector_db: return
    bot = FubonConsultant("sp-trwa-rss-1.xml")
    
    print("\n" + "="*60)
    print("      🤖 您好！我是富邦智能旅平險顧問，竭誠為您服務。")
    print("="*60)

    while True:
        # 1. 國家 (驗證)
        while True:
            c = input("\n1. 請問您計畫去哪一個【國家】旅遊？👤：").strip()
            if c.lower() == "exit": return
            valid_country = bot.validate_country(c)
            if valid_country: break
            print("🤖：找不到該國家，請重新輸入。")

        # 2. 地區
        r = input(f"2. 具體是去【{valid_country}】的哪個地區？(無請填無) 👤：").strip()
        
        # 3. 年齡
        a = input("3. 請問您的【年齡】？ 👤：").strip()
        
        # 4. 職業
        j = input("4. 您的【職業】類別？(如：內勤、外勤、學生) 👤：").strip()
        
        # 5. 日期
        d = input("5. 預計【旅遊日期】？(如：4/20-4/25) 👤：").strip()
        
        # 6. 活動
        act = input("6. 預計參與的【主要活動】？(如：滑雪、潛水、觀光) 👤：").strip()

        # 7. 額外條件
        con = input("7. 還有什麼【特別需求】？(如：保費便宜) 👤：").strip()

        # 打包成 Dict 餵給機器人
        info_dict = {
            "country": valid_country, "region": r, "age": a, 
            "job": j, "dates": d, "activity": act, "conditions": con
        }

        print("-" * 40 + "\n🔍 正在為您精算保障方案...\n")
        reply = bot.get_response_for_web(info_dict)
        print(reply)
        print("-" * 40 + "\n🤖：希望這些建議對您有幫助！")

if __name__ == "__main__":
    main()