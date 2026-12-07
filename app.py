import streamlit as st
import pandas as pd
import json
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

st.set_page_config(page_title="AI Review Analyzer", page_icon="📊", layout="wide")
st.title("📊 ระบบวิเคราะห์รีวิวลูกค้าเชิงลึกและสร้างแผนกลยุทธ์ (NLP + Gemini)")
st.markdown("**จัดทำโดย:** [Warin Chaowattanaporn] | **รหัสนิสิต:** [6840220522]")
st.divider()

try:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)
except Exception as e:
    st.error("ไม่พบ GEMINI_API_KEY กรุณาตั้งค่าใน Streamlit Secrets")
    st.stop()

class ReviewAnalysis(BaseModel):
    original_review: str = Field(description="ข้อความรีวิวต้นฉบับ")
    sentiment: str = Field(description="ความรู้สึก: เชิงบวก, เชิงลบ, หรือ เป็นกลาง")
    aspect: str = Field(description="หมวดหมู่ที่พูดถึง เช่น รสชาติ, ราคา, การบริการ, ความสะอาด")
    key_insight: str = Field(description="สรุปใจความสำคัญหรือปัญหาที่พบแบบกระชับ")
    action_plan: str = Field(description="คำแนะนำที่เป็นรูปธรรมให้เจ้าของธุรกิจนำไปปรับปรุงหรือต่อยอด")

class AnalysisReport(BaseModel):
    results: list[ReviewAnalysis]


st.subheader("1. นำเข้าข้อมูลรีวิวลูกค้า")
input_method = st.radio("เลือกวิธีการนำเข้าข้อมูล:", ["อัปโหลดไฟล์ (CSV / Excel)", "พิมพ์ข้อความรีวิวเอง"])

reviews_list = []

if input_method == "อัปโหลดไฟล์ (CSV / Excel)":
    uploaded_file = st.file_uploader("อัปโหลดไฟล์ที่มีคอลัมน์รีวิว", type=["csv", "xlsx"])
    if uploaded_file is not None:
        if uploaded_file.name.endswith('.csv'):
            df_input = pd.read_csv(uploaded_file)
        else:
            df_input = pd.read_excel(uploaded_file)
        
        st.write("ตัวอย่างข้อมูลที่อัปโหลด:")
        st.dataframe(df_input.head(5), use_container_width=True)
        
        target_col = st.selectbox("เลือกคอลัมน์ที่เก็บข้อความรีวิว:", df_input.columns)
        reviews_list = df_input[target_col].dropna().astype(str).tolist()
else:
    sample_text = "อาหารอร่อยมากครับ แต่รอคิวนานไปหน่อย พนักงานบริการดี\nราคาแพงเกินไปเมื่อเทียบกับปริมาณ ผิดหวังมาก\nบรรยากาศร้านดี เหมาะกับการมานั่งทำงาน กาแฟรสชาติมาตรฐาน"
    raw_text = st.text_area("ใส่ข้อความรีวิว (บรรทัดละ 1 รีวิว):", value=sample_text, height=150)
    if raw_text.strip():
        reviews_list = [line.strip() for line in raw_text.split('\n') if line.strip()]

if st.button("🚀 เริ่มวิเคราะห์ข้อมูลด้วย AI", type="primary"):
    if not reviews_list:
        st.warning("กรุณาใส่ข้อมูลรีวิวหรืออัปโหลดไฟล์ก่อนกดวิเคราะห์")
    else:
        with st.spinner(f"กำลังวิเคราะห์รีวิวจำนวน {len(reviews_list)} รายการ..."):
            prompt = f"""
            คุณคือผู้เชี่ยวชาญด้านการวิเคราะห์ข้อมูลลูกค้า (Customer Experience Analyst) 
            จงวิเคราะห์รายการรีวิวลูกค้าต่อไปนี้ทีละรายการอย่างละเอียด:
            {json.dumps(reviews_list, ensure_ascii=False)}
            
            คำสั่ง:
            1. วิเคราะห์ความรู้สึก (Sentiment)
            2. สกัดประเด็นหลักที่ลูกค้าพูดถึง (Aspect)
            3. สรุปปัญหาหรือจุดเด่นที่พบ (Key Insight)
            4. เสนอแนวทางการแก้ไขปัญหาหรือต่อยอดทางธุรกิจที่ทำได้จริง (Action Plan)
            """
            
            try:
                response = client.models.generate_content(
                    model='gemini-3.5-flash-lite',
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=AnalysisReport,
                        temperature=0.3
                    ),
                )
                
            
                data = json.loads(response.text)
                df_result = pd.DataFrame(data["results"])
                
                
                df_result.columns = [
                    "ข้อความรีวิว", 
                    "ความรู้สึก (Sentiment)", 
                    "ประเด็นที่พูดถึง (Aspect)", 
                    "สรุปใจความสำคัญ", 
                    "แผนปรับปรุง/ต่อยอด (Action Plan)"
                ]
                
                st.success("วิเคราะห์ข้อมูลเสร็จสมบูรณ์!")
                
                
                col1, col2, col3 = st.columns(3)
                col1.metric("รีวิวทั้งหมด", len(df_result))
                col2.metric("เชิงบวก", len(df_result[df_result["ความรู้สึก (Sentiment)"].str.contains("บวก")]))
                col3.metric("เชิงลบ", len(df_result[df_result["ความรู้สึก (Sentiment)"].str.contains("ลบ")]))
                
                
                st.subheader("2. ผลลัพธ์การวิเคราะห์เชิงลึก")
                st.dataframe(df_result, use_container_width=True)
                
                
                csv_data = df_result.to_csv(index=False).encode('utf-8-sig')
                st.download_button(
                    label="📥 ดาวน์โหลดผลลัพธ์เป็นไฟล์ CSV",
                    data=csv_data,
                    file_name="review_analysis_results.csv",
                    mime="text/csv"
                )
                
            except Exception as e:
                st.error(f"เกิดข้อผิดพลาดในการประมวลผล: {e}")
