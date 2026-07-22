import sys
import io
# Cấu hình để Terminal trên Windows hiển thị tiếng Việt không bị lỗi
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
import numpy as np
import joblib
import os
import google.generativeai as genai

# ==========================================
# ĐIỀN API KEY CỦA BẠN VÀO FILE .ENV
try:
    with open('.env', 'r') as f:
        for line in f:
            if line.startswith('GEMINI_API_KEY='):
                os.environ['GEMINI_API_KEY'] = line.strip().split('=', 1)[1]
except FileNotFoundError:
    pass

API_KEY = os.environ.get("GEMINI_API_KEY", "CHÈN_API_KEY_CỦA_BẠN_VÀO_FILE_.ENV")
# ==========================================

DATA_PATH = "class_level_quality_code_smell_mdi.csv"
MODEL_PATH = "lgb_model.pkl"

def main():
    # Cấu hình Gemini API
    genai.configure(api_key=API_KEY)
    # Khởi tạo mô hình
    model_ai = genai.GenerativeModel('gemini-2.5-flash') 

    print("Đang nạp mô hình LightGBM...")
    if not os.path.exists(MODEL_PATH):
        print(f"Lỗi: Không tìm thấy file {MODEL_PATH}. Hãy chạy train_lightgbm.py trước.")
        return
    lgb_model = joblib.load(MODEL_PATH)

    print("Đang đọc dữ liệu dự án...")
    df = pd.read_csv(DATA_PATH)
    
    # Giả lập: Lấy ra một class bị lỗi trong tập dữ liệu để phân tích
    god_classes = df[df['GodClass'] == 1]
    
    if god_classes.empty:
        print("Không tìm thấy God Class nào trong dữ liệu.")
        return
        
    # Chọn ngẫu nhiên 1 class để phân tích
    sample_class = god_classes.iloc[0]
    class_name = sample_class.get('QualifiedName', 'Unknown_Class')
    
    # Trích xuất các chỉ số quan trọng (Top 5 features từ model trước)
    metrics_info = f"""
    - Tên Class: {class_name}
    - Tổng số dòng code (LOC): {sample_class.get('LOC', 'N/A')}
    - Số lượng hàm (NOM): {sample_class.get('NOM', 'N/A')}
    - Độ phức tạp trung bình các hàm (WMC): {sample_class.get('WMC', 'N/A')}
    - Truy cập dữ liệu ngoài (ATFD): {sample_class.get('ATFD', 'N/A')}
    - Độ phức tạp McCabe (MCC): {sample_class.get('MCC', 'N/A')}
    """

    print(f"\n[PHÁT HIỆN LỖI] Class: {class_name}")
    print(metrics_info)

    print("\n🤖 Đang gửi dữ liệu cho AI (Gemini) phân tích chuyên sâu...")
    
    prompt = f"""
    Bạn là một kỹ sư phần mềm (Software Architect) dày dặn kinh nghiệm.
    Tôi có một Class Java tên là `{class_name}` bị mô hình Machine Learning đánh dấu là "God Class" (Lớp thượng đế - chứa quá nhiều chức năng).
    
    Dưới đây là các chỉ số phần mềm (Software Metrics) của Class này:
    {metrics_info}
    
    Dựa vào các chỉ số trên, hãy:
    1. Đánh giá sơ bộ xem các chỉ số này tồi tệ ở mức độ nào (So với mức chuẩn thông thường của mã nguồn hướng đối tượng).
    2. Giải thích tại sao việc có các chỉ số này lại gây hại cho việc bảo trì dự án (khó đọc, khó test, dễ bug...).
    3. Đưa ra 3-4 lời khuyên hoặc Design Pattern để cấu trúc lại (Refactor) class này thành các class nhỏ hơn, tuân thủ nguyên tắc SOLID.
    
    Vui lòng trả lời bằng tiếng Việt, thân thiện và dễ hiểu.
    """

    try:
        response = model_ai.generate_content(prompt)
        print("\n================ 💡 LỜI KHUYÊN TỪ CHUYÊN GIA AI ================\n")
        print(response.text)
        print("\n================================================================")
    except Exception as e:
        print(f"Lỗi khi gọi API: {e}")

if __name__ == "__main__":
    main()
