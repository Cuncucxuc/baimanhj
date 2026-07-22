import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import os

# Đường dẫn tới file dữ liệu
DATA_PATH = "class_level_quality_code_smell_mdi.csv"

def main():
    print(f"Đang đọc dữ liệu từ: {DATA_PATH}...")
    if not os.path.exists(DATA_PATH):
        print(f"Lỗi: Không tìm thấy file {DATA_PATH} trong thư mục hiện tại.")
        return

    # 1. Đọc dữ liệu
    df = pd.read_csv(DATA_PATH)
    print(f"Kích thước dữ liệu gốc: {df.shape[0]} dòng, {df.shape[1]} cột.")

    # 2. Tiền xử lý dữ liệu (Preprocessing)
    print("Đang tiền xử lý dữ liệu...")
    
    # Chọn biến mục tiêu (Target). Ở đây ta thử nghiệm với nhãn 'GodClass'
    TARGET = 'GodClass'
    
    # Loại bỏ các cột dạng chuỗi không mang ý nghĩa dự đoán
    columns_to_drop = ['Unnamed: 0', 'QualifiedName', 'Name', 'filename']
    df_clean = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
    
    # Chỉ lấy các cột số (loại bỏ các cột text như Complexity, Size... để đơn giản hóa cho bản nháp này)
    df_numeric = df_clean.select_dtypes(include=[np.number])
    
    # Tách X (Features - Đặc trưng) và y (Target - Nhãn)
    # Loại bỏ luôn các nhãn Code Smell khác khỏi tập đặc trưng để AI không học 'ăn gian'
    other_smells = ['GodClass', 'ExcessiveMethodLength', 'DataClass', 'ExcessiveParameterList', 'mdi_godclass']
    
    X = df_numeric.drop(columns=[col for col in other_smells if col in df_numeric.columns])
    y = df_numeric[TARGET]

    # Xử lý giá trị bị thiếu (NaN) nếu có bằng cách điền số 0
    X = X.fillna(0)
    y = y.fillna(0)

    # 3. Chia dữ liệu
    print("Chia dữ liệu thành tập Train (80%) và Test (20%)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Huấn luyện mô hình
    print("Đang huấn luyện mô hình Random Forest...")
    # Dùng n_jobs=-1 để tận dụng tối đa CPU
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)

    # 5. Đánh giá mô hình
    print("\n--- KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH ---")
    y_pred = rf_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Độ chính xác (Accuracy): {acc * 100:.2f}%\n")
    print("Chi tiết Classification Report:")
    print(classification_report(y_test, y_pred))

    # 6. Xem độ quan trọng của các đặc trưng (Feature Importance)
    print("\n--- TOP 5 CHỈ SỐ QUAN TRỌNG NHẤT GÂY RA GOD CLASS ---")
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    for i in range(5):
        if i < len(indices):
            print(f"{i+1}. {X.columns[indices[i]]}: {importances[indices[i]]:.4f}")

    print("\nHoàn thành! Mô hình đã học xong cách phân biệt Code Tốt và God Class.")

if __name__ == "__main__":
    main()
