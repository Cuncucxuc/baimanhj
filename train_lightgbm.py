import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE
import lightgbm as lgb
import joblib
import os

DATA_PATH = "class_level_quality_code_smell_mdi.csv"

def main():
    print(f"Đang đọc dữ liệu từ: {DATA_PATH}...")
    if not os.path.exists(DATA_PATH):
        print(f"Lỗi: Không tìm thấy file {DATA_PATH}")
        return

    df = pd.read_csv(DATA_PATH)
    
    # 2. Tiền xử lý dữ liệu
    TARGET = 'GodClass'
    columns_to_drop = ['Unnamed: 0', 'QualifiedName', 'Name', 'filename']
    df_clean = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
    df_numeric = df_clean.select_dtypes(include=[np.number])
    
    other_smells = ['GodClass', 'ExcessiveMethodLength', 'DataClass', 'ExcessiveParameterList', 'mdi_godclass']
    X = df_numeric.drop(columns=[col for col in other_smells if col in df_numeric.columns])
    y = df_numeric[TARGET]

    X = X.fillna(0)
    y = y.fillna(0)

    # 3. Chia tập dữ liệu
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"\nSố lượng God Class trong tập Train (Trước SMOTE): {sum(y_train == 1)}")
    print(f"Số lượng Code sạch trong tập Train (Trước SMOTE): {sum(y_train == 0)}")

    # 4. Áp dụng SMOTE để cân bằng dữ liệu
    print("\nĐang áp dụng SMOTE để sinh thêm dữ liệu cho nhóm God Class...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    
    print(f"Số lượng God Class sau khi SMOTE: {sum(y_train_resampled == 1)}")
    print(f"Số lượng Code sạch sau khi SMOTE: {sum(y_train_resampled == 0)}")

    # 5. Huấn luyện mô hình LightGBM
    print("\nĐang huấn luyện mô hình LightGBM...")
    # class_weight='balanced' cũng giúp mô hình tập trung hơn vào nhóm dữ liệu ít
    lgb_model = lgb.LGBMClassifier(n_estimators=200, random_state=42, n_jobs=-1, class_weight='balanced')
    lgb_model.fit(X_train_resampled, y_train_resampled)

    # 6. Đánh giá
    print("\n--- KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH LIGHTGBM + SMOTE ---")
    y_pred = lgb_model.predict(X_test)
    print(f"Độ chính xác tổng thể (Accuracy): {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
    print("Chi tiết Classification Report:")
    print(classification_report(y_test, y_pred))

    # 7. Độ quan trọng của đặc trưng
    print("\n--- TOP 5 CHỈ SỐ QUAN TRỌNG NHẤT (LightGBM) ---")
    importances = lgb_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    for i in range(5):
        if i < len(indices):
            print(f"{i+1}. {X.columns[indices[i]]}: {importances[indices[i]]:.4f}")

    # 8. Lưu mô hình lại để dùng cho AI Analyzer
    print("\nĐang lưu mô hình vào file 'lgb_model.pkl'...")
    joblib.dump(lgb_model, 'lgb_model.pkl')
    print("Đã lưu thành công!")

if __name__ == "__main__":
    main()
