import sys
import io
import pandas as pd
import numpy as np
import joblib
import os
import google.generativeai as genai
import markdown
from flask import Flask, request, jsonify, render_template
import lizard
import zipfile
import shutil
import tempfile

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

app = Flask(__name__)

try:
    with open('.env', 'r') as f:
        for line in f:
            if line.startswith('GEMINI_API_KEY='):
                os.environ['GEMINI_API_KEY'] = line.strip().split('=', 1)[1]
except FileNotFoundError:
    pass

API_KEY = os.environ.get("GEMINI_API_KEY", "CHÈN_API_KEY_CỦA_BẠN_VÀO_FILE_.ENV")
genai.configure(api_key=API_KEY)
model_ai = genai.GenerativeModel('gemini-2.5-flash')

MODEL_PATH = "lgb_model.pkl"
lgb_model = None
if os.path.exists(MODEL_PATH):
    lgb_model = joblib.load(MODEL_PATH)

if lgb_model is not None:
    feature_names = lgb_model.feature_name_
else:
    feature_names = []

@app.route('/')
def home():
    return render_template('index.html')

def evaluate_file(file_path, class_name):
    analysis = lizard.analyze_file(file_path)
    loc = analysis.nloc
    nom = len(analysis.function_list)
    wmc = sum(func.cyclomatic_complexity for func in analysis.function_list)
    
    input_data = pd.DataFrame(0, index=[0], columns=feature_names)
    if 'LOC' in input_data.columns: input_data['LOC'] = loc
    if 'ps_LOC' in input_data.columns: input_data['ps_LOC'] = loc
    if 'NOM' in input_data.columns: input_data['NOM'] = nom
    if 'ps_NOM' in input_data.columns: input_data['ps_NOM'] = nom
    if 'WMC' in input_data.columns: input_data['WMC'] = wmc
    if 'ps_WMC' in input_data.columns: input_data['ps_WMC'] = wmc
    if 'ATFD' in input_data.columns: input_data['ATFD'] = 0
    if 'ps_ATFD' in input_data.columns: input_data['ps_ATFD'] = 0
    if 'MCC' in input_data.columns: input_data['MCC'] = wmc
    
    prediction = lgb_model.predict(input_data)[0]
    return {
        'class_name': class_name,
        'path': file_path,
        'loc': loc,
        'nom': nom,
        'wmc': wmc,
        'is_god_class': bool(prediction == 1)
    }

def ask_gemini(file_path, class_name, loc, nom, wmc):
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        code_content = f.read()
    prompt = f"""
    Bạn là Software Architect. Có một file mã nguồn tên `{class_name}` bị đánh dấu là "God Class".
    Chỉ số: LOC: {loc}, NOM: {nom}, WMC: {wmc}
    Nội dung code thực tế:
    ```
    {code_content[:15000]}
    ```
    Dựa vào nội dung code, hãy:
    1. Đánh giá sơ bộ xem code này tệ ở chỗ nào.
    2. Chỉ rõ chính xác hàm nào đang cồng kềnh nhất.
    3. Đưa ra 3-4 lời khuyên Refactor cụ thể để tách file này ra.
    Trả lời bằng tiếng Việt.
    """
    response = model_ai.generate_content(prompt)
    return markdown.markdown(response.text)

@app.route('/analyze_project', methods=['POST'])
def analyze_project():
    if not lgb_model: return jsonify({'error': 'Chưa nạp được mô hình AI.'}), 500
    if 'file' not in request.files: return jsonify({'error': 'Không tìm thấy file tải lên.'}), 400
    
    file = request.files['file']
    if file.filename == '': return jsonify({'error': 'Chưa chọn file.'}), 400
    
    is_zip = file.filename.lower().endswith('.zip')
    temp_dir = tempfile.mkdtemp()
    
    try:
        if not is_zip:
            file_path = os.path.join(temp_dir, file.filename)
            file.save(file_path)
            eval_res = evaluate_file(file_path, file.filename)
            
            result = {
                'is_project': False,
                'is_god_class': eval_res['is_god_class'],
                'message': 'Phát hiện God Class!' if eval_res['is_god_class'] else 'Code Sạch! Cấu trúc tốt.',
                'metrics_extracted': f"Tự động đếm: LOC = {eval_res['loc']} dòng, NOM = {eval_res['nom']} hàm, WMC = {eval_res['wmc']}",
                'ai_analysis': ''
            }
            if eval_res['is_god_class']:
                result['ai_analysis'] = ask_gemini(file_path, eval_res['class_name'], eval_res['loc'], eval_res['nom'], eval_res['wmc'])
            
            return jsonify(result)
            
        else:
            zip_path = os.path.join(temp_dir, "upload.zip")
            file.save(zip_path)
            
            extract_dir = os.path.join(temp_dir, "extracted")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)
            
            valid_exts = ['.java', '.py', '.cpp', '.cs', '.js', '.ts', '.php']
            bad_files = []
            
            for root, dirs, files in os.walk(extract_dir):
                for f in files:
                    if any(f.lower().endswith(ext) for ext in valid_exts):
                        f_path = os.path.join(root, f)
                        try:
                            eval_res = evaluate_file(f_path, f)
                            if eval_res['is_god_class']:
                                eval_res['relative_path'] = os.path.relpath(f_path, extract_dir)
                                bad_files.append(eval_res)
                        except Exception:
                            pass
                            
            if len(bad_files) == 0:
                return jsonify({
                    'is_project': True,
                    'is_god_class': False,
                    'message': 'Tuyệt vời! Toàn bộ dự án không có God Class nào.',
                    'bad_files_count': 0,
                    'ai_analysis': ''
                })
            
            worst_file = max(bad_files, key=lambda x: (x['wmc'], x['loc']))
            ai_analysis = ask_gemini(worst_file['path'], worst_file['class_name'], worst_file['loc'], worst_file['nom'], worst_file['wmc'])
            
            return jsonify({
                'is_project': True,
                'is_god_class': True,
                'message': f'Phát hiện {len(bad_files)} file bị nghi ngờ là God Class trong dự án!',
                'bad_files': [{'name': b['class_name'], 'path': b['relative_path'], 'loc': b['loc'], 'wmc': b['wmc']} for b in bad_files],
                'worst_file': worst_file['class_name'],
                'ai_analysis': ai_analysis
            })
            
    except Exception as e:
        return jsonify({'error': str(e)}), 400
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

if __name__ == '__main__':
    app.run(debug=True)
