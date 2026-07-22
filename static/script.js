const fileInput = document.getElementById('code_file');
const fileNameDisplay = document.getElementById('file-name-display');

fileInput.addEventListener('change', (e) => {
    if(e.target.files.length > 0) {
        fileNameDisplay.innerHTML = `Đã chọn: <b>${e.target.files[0].name}</b>`;
    } else {
        fileNameDisplay.innerHTML = 'Kéo thả file mã nguồn hoặc file .ZIP vào đây';
    }
});

document.getElementById('upload-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const btn = document.getElementById('submit-upload-btn');
    const file = fileInput.files[0];
    
    if(!file) return;

    const formData = new FormData();
    formData.append('file', file);

    prepareUIForLoading(btn, 'Đang quét toàn bộ dự án...');

    try {
        const response = await fetch('/analyze_project', {
            method: 'POST',
            body: formData
        });
        const data = await response.json();
        handleResponse(response, data, btn, 'Quét Lại Dự Án 🚀');
    } catch (error) {
        handleError(error, btn, 'Quét Tự Động 🚀');
    }
});

function prepareUIForLoading(btn, btnText) {
    btn.disabled = true;
    btn.innerHTML = btnText;
    document.getElementById('result-section').classList.remove('hidden');
    document.getElementById('status-badge').className = 'status-badge';
    document.getElementById('status-badge').innerHTML = 'Đang phân tích cấu trúc...';
    document.getElementById('loading-container').classList.remove('hidden');
    document.getElementById('ai-response').classList.add('hidden');
    document.getElementById('metrics-extracted').innerHTML = '';
    document.getElementById('project-bad-files').classList.add('hidden');
}

function handleResponse(response, data, btn, resetText) {
    document.getElementById('loading-container').classList.add('hidden');
    
    const statusBadge = document.getElementById('status-badge');
    const aiResponseContainer = document.getElementById('ai-response');
    const aiContent = document.getElementById('ai-content');
    const aiTitle = document.getElementById('ai-title');
    const metricsDisplay = document.getElementById('metrics-extracted');
    const projectBadFilesContainer = document.getElementById('project-bad-files');
    const badFilesList = document.getElementById('bad-files-list');

    if (response.ok) {
        if (data.is_project) {
            if (data.is_god_class) {
                statusBadge.className = 'status-badge status-danger';
                statusBadge.innerHTML = `⚠️ DỰ ÁN CÓ VẤN ĐỀ (${data.bad_files.length} God Class)`;
                
                projectBadFilesContainer.classList.remove('hidden');
                badFilesList.innerHTML = '';
                data.bad_files.forEach(f => {
                    const li = document.createElement('li');
                    li.innerHTML = `<strong>${f.name}</strong> <span class="path">(${f.path})</span> - LOC: ${f.loc}, WMC: ${f.wmc}`;
                    if(f.name === data.worst_file) {
                        li.classList.add('worst-file');
                        li.innerHTML += ' <span>🔥 Tệ nhất</span>';
                    }
                    badFilesList.appendChild(li);
                });

                aiResponseContainer.classList.remove('hidden');
                aiTitle.innerHTML = `💡 Đánh giá của Gemini cho File Tệ Nhất: ${data.worst_file}`;
                aiContent.innerHTML = data.ai_analysis;

            } else {
                statusBadge.className = 'status-badge status-success';
                statusBadge.innerHTML = '✅ TOÀN BỘ DỰ ÁN CODE SẠCH!';
                aiContent.innerHTML = '<p>Thật tuyệt vời! Mọi file trong dự án đều tuân thủ tốt các nguyên tắc.</p>';
                aiResponseContainer.classList.remove('hidden');
            }

        } else {
            if(data.metrics_extracted) {
                metricsDisplay.innerHTML = data.metrics_extracted;
            }

            aiResponseContainer.classList.remove('hidden');
            if (data.is_god_class) {
                statusBadge.className = 'status-badge status-danger';
                statusBadge.innerHTML = '⚠️ PHÁT HIỆN GOD CLASS';
                aiTitle.innerHTML = `💡 Đánh giá từ Chuyên gia (Gemini)`;
                aiContent.innerHTML = data.ai_analysis;
            } else {
                statusBadge.className = 'status-badge status-success';
                statusBadge.innerHTML = '✅ CODE SẠCH. Cấu trúc tốt!';
                aiContent.innerHTML = '<p>Các chỉ số đều nằm trong ngưỡng an toàn.</p>';
            }
        }
    } else {
        throw new Error(data.error || 'Có lỗi xảy ra');
    }
    
    btn.disabled = false;
    btn.innerHTML = resetText;
}

function handleError(error, btn, resetText) {
    document.getElementById('loading-container').classList.add('hidden');
    const statusBadge = document.getElementById('status-badge');
    statusBadge.className = 'status-badge status-danger';
    statusBadge.innerHTML = '❌ Lỗi kết nối';
    document.getElementById('ai-response').classList.remove('hidden');
    document.getElementById('ai-content').innerHTML = `<p>${error.message}</p>`;
    
    btn.disabled = false;
    btn.innerHTML = resetText;
}
