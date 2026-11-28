// canvas.js — 图像输入/输出渲染与热力图可视化。

/**
 * 在画布元素上渲染图块范数热力图。
 *
 * @param {string} canvasId - 画布元素 ID。
 * @param {number[]} patchNorms - 每个图块的 L2 范数数组。
 * @param {number} gridH - 图块网格的行数。
 * @param {number} gridW - 图块网格的列数。
 */
function renderHeatmap(canvasId, patchNorms, gridH, gridW) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    const cellW = canvas.width / gridW;
    const cellH = canvas.height / gridH;

    // 将数值归一化到 [0, 1]。
    const minVal = Math.min(...patchNorms);
    const maxVal = Math.max(...patchNorms);
    const range = maxVal - minVal || 1;

    for (let row = 0; row < gridH; row++) {
        for (let col = 0; col < gridW; col++) {
            const idx = row * gridW + col;
            const normalized = (patchNorms[idx] - minVal) / range;

            // 受 Viridis 启发的颜色映射。
            const r = Math.round(68 + normalized * (253 - 68));
            const g = Math.round(1 + normalized * (231 - 1));
            const b = Math.round(84 + (1 - normalized) * (168 - 84));

            ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
            ctx.fillRect(
                Math.floor(col * cellW),
                Math.floor(row * cellH),
                Math.ceil(cellW),
                Math.ceil(cellH)
            );
        }
    }
}

/**
 * 在统计信息网格中显示推理统计结果。
 *
 * @param {string} containerId - 统计信息容器元素 ID。
 * @param {Object} result - 来自 WASM 的 InferenceResult。
 */
function displayInferenceStats(containerId, result) {
    const container = document.getElementById(containerId);
    if (!container) return;

    container.innerHTML = [
        { label: 'Patches', value: result.num_patches },
        { label: 'Embed Dim', value: result.embed_dim },
        { label: 'Mean', value: result.mean.toFixed(6) },
        { label: 'Std Dev', value: result.std_dev.toFixed(6) },
        { label: 'Min', value: result.min.toFixed(6) },
        { label: 'Max', value: result.max.toFixed(6) },
    ].map(s =>
        `<div class="stat-card">
            <div class="label">${s.label}</div>
            <div class="value">${s.value}</div>
        </div>`
    ).join('');
}

/**
 * 为绘图画布设置鼠标/触摸事件处理器。
 *
 * @param {string} canvasId - 画布元素 ID。
 */
function initDrawCanvas(canvasId) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    let drawing = false;

    // 背景
    ctx.fillStyle = '#1a1d28';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    function getPos(e) {
        const rect = canvas.getBoundingClientRect();
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        const clientY = e.touches ? e.touches[0].clientY : e.clientY;
        return {
            x: (clientX - rect.left) * (canvas.width / rect.width),
            y: (clientY - rect.top) * (canvas.height / rect.height)
        };
    }

    function startDraw(e) {
        e.preventDefault();
        drawing = true;
        const pos = getPos(e);
        ctx.beginPath();
        ctx.moveTo(pos.x, pos.y);
    }

    function draw(e) {
        if (!drawing) return;
        e.preventDefault();
        const pos = getPos(e);
        ctx.lineWidth = 6;
        ctx.lineCap = 'round';
        ctx.strokeStyle = '#e4e6f0';
        ctx.lineTo(pos.x, pos.y);
        ctx.stroke();
    }

    function endDraw() {
        drawing = false;
    }

    canvas.addEventListener('mousedown', startDraw);
    canvas.addEventListener('mousemove', draw);
    canvas.addEventListener('mouseup', endDraw);
    canvas.addEventListener('mouseleave', endDraw);

    canvas.addEventListener('touchstart', startDraw, { passive: false });
    canvas.addEventListener('touchmove', draw, { passive: false });
    canvas.addEventListener('touchend', endDraw);
}

/**
 * 清空绘图画布。
 *
 * @param {string} canvasId - 画布元素 ID。
 */
function clearDrawCanvas(canvasId) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#1a1d28';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
}

/**
 * 以 CHW 格式的 Float32Array 获取画布的像素数据。
 *
 * @param {string} canvasId - 画布元素 ID。
 * @param {number} channels - 输出通道数。
 * @param {number} targetH - 目标高度。
 * @param {number} targetW - 目标宽度。
 * @returns {Float32Array} 按 CHW 顺序排列、归一化到 [0, 1] 的像素数据。
 */
function getCanvasPixelsCHW(canvasId, channels, targetH, targetW) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return new Float32Array(0);

    // 创建目标尺寸的临时画布。
    const tmpCanvas = document.createElement('canvas');
    tmpCanvas.width = targetW;
    tmpCanvas.height = targetH;
    const tmpCtx = tmpCanvas.getContext('2d');
    tmpCtx.drawImage(canvas, 0, 0, targetW, targetH);

    const imageData = tmpCtx.getImageData(0, 0, targetW, targetH);
    const pixels = imageData.data; // RGBA

    const result = new Float32Array(channels * targetH * targetW);

    for (let c = 0; c < channels; c++) {
        for (let row = 0; row < targetH; row++) {
            for (let col = 0; col < targetW; col++) {
                const rgbaIdx = (row * targetW + col) * 4;
                // 单通道时使用灰度（RGB 平均值）。
                // 3 通道时直接使用 R、G、B。
                let value;
                if (channels === 1) {
                    value = (pixels[rgbaIdx] + pixels[rgbaIdx + 1] + pixels[rgbaIdx + 2]) / (3 * 255);
                } else {
                    value = pixels[rgbaIdx + c] / 255;
                }
                result[c * targetH * targetW + row * targetW + col] = value;
            }
        }
    }

    return result;
}

/**
 * 将图像文件加载到画布中用于预览。
 *
 * @param {File} file - 来自文件输入控件的图像文件。
 * @param {string} canvasId - 画布元素 ID。
 */
function loadImageToCanvas(file, canvasId) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !file) return;

    const ctx = canvas.getContext('2d');
    const reader = new FileReader();

    reader.onload = function(e) {
        const img = new Image();
        img.onload = function() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            // 缩放图像以适配画布，同时保持宽高比。
            const scale = Math.min(canvas.width / img.width, canvas.height / img.height);
            const w = img.width * scale;
            const h = img.height * scale;
            const x = (canvas.width - w) / 2;
            const y = (canvas.height - h) / 2;
            ctx.fillStyle = '#1a1d28';
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(img, x, y, w, h);
        };
        img.src = e.target.result;
    };

    reader.readAsDataURL(file);
}
