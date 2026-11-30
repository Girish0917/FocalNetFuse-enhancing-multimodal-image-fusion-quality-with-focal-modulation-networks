document.addEventListener('DOMContentLoaded', () => {
  // State
  let currentPairId = '01_night_street';
  let currentFusedUrl = '';
  let currentDetectionsUrl = '';
  let visBase64 = '';
  let irBase64 = '';

  // DOM Elements
  const tabButtons = document.querySelectorAll('.nav-tab');
  const tabPanes = document.querySelectorAll('.tab-pane');

  const presetCardsContainer = document.getElementById('presetCards');
  const btnRunFuse = document.getElementById('btnRunFuse');
  const executionMeta = document.getElementById('executionMeta');

  const currentPairTitle = document.getElementById('currentPairTitle');
  const currentPairCategory = document.getElementById('currentPairCategory');

  const btnModeSlider = document.getElementById('btnModeSlider');
  const btnModeSideBySide = document.getElementById('btnModeSideBySide');
  const sliderContainer = document.getElementById('sliderContainer');
  const sideBySideContainer = document.getElementById('sideBySideContainer');

  const splitSlider = document.getElementById('splitSlider');
  const afterWrapper = document.getElementById('afterWrapper');
  const sliderHandle = document.getElementById('sliderHandle');

  const sliderImgBefore = document.getElementById('sliderImgBefore');
  const sliderImgAfter = document.getElementById('sliderImgAfter');

  const sbsVisImg = document.getElementById('sbsVisImg');
  const sbsIrImg = document.getElementById('sbsIrImg');
  const sbsFusedImg = document.getElementById('sbsFusedImg');

  const featBaseImg = document.getElementById('featBaseImg');
  const featDetailImg = document.getElementById('featDetailImg');
  const visibleContributionImg = document.getElementById('visibleContributionImg');
  const infraredContributionImg = document.getElementById('infraredContributionImg');
  const detectionsImg = document.getElementById('detectionsImg');
  const detectionSummary = document.getElementById('detectionSummary');

  const btnDownloadFused = document.getElementById('btnDownloadFused');
  const btnDownloadDetections = document.getElementById('btnDownloadDetections');

  const optionAlign = document.getElementById('optionAlign');
  const optionLowLight = document.getElementById('optionLowLight');
  const optionDenoise = document.getElementById('optionDenoise');
  const optionDetect = document.getElementById('optionDetect');

  // Metrics
  const metricEN = document.getElementById('metricEN');
  const metricSF = document.getElementById('metricSF');
  const metricAG = document.getElementById('metricAG');
  const metricMI = document.getElementById('metricMI');
  const metricPSNR = document.getElementById('metricPSNR');
  const metricCC = document.getElementById('metricCC');
  const metricSD = document.getElementById('metricSD');
  const metricSCD = document.getElementById('metricSCD');
  const metricVIFF = document.getElementById('metricVIFF');
  const metricQabf = document.getElementById('metricQabf');
  const metricLatency = document.getElementById('metricLatency');
  const metricDetections = document.getElementById('metricDetections');

  // Custom Upload
  const visFileInput = document.getElementById('visFileInput');
  const irFileInput = document.getElementById('irFileInput');
  const visFileName = document.getElementById('visFileName');
  const irFileName = document.getElementById('irFileName');
  const visFileMeta = document.getElementById('visFileMeta');
  const irFileMeta = document.getElementById('irFileMeta');
  const visPreviewImg = document.getElementById('visPreviewImg');
  const irPreviewImg = document.getElementById('irPreviewImg');
  const visPlaceholder = document.getElementById('visPlaceholder');
  const irPlaceholder = document.getElementById('irPlaceholder');
  const visUploadBox = document.getElementById('visUploadBox');
  const irUploadBox = document.getElementById('irUploadBox');
  const btnUploadFuse = document.getElementById('btnUploadFuse');
  const btnUseCurrentPreset = document.getElementById('btnUseCurrentPreset');
  const btnResetCustom = document.getElementById('btnResetCustom');
  const clearUploadButtons = document.querySelectorAll('.upload-clear-btn');
  const detectorImageInput = document.getElementById('detectorImageInput');
  const detectorImageSelect = document.getElementById('detectorImageSelect');
  const detectorDatasetCount = document.getElementById('detectorDatasetCount');
  const detectorCanvas = document.getElementById('detectorCanvas');
  const detectorCanvasHint = document.getElementById('detectorCanvasHint');
  const detectorClassInput = document.getElementById('detectorClassInput');
  const detectorClassList = document.getElementById('detectorClassList');
  const detectorBoxList = document.getElementById('detectorBoxList');
  const detectorUndoBtn = document.getElementById('detectorUndoBtn');
  const detectorSaveBtn = document.getElementById('detectorSaveBtn');
  const detectorTrainBtn = document.getElementById('detectorTrainBtn');
  const detectorTrainStatus = document.getElementById('detectorTrainStatus');
  const detectorTrainLog = document.getElementById('detectorTrainLog');
  let annotationImages = [];
  let currentAnnotationIndex = -1;
  let annotationBoxes = [];
  let annotationImageElement = null;
  let annotationDirty = false;
  let drawingStart = null;
  let drawingCurrent = null;
  let detectorStatusTimer = null;

  function getAnalysisOptions() {
    return {
      align: optionAlign.checked,
      enhance_low_light: optionLowLight.checked,
      denoise: optionDenoise.checked,
      detect: optionDetect.checked
    };
  }

  function updateAnalysisOutputs(data) {
    currentDetectionsUrl = data.detections_img || '';
    visibleContributionImg.src = data.visible_contribution;
    infraredContributionImg.src = data.infrared_contribution;
    detectionsImg.src = data.detections_img;
    btnDownloadDetections.disabled = !currentDetectionsUrl;

    const detected = data.detections || [];
    const sourceCounts = data.source_detections || {};
    const classes = [...new Set(detected.map(item => item.label))];
    detectionSummary.textContent = detected.length
      ? `${detected.length} fused detections: ${classes.join(', ')}. Sources: VIS ${sourceCounts.visible?.length || 0}, IR ${sourceCounts.infrared?.length || 0}.`
      : optionDetect.checked
        ? `No fused detections above threshold. Sources: VIS ${sourceCounts.visible?.length || 0}, IR ${sourceCounts.infrared?.length || 0}.`
        : 'Detection is off.';

    const alignment = data.alignment || {};
    return ` | Alignment: ${alignment.applied ? `registered (${(alignment.score || 0).toFixed(2)})` : 'not applied'}`
      + ` | Detection: ${detected.length} objects (${(data.metrics.detector_ms || 0).toFixed(0)} ms)`;
  }

  // Benchmark
  const benchmarkTableBody = document.getElementById('benchmarkTableBody');
  const btnRefreshBenchmark = document.getElementById('btnRefreshBenchmark');

  // Tab Navigation
  tabButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      tabButtons.forEach(b => b.classList.remove('active'));
      tabPanes.forEach(p => p.classList.remove('active'));

      btn.classList.add('active');
      const targetId = btn.getAttribute('data-tab');
      document.getElementById(targetId).classList.add('active');

      if (targetId === 'benchmark-tab') {
        loadBenchmark();
      }
      if (targetId === 'detector-tab') {
        loadAnnotationSet();
        refreshDetectorTrainingStatus();
      }
    });
  });

  // Slider Logic
  splitSlider.addEventListener('input', (e) => {
    const val = e.target.value;
    afterWrapper.style.width = `${val}%`;
    sliderHandle.style.left = `${val}%`;
  });

  // View Mode Toggles
  btnModeSlider.addEventListener('click', () => {
    btnModeSlider.classList.add('active');
    btnModeSideBySide.classList.remove('active');
    sliderContainer.classList.remove('hidden');
    sideBySideContainer.classList.add('hidden');
  });

  btnModeSideBySide.addEventListener('click', () => {
    btnModeSideBySide.classList.add('active');
    btnModeSlider.classList.remove('active');
    sliderContainer.classList.add('hidden');
    sideBySideContainer.classList.remove('hidden');
  });

  // Load Presets
  async function loadPresets() {
    try {
      const res = await fetch('/api/pairs');
      const data = await res.json();
      presetCardsContainer.innerHTML = '';

      if (data.pairs && data.pairs.length > 0) {
        data.pairs.forEach((p, idx) => {
          const card = document.createElement('div');
          card.className = `preset-card ${idx === 0 ? 'selected' : ''}`;
          card.dataset.id = p.id;
          card.dataset.label = p.label;
          card.dataset.category = p.category;
          card.innerHTML = `
            <div class="preset-name">${p.label}</div>
            <div class="preset-cat">${p.category}</div>
          `;

          card.addEventListener('click', () => {
            document.querySelectorAll('.preset-card').forEach(c => c.classList.remove('selected'));
            card.classList.add('selected');
            currentPairId = p.id;
            currentPairTitle.textContent = p.label;
            currentPairCategory.textContent = p.category;
            executeFusion(currentPairId);
          });

          presetCardsContainer.appendChild(card);
        });

        // Trigger initial run
        currentPairId = data.pairs[0].id;
        currentPairTitle.textContent = data.pairs[0].label;
        currentPairCategory.textContent = data.pairs[0].category;
        executeFusion(currentPairId);
      }
    } catch (err) {
      console.error('Failed to load presets:', err);
    }
  }

  // Execute Fusion
  async function executeFusion(pairId) {
    btnRunFuse.disabled = true;
    executionMeta.textContent = 'Status: Fusing features (FMN + INN)...';
    executionMeta.style.color = '#38bdf8';

    const tStart = performance.now();

    try {
      const res = await fetch('/api/fuse', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pair_id: pairId, ...getAnalysisOptions() })
      });

      const data = await res.json();
      const elapsed = Math.round(performance.now() - tStart);

      if (data.error) {
        executionMeta.textContent = `Error: ${data.error}`;
        executionMeta.style.color = '#f87171';
        return;
      }

      // Update Views
      currentPairId = pairId;
      currentFusedUrl = data.fused_img || '';
      sliderImgBefore.src = data.ir_img;
      sliderImgAfter.src = data.fused_img;

      sbsVisImg.src = data.vis_img;
      sbsIrImg.src = data.ir_img;
      sbsFusedImg.src = data.fused_img;

      featBaseImg.src = data.base_feat;
      featDetailImg.src = data.detail_feat;
      const analysisSummary = updateAnalysisOutputs(data);

      // Update Metrics
      updateMetrics(data.metrics);

      executionMeta.textContent = `Status: Success (${elapsed} ms total)${formatFusionMode()}${analysisSummary}`;
      executionMeta.style.color = '#34d399';
    } catch (err) {
      console.error('Fusion error:', err);
      executionMeta.textContent = 'Status: Fusion failed';
      executionMeta.style.color = '#f87171';
    } finally {
      btnRunFuse.disabled = false;
    }
  }

  function updateMetrics(m) {
    if (!m) return;
    metricEN.textContent = m.EN ? m.EN.toFixed(2) : '--';
    metricSF.textContent = m.SF ? m.SF.toFixed(2) : '--';
    metricAG.textContent = m.AG ? m.AG.toFixed(2) : '--';
    metricMI.textContent = m.MI ? m.MI.toFixed(2) : '--';
    metricPSNR.textContent = m.PSNR ? `${m.PSNR.toFixed(1)} dB` : '--';
    metricCC.textContent = m.CC ? m.CC.toFixed(3) : '--';
    metricSD.textContent = m.SD ? m.SD.toFixed(2) : '--';
    metricSCD.textContent = m.SCD ? m.SCD.toFixed(2) : '--';
    metricVIFF.textContent = Number.isFinite(m.VIFF) ? m.VIFF.toFixed(3) : '--';
    metricQabf.textContent = Number.isFinite(m.Qabf) ? m.Qabf.toFixed(3) : '--';
    metricLatency.textContent = Number.isFinite(m.inference_ms) ? `${m.inference_ms.toFixed(0)} ms` : '--';
    metricDetections.textContent = Number.isFinite(m.detection_count) ? String(m.detection_count) : '--';
  }

  function formatFusionMode() {
    return ' | Fusion: trained feature decoder';
  }

  btnRunFuse.addEventListener('click', () => {
    executeFusion(currentPairId);
  });

  // Download
  function downloadResult(url, filename) {
    if (!url) return;
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  }

  btnDownloadFused.addEventListener('click', () => {
    const fileName = `${currentPairId || 'custom'}_fused.png`;
    const sourceUrl = currentFusedUrl || sbsFusedImg.src || '';
    downloadResult(sourceUrl, fileName);
  });

  btnDownloadDetections.addEventListener('click', () => {
    const fileName = `${currentPairId || 'custom'}_detections.png`;
    const sourceUrl = currentDetectionsUrl || detectionsImg.src || '';
    downloadResult(sourceUrl, fileName);
  });

  function formatBytes(bytes) {
    if (!bytes) return '0 KB';
    const units = ['B', 'KB', 'MB', 'GB'];
    const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
    const size = bytes / 1024 ** index;
    return `${size >= 10 || index === 0 ? size.toFixed(0) : size.toFixed(1)} ${units[index]}`;
  }

  function formatImageMeta(file, width, height) {
    const meta = [file.type.replace('image/', '').toUpperCase() || 'IMAGE'];
    if (width && height) meta.push(`${width}×${height}`);
    if (file.size) meta.push(formatBytes(file.size));
    return meta.join(' • ');
  }

  function setUploadPreview(kind, file, dataUrl) {
    const previewImg = kind === 'vis' ? visPreviewImg : irPreviewImg;
    const placeholder = kind === 'vis' ? visPlaceholder : irPlaceholder;
    const fileNameEl = kind === 'vis' ? visFileName : irFileName;
    const fileMetaEl = kind === 'vis' ? visFileMeta : irFileMeta;

    previewImg.src = dataUrl;
    previewImg.hidden = false;
    placeholder.hidden = true;
    fileNameEl.textContent = file.name;

    const image = new Image();
    image.onload = () => {
      fileMetaEl.textContent = formatImageMeta(file, image.naturalWidth, image.naturalHeight);
    };
    image.src = dataUrl;
  }

  function clearUploadState(kind) {
    const previewImg = kind === 'vis' ? visPreviewImg : irPreviewImg;
    const placeholder = kind === 'vis' ? visPlaceholder : irPlaceholder;
    const fileNameEl = kind === 'vis' ? visFileName : irFileName;
    const fileMetaEl = kind === 'vis' ? visFileMeta : irFileMeta;
    const input = kind === 'vis' ? visFileInput : irFileInput;
    const clearBtn = document.querySelector(`.upload-clear-btn[data-role="${kind}"]`);

    previewImg.removeAttribute('src');
    previewImg.hidden = true;
    placeholder.hidden = false;
    fileNameEl.textContent = 'No file';
    fileMetaEl.textContent = 'PNG / JPG / WEBP';
    input.value = '';
    clearBtn.hidden = true;

    if (kind === 'vis') visBase64 = '';
    else irBase64 = '';
    checkCustomReady();
  }

  function readFileAsDataUrl(file) {
    return new Promise((resolve, reject) => {
      if (!file || !file.type.startsWith('image/')) {
        reject(new Error('Please select a valid image file.'));
        return;
      }

      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error('Failed to read the selected image.'));
      reader.readAsDataURL(file);
    });
  }

  async function handleCustomFileSelection(kind, file) {
    if (!file) return;

    try {
      const dataUrl = await readFileAsDataUrl(file);
      if (kind === 'vis') {
        visBase64 = dataUrl;
      } else {
        irBase64 = dataUrl;
      }

      setUploadPreview(kind, file, dataUrl);
      const clearBtn = document.querySelector(`.upload-clear-btn[data-role="${kind}"]`);
      if (clearBtn) clearBtn.hidden = false;
      checkCustomReady();
    } catch (err) {
      alert(err.message || 'Unable to read image.');
      clearUploadState(kind);
    }
  }

  function attachDropBehavior(uploadBox, kind) {
    const selector = kind === 'vis' ? visFileInput : irFileInput;

    uploadBox.addEventListener('dragover', (event) => {
      event.preventDefault();
      uploadBox.classList.add('drag-over');
    });

    uploadBox.addEventListener('dragleave', () => uploadBox.classList.remove('drag-over'));

    uploadBox.addEventListener('drop', (event) => {
      event.preventDefault();
      uploadBox.classList.remove('drag-over');
      const file = event.dataTransfer.files[0];
      if (file) {
        selector.files = event.dataTransfer.files;
        handleCustomFileSelection(kind, file);
      }
    });
  }

  function checkCustomReady() {
    btnUploadFuse.disabled = !(visBase64 && irBase64);
  }

  async function convertImageUrlToDataUrl(url) {
    const response = await fetch(url);
    const blob = await response.blob();
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onloadend = () => resolve(reader.result);
      reader.onerror = () => reject(new Error('Unable to import the current preset.'));
      reader.readAsDataURL(blob);
    });
  }

  async function useCurrentPresetAsCustom() {
    if (!sbsVisImg.src || !sbsIrImg.src) {
      alert('Select a sample pair first so the current preset can be used as a custom input pair.');
      return;
    }

    try {
      const [visDataUrl, irDataUrl] = await Promise.all([
        convertImageUrlToDataUrl(sbsVisImg.src),
        convertImageUrlToDataUrl(sbsIrImg.src)
      ]);

      visBase64 = visDataUrl;
      irBase64 = irDataUrl;

      const visFile = new File([''], `${currentPairId}_vis.png`, { type: 'image/png' });
      const irFile = new File([''], `${currentPairId}_ir.png`, { type: 'image/png' });

      setUploadPreview('vis', visFile, visDataUrl);
      setUploadPreview('ir', irFile, irDataUrl);

      document.querySelector('.upload-clear-btn[data-role="vis"]').hidden = false;
      document.querySelector('.upload-clear-btn[data-role="ir"]').hidden = false;
      checkCustomReady();
    } catch (err) {
      alert(err.message || 'Unable to use the current preset as a custom upload.');
    }
  }

  visFileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) handleCustomFileSelection('vis', file);
  });

  irFileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) handleCustomFileSelection('ir', file);
  });

  clearUploadButtons.forEach(button => {
    button.addEventListener('click', () => {
      clearUploadState(button.dataset.role);
    });
  });

  attachDropBehavior(visUploadBox, 'vis');
  attachDropBehavior(irUploadBox, 'ir');
  btnUseCurrentPreset.addEventListener('click', useCurrentPresetAsCustom);
  btnResetCustom.addEventListener('click', () => {
    clearUploadState('vis');
    clearUploadState('ir');
  });

  btnUploadFuse.addEventListener('click', async () => {
    if (!visBase64 || !irBase64) return;

    btnUploadFuse.disabled = true;
    executionMeta.textContent = 'Status: Fusing custom uploaded pair...';
    executionMeta.style.color = '#38bdf8';

    currentPairTitle.textContent = 'Custom Uploaded Pair';
    currentPairCategory.textContent = 'User Input';

    try {
      const res = await fetch('/api/fuse_custom', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          vis_b64: visBase64,
          ir_b64: irBase64,
          ...getAnalysisOptions()
        })
      });

      const data = await res.json();
      if (data.error) {
        alert('Custom fusion error: ' + data.error);
        return;
      }

      currentPairId = 'custom';
      currentFusedUrl = data.fused_img || '';
      currentDetectionsUrl = data.detections_img || '';
      sliderImgBefore.src = data.ir_img;
      sliderImgAfter.src = data.fused_img;

      sbsVisImg.src = data.vis_img;
      sbsIrImg.src = data.ir_img;
      sbsFusedImg.src = data.fused_img;

      featBaseImg.src = data.base_feat;
      featDetailImg.src = data.detail_feat;
      const analysisSummary = updateAnalysisOutputs(data);

      updateMetrics(data.metrics);
      executionMeta.textContent = `Status: Custom pair fused successfully${formatFusionMode()}${analysisSummary}`;
      executionMeta.style.color = '#34d399';
    } catch (err) {
      console.error(err);
      executionMeta.textContent = 'Status: Upload fusion failed';
    } finally {
      btnUploadFuse.disabled = false;
    }
  });

  function renderDetectorCanvas() {
    if (!annotationImageElement || !detectorCanvas.width) return;
    const context = detectorCanvas.getContext('2d');
    context.clearRect(0, 0, detectorCanvas.width, detectorCanvas.height);
    context.drawImage(annotationImageElement, 0, 0);
    annotationBoxes.forEach((item, index) => {
      const [x1, y1, x2, y2] = item.box;
      context.strokeStyle = '#22d3ee';
      context.lineWidth = Math.max(2, detectorCanvas.width / 600);
      context.strokeRect(x1, y1, x2 - x1, y2 - y1);
      context.fillStyle = 'rgba(6, 182, 212, 0.8)';
      context.font = `${Math.max(14, detectorCanvas.width / 70)}px sans-serif`;
      context.fillText(`${index + 1}. ${item.label}`, x1 + 3, Math.max(18, y1 - 5));
    });
    if (drawingStart && drawingCurrent) {
      const x1 = Math.min(drawingStart.x, drawingCurrent.x);
      const y1 = Math.min(drawingStart.y, drawingCurrent.y);
      const x2 = Math.max(drawingStart.x, drawingCurrent.x);
      const y2 = Math.max(drawingStart.y, drawingCurrent.y);
      context.strokeStyle = '#fbbf24';
      context.setLineDash([8, 5]);
      context.strokeRect(x1, y1, x2 - x1, y2 - y1);
      context.setLineDash([]);
    }
  }

  function renderDetectorBoxList() {
    detectorBoxList.replaceChildren();
    annotationBoxes.forEach((item, index) => {
      const row = document.createElement('li');
      const description = document.createElement('span');
      description.textContent = `${index + 1}. ${item.label}`;
      const remove = document.createElement('button');
      remove.type = 'button';
      remove.textContent = 'Remove';
      remove.setAttribute('aria-label', `Remove ${item.label} box`);
      remove.addEventListener('click', () => {
        annotationBoxes.splice(index, 1);
        annotationDirty = true;
        renderDetectorBoxList();
        renderDetectorCanvas();
        detectorSaveBtn.disabled = false;
      });
      row.append(description, remove);
      detectorBoxList.appendChild(row);
    });
    detectorUndoBtn.disabled = annotationBoxes.length === 0;
  }

  function updateDetectorDatasetSummary() {
    const labeled = annotationImages.filter(image => image.boxes && image.boxes.length).length;
    detectorDatasetCount.textContent =
      `${annotationImages.length} images · ${labeled} labeled · ${Math.max(0, 5 - labeled)} more to enable training`;
    detectorTrainBtn.disabled = labeled < 5;
    const classNames = new Set(annotationImages.flatMap(image =>
      (image.boxes || []).map(item => item.label)
    ));
    detectorClassList.replaceChildren();
    [...classNames].sort().forEach(name => {
      const option = document.createElement('option');
      option.value = name;
      detectorClassList.appendChild(option);
    });
  }

  async function loadAnnotationSet(selectId = null) {
    try {
      const response = await fetch('/api/annotations');
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Could not load local annotations.');
      annotationImages = data.images || [];
      detectorImageSelect.replaceChildren();
      annotationImages.forEach((image, index) => {
        const option = document.createElement('option');
        option.value = image.id;
        option.textContent = `${image.original_name || image.filename} (${(image.boxes || []).length} boxes)`;
        detectorImageSelect.appendChild(option);
      });
      updateDetectorDatasetSummary();

      const requestedIndex = annotationImages.findIndex(image => image.id === selectId);
      const index = requestedIndex >= 0 ? requestedIndex
        : Math.min(Math.max(currentAnnotationIndex, 0), annotationImages.length - 1);
      if (annotationImages.length) {
        await showAnnotationImage(index);
      } else {
        currentAnnotationIndex = -1;
        annotationImageElement = null;
        detectorCanvas.style.display = 'none';
        detectorCanvasHint.textContent = 'Add an image to begin. Drag on the image to draw a box around an object.';
        detectorBoxList.replaceChildren();
        detectorImageSelect.disabled = true;
      }
    } catch (error) {
      detectorDatasetCount.textContent = error.message;
    }
  }

  async function showAnnotationImage(index) {
    if (index < 0 || index >= annotationImages.length) return;
    if (annotationDirty && currentAnnotationIndex >= 0) {
      const saved = await saveAnnotationBoxes(false);
      if (!saved) return;
    }
    currentAnnotationIndex = index;
    const record = annotationImages[index];
    detectorImageSelect.disabled = false;
    detectorImageSelect.value = record.id;
    annotationBoxes = (record.boxes || []).map(item => ({
      label: item.label,
      box: [...item.box]
    }));
    annotationDirty = false;
    detectorSaveBtn.disabled = true;
    const image = new Image();
    image.onload = () => {
      annotationImageElement = image;
      detectorCanvas.width = image.naturalWidth;
      detectorCanvas.height = image.naturalHeight;
      detectorCanvas.style.display = 'block';
      detectorCanvasHint.textContent = 'Select a class, then drag around each object. Images and labels are saved locally.';
      renderDetectorCanvas();
      renderDetectorBoxList();
    };
    image.onerror = () => {
      detectorCanvasHint.textContent = 'Could not load this image. Please remove it from the local dataset and upload it again.';
    };
    image.src = record.url;
  }

  async function saveAnnotationBoxes(showMessage = true) {
    if (currentAnnotationIndex < 0) return false;
    detectorSaveBtn.disabled = true;
    try {
      const record = annotationImages[currentAnnotationIndex];
      const response = await fetch('/api/annotations/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_id: record.id, boxes: annotationBoxes })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Could not save the labels.');
      record.boxes = annotationBoxes.map(item => ({ label: item.label, box: [...item.box] }));
      annotationDirty = false;
      const option = detectorImageSelect.options[currentAnnotationIndex];
      option.textContent = `${record.original_name || record.filename} (${record.boxes.length} boxes)`;
      updateDetectorDatasetSummary();
      if (showMessage) detectorTrainStatus.textContent = 'Labels saved on this computer.';
      return true;
    } catch (error) {
      detectorTrainStatus.textContent = error.message;
      detectorSaveBtn.disabled = false;
      return false;
    }
  }

  function canvasPoint(event) {
    const rect = detectorCanvas.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(detectorCanvas.width, (event.clientX - rect.left) * detectorCanvas.width / rect.width)),
      y: Math.max(0, Math.min(detectorCanvas.height, (event.clientY - rect.top) * detectorCanvas.height / rect.height))
    };
  }

  detectorCanvas.addEventListener('pointerdown', event => {
    if (!annotationImageElement) return;
    if (!detectorClassInput.value.trim()) {
      detectorTrainStatus.textContent = 'Enter the object class before drawing a box.';
      return;
    }
    detectorCanvas.setPointerCapture(event.pointerId);
    drawingStart = canvasPoint(event);
    drawingCurrent = drawingStart;
  });
  detectorCanvas.addEventListener('pointermove', event => {
    if (!drawingStart) return;
    drawingCurrent = canvasPoint(event);
    renderDetectorCanvas();
  });
  detectorCanvas.addEventListener('pointerup', event => {
    if (!drawingStart) return;
    const end = canvasPoint(event);
    const x1 = Math.min(drawingStart.x, end.x);
    const y1 = Math.min(drawingStart.y, end.y);
    const x2 = Math.max(drawingStart.x, end.x);
    const y2 = Math.max(drawingStart.y, end.y);
    if (x2 - x1 >= 3 && y2 - y1 >= 3) {
      annotationBoxes.push({ label: detectorClassInput.value.trim(), box: [x1, y1, x2, y2] });
      annotationDirty = true;
      detectorSaveBtn.disabled = false;
      renderDetectorBoxList();
    }
    drawingStart = null;
    drawingCurrent = null;
    renderDetectorCanvas();
  });

  detectorImageInput.addEventListener('change', async () => {
    const files = [...detectorImageInput.files];
    for (const file of files) {
      if (!file.type.startsWith('image/')) continue;
      try {
        const imageData = await readFileAsDataUrl(file);
        const response = await fetch('/api/annotations/upload', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ filename: file.name, image_b64: imageData })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || `Could not add ${file.name}.`);
        await loadAnnotationSet(data.image.id);
      } catch (error) {
        detectorTrainStatus.textContent = error.message;
      }
    }
    detectorImageInput.value = '';
  });

  detectorImageSelect.addEventListener('change', async () => {
    const index = annotationImages.findIndex(image => image.id === detectorImageSelect.value);
    await showAnnotationImage(index);
  });
  detectorUndoBtn.addEventListener('click', () => {
    annotationBoxes.pop();
    annotationDirty = true;
    detectorSaveBtn.disabled = false;
    renderDetectorBoxList();
    renderDetectorCanvas();
  });
  detectorSaveBtn.addEventListener('click', () => saveAnnotationBoxes());

  async function refreshDetectorTrainingStatus() {
    try {
      const response = await fetch('/api/detector/train-status');
      const data = await response.json();
      const labeledCount = annotationImages.filter(image => image.boxes && image.boxes.length).length;
      detectorTrainBtn.disabled = data.status === 'running' || labeledCount < 5;
      detectorTrainStatus.textContent = data.status === 'running'
        ? 'Training is running. The dashboard stays available; this may take a while on CPU.'
        : data.status === 'complete'
          ? 'Training complete. The custom detector is now used by the fusion dashboard.'
          : data.status === 'failed'
            ? `Training failed (exit code ${data.exit_code}). See the log below.`
            : data.custom_model_available
              ? 'A trained custom detector is installed and will be used for detection.'
              : 'Label at least 5 images to enable training.';
      detectorTrainLog.textContent = data.log || '';
      detectorTrainLog.hidden = !data.log;
      if (data.status === 'running' && !detectorStatusTimer) {
        detectorStatusTimer = window.setInterval(refreshDetectorTrainingStatus, 3000);
      } else if (data.status !== 'running' && detectorStatusTimer) {
        window.clearInterval(detectorStatusTimer);
        detectorStatusTimer = null;
      }
    } catch (error) {
      detectorTrainStatus.textContent = `Could not check training status: ${error.message}`;
    }
  }

  detectorTrainBtn.addEventListener('click', async () => {
    if (annotationDirty && !(await saveAnnotationBoxes(false))) return;
    detectorTrainBtn.disabled = true;
    detectorTrainStatus.textContent = 'Starting detector training…';
    try {
      const response = await fetch('/api/detector/train', { method: 'POST' });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Training could not start.');
      await refreshDetectorTrainingStatus();
    } catch (error) {
      detectorTrainStatus.textContent = error.message;
      updateDetectorDatasetSummary();
    }
  });

  // Benchmark Loader
  async function loadBenchmark() {
    benchmarkTableBody.innerHTML = '<tr><td colspan="12" style="text-align:center; padding:20px;">Computing fusion and detection metrics across modality pairs...</td></tr>';
    try {
      const res = await fetch('/api/benchmark');
      const data = await res.json();
      benchmarkTableBody.innerHTML = '';

      if (data.benchmark && data.benchmark.length > 0) {
        let totalEN = 0, totalSD = 0, totalSF = 0, totalAG = 0, totalMI = 0, totalPSNR = 0, totalCC = 0;
        let totalVIFF = 0, totalQabf = 0, totalLatency = 0, totalDetections = 0;
        const count = data.benchmark.length;

        data.benchmark.forEach(row => {
          totalEN += row.EN;
          totalSD += row.SD;
          totalSF += row.SF;
          totalAG += row.AG;
          totalMI += row.MI;
          totalPSNR += row.PSNR;
          totalCC += row.CC;
          totalVIFF += row.VIFF;
          totalQabf += row.Qabf;
          totalLatency += row.inference_ms;
          totalDetections += row.detection_count;

          const tr = document.createElement('tr');
          tr.innerHTML = `
            <td style="font-weight:700; color:#f8fafc;">${row.pair}</td>
            <td style="color:#38bdf8;">${row.EN.toFixed(2)}</td>
            <td>${row.SD.toFixed(2)}</td>
            <td>${row.SF.toFixed(2)}</td>
            <td>${row.AG.toFixed(2)}</td>
            <td style="color:#a7f3d0;">${row.MI.toFixed(2)}</td>
            <td>${row.PSNR.toFixed(2)} dB</td>
            <td style="color:#c4b5fd;">${row.CC.toFixed(3)}</td>
            <td>${row.VIFF.toFixed(3)}</td>
            <td>${row.Qabf.toFixed(3)}</td>
            <td>${row.inference_ms.toFixed(0)}</td>
            <td>${row.detection_count}</td>
          `;
          benchmarkTableBody.appendChild(tr);
        });

        // Summary row
        const avgRow = document.createElement('tr');
        avgRow.style.background = 'rgba(56, 189, 248, 0.08)';
        avgRow.style.fontWeight = '700';
        avgRow.innerHTML = `
          <td style="color:#38bdf8;">MEAN (AVERAGE)</td>
          <td style="color:#38bdf8;">${(totalEN / count).toFixed(2)}</td>
          <td>${(totalSD / count).toFixed(2)}</td>
          <td>${(totalSF / count).toFixed(2)}</td>
          <td>${(totalAG / count).toFixed(2)}</td>
          <td style="color:#a7f3d0;">${(totalMI / count).toFixed(2)}</td>
          <td>${(totalPSNR / count).toFixed(2)} dB</td>
          <td style="color:#c4b5fd;">${(totalCC / count).toFixed(3)}</td>
          <td>${(totalVIFF / count).toFixed(3)}</td>
          <td>${(totalQabf / count).toFixed(3)}</td>
          <td>${(totalLatency / count).toFixed(0)}</td>
          <td>${(totalDetections / count).toFixed(1)}</td>
        `;
        benchmarkTableBody.appendChild(avgRow);
      }
    } catch (err) {
      benchmarkTableBody.innerHTML = `<tr><td colspan="12" style="color:#f87171;">Failed to load benchmark data: ${err}</td></tr>`;
    }
  }

  btnRefreshBenchmark.addEventListener('click', loadBenchmark);

  // Initialize
  loadPresets();
});
