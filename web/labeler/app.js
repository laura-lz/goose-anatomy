const anatomyLabels = [
  ["1", "full_goose_good", "Good"],
  ["2", "full_goose_mask_bad", "Mask Bad"],
  ["3", "head_missing", "Head Missing"],
  ["4", "body_missing", "Body Missing"],
  ["5", "partial_cutoff", "Cut Off"],
  ["6", "multi_goose", "Multi Goose"],
  ["7", "not_goose", "Not Goose"],
  ["8", "unclear", "Unclear"],
  ["9", "good_multi_goose", "Good Multi"],
];

const backgroundLabels = [
  ["s", "sky", "Sky"],
  ["w", "water", "Water"],
  ["l", "land", "Land"],
  ["n", "snow", "Snow"],
  ["m", "mixed", "Mixed"],
  ["u", "unknown", "Unknown"],
];

const partLabels = [
  ["h", "head", "Head"],
  ["b", "body", "Body"],
  ["g", "legs", "Legs"],
];

const maskIssueLabels = [
  ["x", "includes_background", "Includes Background"],
];

const partColors = {
  head: "#1f6f8b",
  body: "#28724f",
  legs: "#9b5a16",
};

const state = {
  items: [],
  labels: {},
  queue: "masked",
  index: 0,
  anatomyLabel: "",
  backgroundLabel: "",
  maskIssues: new Set(),
  activePart: "head",
  partBoxes: {},
  absentParts: new Set(),
  draftBox: null,
  dragStart: null,
};

const el = {
  statusText: document.querySelector("#statusText"),
  queueSelect: document.querySelector("#queueSelect"),
  prevButton: document.querySelector("#prevButton"),
  nextButton: document.querySelector("#nextButton"),
  cropImage: document.querySelector("#cropImage"),
  partCanvas: document.querySelector("#partCanvas"),
  cutoutImage: document.querySelector("#cutoutImage"),
  silhouetteImage: document.querySelector("#silhouetteImage"),
  itemId: document.querySelector("#itemId"),
  itemBatch: document.querySelector("#itemBatch"),
  progressText: document.querySelector("#progressText"),
  progressBar: document.querySelector("#progressBar"),
  anatomyButtons: document.querySelector("#anatomyButtons"),
  backgroundButtons: document.querySelector("#backgroundButtons"),
  maskIssueButtons: document.querySelector("#maskIssueButtons"),
  partButtons: document.querySelector("#partButtons"),
  useCnnBoxesButton: document.querySelector("#useCnnBoxesButton"),
  absentPartButton: document.querySelector("#absentPartButton"),
  clearPartButton: document.querySelector("#clearPartButton"),
  clearBoxesButton: document.querySelector("#clearBoxesButton"),
  notesInput: document.querySelector("#notesInput"),
  saveButton: document.querySelector("#saveButton"),
  skipButton: document.querySelector("#skipButton"),
  autoStatus: document.querySelector("#autoStatus"),
  autoReasons: document.querySelector("#autoReasons"),
  scoreText: document.querySelector("#scoreText"),
  sourceText: document.querySelector("#sourceText"),
};

function initButtons() {
  for (const [key, value, label] of anatomyLabels) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "labelButton";
    button.dataset.label = value;
    button.textContent = `${key} ${label}`;
    button.addEventListener("click", () => setAnatomy(value));
    el.anatomyButtons.appendChild(button);
  }

  for (const [key, value, label] of backgroundLabels) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "labelButton";
    button.dataset.label = value;
    button.textContent = `${key} ${label}`;
    button.addEventListener("click", () => setBackground(value));
    el.backgroundButtons.appendChild(button);
  }

  for (const [key, value, label] of maskIssueLabels) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "labelButton issueButton";
    button.dataset.issue = value;
    button.textContent = `${key} ${label}`;
    button.addEventListener("click", () => toggleMaskIssue(value));
    el.maskIssueButtons.appendChild(button);
  }

  for (const [key, value, label] of partLabels) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "labelButton partButton";
    button.dataset.part = value;
    button.textContent = `${key} ${label}`;
    button.addEventListener("click", () => setActivePart(value));
    el.partButtons.appendChild(button);
  }
}

async function loadItems() {
  const response = await fetch("/api/items?mode=review-first");
  if (!response.ok) throw new Error(`load failed: ${response.status}`);
  const data = await response.json();
  state.items = data.items || [];
  state.labels = data.labels || {};
  state.index = 0;
  chooseVisibleQueue();
  el.queueSelect.value = state.queue;
  render();
}

function chooseVisibleQueue() {
  if (queueItems(state.queue).length) return;
  const fallback = ["masked", "mask-rejects", "labeled", "model-review", "review", "all"].find((queue) => queueItems(queue).length);
  if (fallback) state.queue = fallback;
}

function queueItems(queue = state.queue) {
  if (queue === "all") return state.items;
  if (queue === "labeled") {
    return state.items.filter((item) => Boolean(state.labels[item.item_key]));
  }
  if (queue === "masked") {
    return state.items.filter((item) => item.item_kind === "mask" || item.item_kind === "mask_reject");
  }
  if (queue === "mask-rejects") {
    return state.items.filter((item) => item.item_kind === "mask_reject");
  }
  if (queue === "model-review") {
    return state.items.filter((item) => item.label_model_status === "review");
  }
  if (queue === "review") {
    return state.items.filter((item) => item.mask_review_status === "review" || item.mask_anatomy_status === "review" || item.item_kind === "mask_reject");
  }
  if (queue === "crop-review") {
    return state.items.filter((item) => item.item_kind === "crop" && item.crop_quality_status === "review");
  }
  if (queue === "crop-reject") {
    return state.items.filter((item) => item.item_kind === "crop" && item.crop_quality_status === "reject");
  }
  if (queue === "goosetype-crops") {
    return state.items.filter((item) => item.batch === "data/crops_goosetype_photos");
  }
  if (queue === "goosetype-unlabeled") {
    return state.items.filter((item) => item.batch === "data/crops_goosetype_photos" && !state.labels[item.item_key]);
  }
  if (queue === "crops") {
    return state.items.filter((item) => item.item_kind === "crop");
  }
  return state.items.filter((item) => item.item_kind !== "crop" && !state.labels[item.item_key]);
}

function currentItem() {
  const items = queueItems();
  if (!items.length) return null;
  state.index = Math.max(0, Math.min(state.index, items.length - 1));
  return items[state.index];
}

function render() {
  const items = queueItems();
  const item = currentItem();
  const labeledCount = Object.keys(state.labels).length;
  el.statusText.textContent = `${labeledCount} labeled · ${items.length} in queue`;
  el.progressText.textContent = items.length ? `${state.index + 1} / ${items.length}` : "0 / 0";
  el.progressBar.style.width = items.length ? `${((state.index + 1) / items.length) * 100}%` : "0%";

  if (!item) {
    renderEmpty();
    return;
  }

  const saved = state.labels[item.item_key] || {};
  state.anatomyLabel = saved.anatomy_label || "";
  state.backgroundLabel = saved.background_label || "";
  state.maskIssues = new Set(saved.mask_issues || []);
  state.partBoxes = normalizePartBoxes(saved.part_boxes || {});
  state.absentParts = new Set(saved.absent_parts || []);
  state.draftBox = null;
  state.dragStart = null;
  el.notesInput.value = saved.notes || "";

  setPreviewImage(el.cropImage, item.asset_urls?.crop, "No crop image");
  setPreviewImage(el.cutoutImage, item.asset_urls?.cutout, "No cutout yet");
  setPreviewImage(el.silhouetteImage, item.asset_urls?.silhouette, "No silhouette yet");
  el.itemId.textContent = item.id || "-";
  el.itemBatch.textContent = [item.item_kind, item.batch, item.already_masked ? "already masked" : ""].filter(Boolean).join(" · ") || "-";
  el.autoStatus.textContent = [
    item.item_kind && `kind=${item.item_kind}`,
    item.mask_review_status && `review=${item.mask_review_status}`,
    item.mask_anatomy_status && `anatomy=${item.mask_anatomy_status}`,
    item.label_model_status && `model=${item.label_model_status}`,
    item.crop_quality_status && `crop=${item.crop_quality_status}`,
    item.rejected_reason && `reject=${item.rejected_reason}`,
  ].filter(Boolean).join(" · ") || "-";
  el.autoReasons.textContent = [
    ...(item.mask_review_reasons || []),
    ...(item.mask_anatomy_reasons || []),
    ...(item.mask_quality_reasons || []),
    ...(item.crop_quality_reasons || []),
    item.rejected_reason,
  ].filter(unique).join(", ") || "-";
  el.scoreText.textContent = [
    score("mask", item.mask_quality_score),
    score("goose", item.goose_candidate_score),
    score("anatomy", item.mask_anatomy_score),
    score("label", item.label_model_good_probability),
    item.label_model_status && `model=${item.label_model_status}`,
    item.cnn_anatomy_label && `cnn=${item.cnn_anatomy_label}`,
    score("cnn", item.cnn_anatomy_confidence),
    item.cnn_background_label && `cnn_bg=${item.cnn_background_label}`,
    item.background_label && `bg=${item.background_label}`,
  ].filter(Boolean).join(" · ") || "-";
  el.sourceText.textContent = item.source_image || item.crop_path || "-";
  updateActiveButtons();
  requestAnimationFrame(drawPartBoxes);
}

function renderEmpty() {
  el.cropImage.removeAttribute("src");
  el.cutoutImage.removeAttribute("src");
  el.silhouetteImage.removeAttribute("src");
  el.itemId.textContent = "Done";
  el.itemBatch.textContent = "-";
  el.autoStatus.textContent = "-";
  el.autoReasons.textContent = "-";
  el.scoreText.textContent = "-";
  el.sourceText.textContent = "-";
  el.notesInput.value = "";
  state.anatomyLabel = "";
  state.backgroundLabel = "";
  state.maskIssues = new Set();
  state.partBoxes = {};
  state.absentParts = new Set();
  state.draftBox = null;
  updateActiveButtons();
  drawPartBoxes();
}

function unique(value, index, array) {
  return value && array.indexOf(value) === index;
}

function score(label, value) {
  if (value === null || value === undefined || value === "") return "";
  const number = Number(value);
  if (!Number.isFinite(number)) return "";
  return `${label}=${number.toFixed(2)}`;
}

function setPreviewImage(image, url, missingText) {
  if (url) {
    image.src = url;
    image.dataset.missing = "false";
    image.title = "";
    return;
  }
  image.src = placeholderSvg(missingText);
  image.dataset.missing = "true";
  image.title = missingText;
}

function placeholderSvg(text) {
  const escaped = String(text).replace(/[&<>"]/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    "\"": "&quot;",
  })[char]);
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(`
    <svg xmlns="http://www.w3.org/2000/svg" width="480" height="360" viewBox="0 0 480 360">
      <rect width="480" height="360" fill="#f4f7f8"/>
      <rect x="24" y="24" width="432" height="312" fill="none" stroke="#c7d0d6" stroke-width="2" stroke-dasharray="8 8"/>
      <text x="240" y="180" text-anchor="middle" dominant-baseline="middle"
        font-family="system-ui, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
        font-size="22" fill="#66727c">${escaped}</text>
    </svg>
  `)}`;
}

function setAnatomy(value) {
  state.anatomyLabel = value;
  updateActiveButtons();
}

function setBackground(value) {
  state.backgroundLabel = value;
  updateActiveButtons();
}

function toggleMaskIssue(value) {
  if (state.maskIssues.has(value)) {
    state.maskIssues.delete(value);
  } else {
    state.maskIssues.add(value);
  }
  updateActiveButtons();
}

function setActivePart(value) {
  state.activePart = value;
  updateActiveButtons();
}

function updateActiveButtons() {
  for (const button of el.anatomyButtons.querySelectorAll("button")) {
    button.classList.toggle("active", button.dataset.label === state.anatomyLabel);
  }
  for (const button of el.backgroundButtons.querySelectorAll("button")) {
    button.classList.toggle("active", button.dataset.label === state.backgroundLabel);
  }
  for (const button of el.maskIssueButtons.querySelectorAll("button")) {
    button.classList.toggle("active", state.maskIssues.has(button.dataset.issue));
  }
  for (const button of el.partButtons.querySelectorAll("button")) {
    button.classList.toggle("active", button.dataset.part === state.activePart);
    button.classList.toggle("absent", state.absentParts.has(button.dataset.part));
  }
  el.absentPartButton.textContent = `No ${state.activePart}`;
}

async function saveCurrent() {
  const item = currentItem();
  if (!item || !state.anatomyLabel) return;
  const payload = {
    item_key: item.item_key,
    id: item.id,
    batch: item.batch,
    anatomy_label: state.anatomyLabel,
    background_label: state.backgroundLabel,
    mask_issues: Array.from(state.maskIssues).sort(),
    part_boxes: acceptedPartBoxes(item),
    absent_parts: Array.from(state.absentParts).sort(),
    notes: el.notesInput.value,
  };
  el.saveButton.disabled = true;
  try {
    const response = await fetch("/api/labels", {
      method: "POST",
      headers: {"content-type": "application/json"},
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      const errorPayload = await response.json().catch(() => ({}));
      throw new Error(errorPayload.error || `save failed: ${response.status}`);
    }
    const data = await response.json();
    state.labels = data.labels || state.labels;
    el.statusText.textContent = `${Object.keys(state.labels).length} labeled · saved`;
    move(1);
  } catch (error) {
    el.statusText.textContent = `Save failed: ${error.message}`;
  } finally {
    el.saveButton.disabled = false;
  }
}

function move(delta) {
  const items = queueItems();
  if (!items.length) {
    render();
    return;
  }
  state.index = Math.max(0, Math.min(state.index + delta, items.length - 1));
  render();
}

function skipCurrent() {
  move(1);
}

function handleKeydown(event) {
  if (event.target === el.notesInput) {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
      event.preventDefault();
      saveCurrent();
    }
    return;
  }

  const anatomy = anatomyLabels.find(([key]) => key === event.key);
  if (anatomy) {
    event.preventDefault();
    setAnatomy(anatomy[1]);
    return;
  }
  const background = backgroundLabels.find(([key]) => key === event.key.toLowerCase());
  if (background) {
    event.preventDefault();
    setBackground(background[1]);
    return;
  }
  const part = partLabels.find(([key]) => key === event.key.toLowerCase());
  if (part) {
    event.preventDefault();
    setActivePart(part[1]);
    return;
  }
  const maskIssue = maskIssueLabels.find(([key]) => key === event.key.toLowerCase());
  if (maskIssue) {
    event.preventDefault();
    toggleMaskIssue(maskIssue[1]);
    return;
  }
  if (event.key === "Backspace" || event.key === "Delete") {
    event.preventDefault();
    markActivePartAbsent();
    return;
  }
  if (event.key === "Enter") {
    event.preventDefault();
    saveCurrent();
  } else if (event.key === "ArrowRight") {
    event.preventDefault();
    move(1);
  } else if (event.key === "ArrowLeft") {
    event.preventDefault();
    move(-1);
  } else if (event.key === " ") {
    event.preventDefault();
    skipCurrent();
  }
}

function initEvents() {
  el.queueSelect.addEventListener("change", () => {
    state.queue = el.queueSelect.value;
    state.index = 0;
    render();
  });
  el.prevButton.addEventListener("click", () => move(-1));
  el.nextButton.addEventListener("click", () => move(1));
  el.saveButton.addEventListener("click", saveCurrent);
  el.skipButton.addEventListener("click", skipCurrent);
  el.useCnnBoxesButton.addEventListener("click", useCnnBoxes);
  el.absentPartButton.addEventListener("click", markActivePartAbsent);
  el.clearPartButton.addEventListener("click", clearActivePart);
  el.clearBoxesButton.addEventListener("click", clearAllParts);
  el.cropImage.addEventListener("load", drawPartBoxes);
  window.addEventListener("resize", drawPartBoxes);
  el.partCanvas.addEventListener("pointerdown", startPartDrag);
  el.partCanvas.addEventListener("pointermove", movePartDrag);
  el.partCanvas.addEventListener("pointerup", finishPartDrag);
  el.partCanvas.addEventListener("pointercancel", cancelPartDrag);
  document.addEventListener("keydown", handleKeydown);
}

function normalizePartBoxes(value) {
  const boxes = {};
  for (const part of partLabels.map((entry) => entry[1])) {
    const partBoxes = normalizeBoxList(value[part]);
    if (partBoxes.length) {
      boxes[part] = partBoxes;
    }
  }
  return boxes;
}

function normalizeBoxList(value) {
  const rawBoxes = isBox(value) ? [value] : Array.isArray(value) ? value : [];
  return rawBoxes
    .filter(isBox)
    .map((box) => box.map((number) => Math.round(Number(number) || 0)))
    .filter((box) => box[2] > 0 && box[3] > 0);
}

function isBox(value) {
  return Array.isArray(value) && value.length === 4 && !value.some(Array.isArray);
}

function clearActivePart() {
  delete state.partBoxes[state.activePart];
  state.absentParts.delete(state.activePart);
  state.draftBox = null;
  updateActiveButtons();
  drawPartBoxes();
}

function clearAllParts() {
  state.partBoxes = {};
  state.absentParts = new Set();
  state.draftBox = null;
  updateActiveButtons();
  drawPartBoxes();
}

function useCnnBoxes() {
  const item = currentItem();
  state.partBoxes = normalizePartBoxes(item?.cnn_part_boxes || {});
  state.absentParts = new Set();
  updateActiveButtons();
  state.draftBox = null;
  drawPartBoxes();
}

function acceptedPartBoxes(item) {
  const boxes = normalizePartBoxes(state.partBoxes);
  const cnnBoxes = normalizePartBoxes(item?.cnn_part_boxes || {});
  for (const [part, partBoxes] of Object.entries(cnnBoxes)) {
    if (!boxes[part] && !state.absentParts.has(part)) {
      boxes[part] = partBoxes;
    }
  }
  return boxes;
}

function markActivePartAbsent() {
  delete state.partBoxes[state.activePart];
  state.absentParts.add(state.activePart);
  state.draftBox = null;
  updateActiveButtons();
  drawPartBoxes();
}

function imageDisplayRect() {
  const canvasRect = el.partCanvas.getBoundingClientRect();
  const naturalWidth = el.cropImage.naturalWidth;
  const naturalHeight = el.cropImage.naturalHeight;
  if (!canvasRect.width || !canvasRect.height || !naturalWidth || !naturalHeight) return null;
  const scale = Math.min(canvasRect.width / naturalWidth, canvasRect.height / naturalHeight);
  const width = naturalWidth * scale;
  const height = naturalHeight * scale;
  return {
    x: (canvasRect.width - width) / 2,
    y: (canvasRect.height - height) / 2,
    width,
    height,
    scale,
    naturalWidth,
    naturalHeight,
  };
}

function canvasPoint(event) {
  const rect = el.partCanvas.getBoundingClientRect();
  return {x: event.clientX - rect.left, y: event.clientY - rect.top};
}

function imagePoint(event) {
  const display = imageDisplayRect();
  if (!display) return null;
  const point = canvasPoint(event);
  const x = Math.max(0, Math.min(display.naturalWidth, (point.x - display.x) / display.scale));
  const y = Math.max(0, Math.min(display.naturalHeight, (point.y - display.y) / display.scale));
  return {x, y};
}

function startPartDrag(event) {
  const item = currentItem();
  if (!item || !item.asset_urls?.crop) return;
  const point = imagePoint(event);
  if (!point) return;
  state.dragStart = point;
  state.draftBox = [point.x, point.y, 1, 1];
  el.partCanvas.setPointerCapture(event.pointerId);
  drawPartBoxes();
}

function movePartDrag(event) {
  if (!state.dragStart) return;
  const point = imagePoint(event);
  if (!point) return;
  state.draftBox = boxFromPoints(state.dragStart, point);
  drawPartBoxes();
}

function finishPartDrag(event) {
  if (!state.dragStart || !state.draftBox) return;
  const point = imagePoint(event);
  const box = boxFromPoints(state.dragStart, point || state.dragStart).map((value) => Math.round(value));
  if (box[2] >= 3 && box[3] >= 3) {
    state.partBoxes[state.activePart] ||= [];
    state.partBoxes[state.activePart].push(box);
    state.absentParts.delete(state.activePart);
    updateActiveButtons();
  }
  state.dragStart = null;
  state.draftBox = null;
  drawPartBoxes();
}

function cancelPartDrag() {
  state.dragStart = null;
  state.draftBox = null;
  drawPartBoxes();
}

function boxFromPoints(start, end) {
  const x0 = Math.min(start.x, end.x);
  const y0 = Math.min(start.y, end.y);
  const x1 = Math.max(start.x, end.x);
  const y1 = Math.max(start.y, end.y);
  return [x0, y0, x1 - x0, y1 - y0];
}

function drawPartBoxes() {
  const canvas = el.partCanvas;
  const display = imageDisplayRect();
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(rect.width * ratio));
  canvas.height = Math.max(1, Math.round(rect.height * ratio));
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);
  if (!display) return;

  for (const [part, boxes] of Object.entries(state.partBoxes)) {
    for (const box of boxes) {
      drawBox(ctx, display, part, box, false);
    }
  }
  const item = currentItem();
  const cnnBoxes = normalizePartBoxes(item?.cnn_part_boxes || {});
  for (const [part, boxes] of Object.entries(cnnBoxes)) {
    if (!state.partBoxes[part] && !state.absentParts.has(part)) {
      for (const box of boxes) {
        drawBox(ctx, display, part, box, true, "CNN");
      }
    }
  }
  if (state.draftBox) {
    drawBox(ctx, display, state.activePart, state.draftBox, true, "DRAFT");
  }
}

function drawBox(ctx, display, part, box, draft, suffix = "") {
  const color = partColors[part] || "#1f6f8b";
  const [x, y, width, height] = box;
  const sx = display.x + x * display.scale;
  const sy = display.y + y * display.scale;
  const sw = width * display.scale;
  const sh = height * display.scale;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = draft ? 2 : 3;
  ctx.setLineDash(draft ? [6, 4] : []);
  ctx.strokeRect(sx, sy, sw, sh);
  ctx.globalAlpha = draft ? 0.08 : 0.14;
  ctx.fillRect(sx, sy, sw, sh);
  ctx.globalAlpha = 1;
  ctx.font = "12px system-ui, sans-serif";
  const label = suffix ? `${part.toUpperCase()} ${suffix}` : part.toUpperCase();
  const labelWidth = ctx.measureText(label).width + 10;
  ctx.fillRect(sx, Math.max(0, sy - 20), labelWidth, 18);
  ctx.fillStyle = "#ffffff";
  ctx.fillText(label, sx + 5, Math.max(12, sy - 7));
  ctx.restore();
}

initButtons();
initEvents();
loadItems().catch((error) => {
  el.statusText.textContent = error.message;
});
