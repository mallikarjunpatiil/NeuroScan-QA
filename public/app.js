/* ============================================================================
 * NeuroScan QA — Client-Side Browser Engine (Vercel Static Edition)
 * Research prototype. Not a medical device. Not for clinical use.
 *
 * Aligns with principles of:
 *   - IEC 62304 (modular architecture, version tagging, audit logging)
 *   - ISO 14971 (fail-safe checks, automation-bias mitigations, disclaimers)
 *   - HIPAA Safe Harbor & DPDP Act 2023 (100% in-memory, zero server upload)
 *
 * IMPORTANT: 2D segmentation in browser mode uses classical computer-vision
 * heuristics (Brain asymmetric hyperintense lesion detector; Spine CSF-canal
 * anchored vertebral-body extractor ported from pipeline/spine_seg.py).
 * Full 3D NIfTI SegResNet ONNX inference lives in pipeline/ for offline Python.
 * ============================================================================ */

(function () {
  "use strict";

  const APP_VERSION = "v1.0.0-vercel";
  const ENGINE_LABEL = "Browser Demo Heuristic (JS/Canvas)";
  const MAX_PROC_DIM = 384; // Crisp, responsive real-time processing size
  const SPINE_KEYWORDS = ["spine", "spinal", "stir", "lumbar", "verteb", "disc", "cord", "sacr"];

  // Session state (strictly in-memory; never persisted to localStorage or server)
  const state = {
    consentGiven: false,
    auditLog: [],
    scan: null, // Active analyzed scan object
    settings: {
      threshold: 0.50,
      opacity: 0.65,
      minCompPx: 50,
      overlayStyle: "red", // "red" | "brats"
      showWT: true,
      showTC: true,
      showET: true,
    },
    reviewer: {
      name: "",
      comments: "",
      decisions: {}, // region -> "Accept" | "Edit needed" | "Reject"
    },
    view3d: {
      yaw: 0.55,
      pitch: 0.35,
      zoom: 1.0,
      dragging: false,
      lastX: 0,
      lastY: 0,
      autoRotate: true,
    },
    activePage: "home",
    activeTab: "tab-snapshot",
  };

  // ==================== AUDIT LOGGER (IN-MEMORY JSONL) ====================
  function logAudit(action, details = {}) {
    const entry = {
      timestamp_utc: new Date().toISOString(),
      app_version: APP_VERSION,
      engine: ENGINE_LABEL,
      action,
      ...details,
    };
    state.auditLog.push(entry);
    const el = document.getElementById("sidebarAuditCount");
    if (el) el.textContent = String(state.auditLog.length);
  }

  function downloadAuditJsonl() {
    const lines = state.auditLog.map((e) => JSON.stringify(e)).join("\n") + "\n";
    triggerDownload(
      new Blob([lines], { type: "application/x-ndjson" }),
      `neuroscan_qa_audit_${Date.now()}.jsonl`
    );
    logAudit("audit_log_downloaded", { event_count: state.auditLog.length });
  }

  function triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  }

  // ==================== NAVIGATION & MOBILE DRAWER ====================
  function navigateTo(pageId) {
    state.activePage = pageId;
    document.querySelectorAll(".page").forEach((p) => {
      p.classList.toggle("active", p.id === `page-${pageId}`);
    });
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.page === pageId);
    });
    closeMobileDrawer();
    if (state.scan) {
      if (pageId === "review") renderReviewPage();
      if (pageId === "report") renderReportPage();
      if (pageId === "viewer3d") render3DPage();
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function closeMobileDrawer() {
    document.getElementById("sidebar").classList.remove("open");
    document.getElementById("sidebarOverlay").classList.remove("open");
  }

  // ==================== SHA-256 HASHING (WEB CRYPTO) ====================
  async function computeSha256(arrayBuffer) {
    if (window.crypto && window.crypto.subtle) {
      const hashBuf = await window.crypto.subtle.digest("SHA-256", arrayBuffer);
      return Array.from(new Uint8Array(hashBuf))
        .map((b) => b.toString(16).padStart(2, "0"))
        .join("");
    }
    return "unavailable-in-insecure-context";
  }

  function detectAnatomyFromName(filename) {
    const low = (filename || "").toLowerCase();
    return SPINE_KEYWORDS.some((kw) => low.includes(kw)) ? "spine" : "brain";
  }

  // ==================== IMAGE LOADING ====================
  function loadImageFromBlob(blob) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        resolve(img);
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        reject(new Error("Could not decode image file. Please provide a valid PNG or JPEG."));
      };
      img.src = url;
    });
  }

  function extractGrayscale(img, maxDim = MAX_PROC_DIM) {
    const natW = img.naturalWidth || img.width;
    const natH = img.naturalHeight || img.height;
    if (natW <= 0 || natH <= 0) {
      throw new Error("Image has zero width or height.");
    }
    const scale = Math.min(1, maxDim / Math.max(natW, natH));
    const w = Math.max(16, Math.round(natW * scale));
    const h = Math.max(16, Math.round(natH * scale));
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, w, h);
    const rgba = ctx.getImageData(0, 0, w, h).data;
    const gray = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) {
      const r = rgba[i * 4];
      const g = rgba[i * 4 + 1];
      const b = rgba[i * 4 + 2];
      gray[i] = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
    }
    return { gray, w, h, natW, natH };
  }

  // ==================== DENOISING + TILED CLAHE (DISPLAY ONLY) ====================
  function bilateralDenoise(src, w, h, sigmaRange = 22) {
    // Fast 3x3 edge-preserving bilateral filter (matches clinical display smoothing)
    const dst = new Uint8Array(w * h);
    const invTwoSigR2 = 1 / (2 * sigmaRange * sigmaRange);
    const rangeLut = new Float32Array(256);
    for (let d = 0; d < 256; d++) {
      rangeLut[d] = Math.exp(-(d * d) * invTwoSigR2);
    }
    // Spatial 3x3 weights (sigma ~ 1.0)
    const sw = [0.3679, 0.6065, 0.3679, 0.6065, 1.0, 0.6065, 0.3679, 0.6065, 0.3679];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const center = src[y * w + x];
        let sum = 0;
        let wsum = 0;
        let k = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = Math.min(h - 1, Math.max(0, y + dy));
          const rowOff = yy * w;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = Math.min(w - 1, Math.max(0, x + dx));
            const val = src[rowOff + xx];
            const weight = sw[k++] * rangeLut[Math.abs(val - center)];
            sum += val * weight;
            wsum += weight;
          }
        }
        dst[y * w + x] = Math.round(sum / wsum);
      }
    }
    return dst;
  }

  function applyClahe(src, w, h, gridX = 8, gridY = 8, clipFactor = 2.2) {
    // Real tiled CLAHE with bilinear CDF interpolation
    const tileW = w / gridX;
    const tileH = h / gridY;
    const cdfs = new Array(gridX * gridY);

    for (let ty = 0; ty < gridY; ty++) {
      const y0 = Math.floor(ty * tileH);
      const y1 = ty === gridY - 1 ? h : Math.floor((ty + 1) * tileH);
      for (let tx = 0; tx < gridX; tx++) {
        const x0 = Math.floor(tx * tileW);
        const x1 = tx === gridX - 1 ? w : Math.floor((tx + 1) * tileW);
        const hist = new Float32Array(256);
        let count = 0;
        for (let y = y0; y < y1; y++) {
          const row = y * w;
          for (let x = x0; x < x1; x++) {
            hist[src[row + x]]++;
            count++;
          }
        }
        if (count === 0) count = 1;
        // Clip histogram and redistribute excess evenly
        const clipLimit = Math.max(1, (clipFactor * count) / 256);
        let excess = 0;
        for (let i = 0; i < 256; i++) {
          if (hist[i] > clipLimit) {
            excess += hist[i] - clipLimit;
            hist[i] = clipLimit;
          }
        }
        const bonus = excess / 256;
        const cdf = new Uint8Array(256);
        let acc = 0;
        for (let i = 0; i < 256; i++) {
          acc += hist[i] + bonus;
          cdf[i] = Math.min(255, Math.max(0, Math.round((acc / count) * 255)));
        }
        cdfs[ty * gridX + tx] = cdf;
      }
    }

    const dst = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      const gy = (y + 0.5) / tileH - 0.5;
      const ty0 = Math.max(0, Math.min(gridY - 1, Math.floor(gy)));
      const ty1 = Math.max(0, Math.min(gridY - 1, ty0 + 1));
      const fy = Math.max(0, Math.min(1, gy - ty0));
      for (let x = 0; x < w; x++) {
        const gx = (x + 0.5) / tileW - 0.5;
        const tx0 = Math.max(0, Math.min(gridX - 1, Math.floor(gx)));
        const tx1 = Math.max(0, Math.min(gridX - 1, tx0 + 1));
        const fx = Math.max(0, Math.min(1, gx - tx0));
        const v = src[y * w + x];
        const c00 = cdfs[ty0 * gridX + tx0][v];
        const c10 = cdfs[ty0 * gridX + tx1][v];
        const c01 = cdfs[ty1 * gridX + tx0][v];
        const c11 = cdfs[ty1 * gridX + tx1][v];
        const top = c00 + (c10 - c00) * fx;
        const bot = c01 + (c11 - c01) * fx;
        dst[y * w + x] = Math.round(top + (bot - top) * fy);
      }
    }
    return dst;
  }

  function enhanceForDisplay(gray, w, h) {
    // Denoise first, then mild CLAHE blended gently on background so dark MRI bg stays clean
    const denoised = bilateralDenoise(gray, w, h, 24);
    const clahe = applyClahe(denoised, w, h, 8, 8, 2.0);
    const out = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) {
      // Suppress extreme noise amplification in pure black air regions (< 10)
      if (denoised[i] < 10) {
        out[i] = denoised[i];
      } else {
        const blend = denoised[i] < 28 ? (denoised[i] - 10) / 18 : 0.72;
        out[i] = Math.round(denoised[i] * (1 - blend) + clahe[i] * blend);
      }
    }
    return { denoised, enhanced: out };
  }

  // ==================== 7 IMAGE QUALITY METRICS ====================
  function computeQualityMetrics(gray, w, h) {
    const n = w * h;
    let sum = 0;
    const hist = new Uint32Array(256);
    for (let i = 0; i < n; i++) {
      const v = gray[i];
      sum += v;
      hist[v]++;
    }
    const mean = sum / n;
    let varSum = 0;
    for (let i = 0; i < n; i++) {
      const d = gray[i] - mean;
      varSum += d * d;
    }
    const std = Math.sqrt(varSum / n);
    const rmsContrast = std / 255;

    let entropy = 0;
    for (let i = 0; i < 256; i++) {
      if (hist[i] > 0) {
        const p = hist[i] / n;
        entropy -= p * Math.log2(p);
      }
    }

    // Laplacian variance (sharpness), Sobel mean magnitude (edges), Immerkaer noise estimator
    let lapSum = 0;
    let lapSq = 0;
    let sobelSum = 0;
    let noiseSum = 0;
    let inner = 0;
    for (let y = 1; y < h - 1; y++) {
      const row = y * w;
      const up = (y - 1) * w;
      const dn = (y + 1) * w;
      for (let x = 1; x < w - 1; x++) {
        const c = gray[row + x];
        const lap = gray[up + x] + gray[dn + x] + gray[row + x - 1] + gray[row + x + 1] - 4 * c;
        lapSum += lap;
        lapSq += lap * lap;

        const gx =
          -gray[up + x - 1] + gray[up + x + 1] -
          2 * gray[row + x - 1] + 2 * gray[row + x + 1] -
          gray[dn + x - 1] + gray[dn + x + 1];
        const gy =
          -gray[up + x - 1] - 2 * gray[up + x] - gray[up + x + 1] +
          gray[dn + x - 1] + 2 * gray[dn + x] + gray[dn + x + 1];
        sobelSum += Math.sqrt(gx * gx + gy * gy);

        // Immerkaer 3x3 noise estimation kernel
        const imm =
          gray[up + x - 1] - 2 * gray[up + x] + gray[up + x + 1] -
          2 * gray[row + x - 1] + 4 * c - 2 * gray[row + x + 1] +
          gray[dn + x - 1] - 2 * gray[dn + x] + gray[dn + x + 1];
        noiseSum += Math.abs(imm);
        inner++;
      }
    }
    const lapMean = lapSum / inner;
    const laplacianSharpness = lapSq / inner - lapMean * lapMean;
    const sobelEdgeStrength = sobelSum / inner;
    const noiseEstimate = (noiseSum * Math.sqrt(Math.PI / 2)) / (6 * inner);

    return {
      mean,
      std,
      rmsContrast,
      entropy,
      laplacianSharpness,
      sobelEdgeStrength,
      noiseEstimate,
    };
  }

  // ==================== MORPHOLOGY & CONNECTED COMPONENTS ====================
  function boxBlurFloat(src, w, h, radius) {
    // Separable fast box blur approximation to Gaussian smoothing
    const tmp = new Float32Array(w * h);
    const out = new Float32Array(w * h);
    const size = radius * 2 + 1;
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let acc = 0;
      for (let x = -radius; x <= radius; x++) {
        acc += src[row + Math.max(0, Math.min(w - 1, x))];
      }
      for (let x = 0; x < w; x++) {
        tmp[row + x] = acc / size;
        const xAdd = Math.min(w - 1, x + radius + 1);
        const xSub = Math.max(0, x - radius);
        acc += src[row + xAdd] - src[row + xSub];
      }
    }
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let y = -radius; y <= radius; y++) {
        acc += tmp[Math.max(0, Math.min(h - 1, y)) * w + x];
      }
      for (let y = 0; y < h; y++) {
        out[y * w + x] = acc / size;
        const yAdd = Math.min(h - 1, y + radius + 1);
        const ySub = Math.max(0, y - radius);
        acc += tmp[yAdd * w + x] - tmp[ySub * w + x];
      }
    }
    return out;
  }

  function gaussianBlur1D(arr, radius) {
    const out = new Float32Array(arr.length);
    const win = radius * 2 + 1;
    for (let i = 0; i < arr.length; i++) {
      let s = 0;
      let c = 0;
      for (let k = -radius; k <= radius; k++) {
        const j = i + k;
        if (j >= 0 && j < arr.length) {
          s += arr[j];
          c++;
        }
      }
      out[i] = c ? s / c : 0;
    }
    return out;
  }

  function morphOp1D(mask, w, h, r, horizontal, isDilate) {
    // O(w*h) exact separable 1D box erosion/dilation using running prefix sums
    const out = new Uint8Array(w * h);
    if (r <= 0) {
      out.set(mask);
      return out;
    }
    if (horizontal) {
      const pref = new Int32Array(w + 1);
      for (let y = 0; y < h; y++) {
        const row = y * w;
        pref[0] = 0;
        for (let x = 0; x < w; x++) pref[x + 1] = pref[x] + (mask[row + x] ? 1 : 0);
        for (let x = 0; x < w; x++) {
          const x0 = Math.max(0, x - r);
          const x1 = Math.min(w - 1, x + r);
          const ones = pref[x1 + 1] - pref[x0];
          const len = x1 - x0 + 1;
          out[row + x] = isDilate ? (ones > 0 ? 1 : 0) : (ones === len ? 1 : 0);
        }
      }
    } else {
      const pref = new Int32Array(h + 1);
      for (let x = 0; x < w; x++) {
        pref[0] = 0;
        for (let y = 0; y < h; y++) pref[y + 1] = pref[y] + (mask[y * w + x] ? 1 : 0);
        for (let y = 0; y < h; y++) {
          const y0 = Math.max(0, y - r);
          const y1 = Math.min(h - 1, y + r);
          const ones = pref[y1 + 1] - pref[y0];
          const len = y1 - y0 + 1;
          out[y * w + x] = isDilate ? (ones > 0 ? 1 : 0) : (ones === len ? 1 : 0);
        }
      }
    }
    return out;
  }

  function morphOp(mask, w, h, rx, ry, isDilate) {
    // Exact separable rectangular erosion/dilation in O(w*h) time
    const tmp = morphOp1D(mask, w, h, rx, true, isDilate);
    return morphOp1D(tmp, w, h, ry, false, isDilate);
  }

  function fillHoles(mask, w, h) {
    // Flood-fill background from image border; anything unreached is an interior hole
    const visited = new Uint8Array(w * h);
    const stack = [];
    for (let x = 0; x < w; x++) {
      if (!mask[x]) { visited[x] = 1; stack.push(x); }
      const b = (h - 1) * w + x;
      if (!mask[b]) { visited[b] = 1; stack.push(b); }
    }
    for (let y = 0; y < h; y++) {
      const l = y * w;
      if (!mask[l] && !visited[l]) { visited[l] = 1; stack.push(l); }
      const r = y * w + (w - 1);
      if (!mask[r] && !visited[r]) { visited[r] = 1; stack.push(r); }
    }
    while (stack.length) {
      const idx = stack.pop();
      const x = idx % w;
      const y = (idx - x) / w;
      const nbrs = [];
      if (x > 0) nbrs.push(idx - 1);
      if (x < w - 1) nbrs.push(idx + 1);
      if (y > 0) nbrs.push(idx - w);
      if (y < h - 1) nbrs.push(idx + w);
      for (let i = 0; i < nbrs.length; i++) {
        const ni = nbrs[i];
        if (!mask[ni] && !visited[ni]) {
          visited[ni] = 1;
          stack.push(ni);
        }
      }
    }
    const out = new Uint8Array(mask);
    for (let i = 0; i < w * h; i++) {
      if (!visited[i]) out[i] = 1;
    }
    return out;
  }

  function labelComponents(mask, w, h) {
    const labels = new Int32Array(w * h);
    const comps = [];
    let cur = 0;
    const stack = [];
    for (let i = 0; i < w * h; i++) {
      if (mask[i] && labels[i] === 0) {
        cur++;
        let area = 0;
        let minX = w, maxX = 0, minY = h, maxY = 0, sumY = 0, sumX = 0;
        labels[i] = cur;
        stack.push(i);
        while (stack.length) {
          const idx = stack.pop();
          const x = idx % w;
          const y = (idx - x) / w;
          area++;
          sumX += x;
          sumY += y;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
          if (x > 0 && mask[idx - 1] && !labels[idx - 1]) { labels[idx - 1] = cur; stack.push(idx - 1); }
          if (x < w - 1 && mask[idx + 1] && !labels[idx + 1]) { labels[idx + 1] = cur; stack.push(idx + 1); }
          if (y > 0 && mask[idx - w] && !labels[idx - w]) { labels[idx - w] = cur; stack.push(idx - w); }
          if (y < h - 1 && mask[idx + w] && !labels[idx + w]) { labels[idx + w] = cur; stack.push(idx + w); }
        }
        comps.push({
          id: cur,
          area,
          minX, maxX, minY, maxY,
          cx: sumX / area,
          cy: sumY / area,
          bw: maxX - minX + 1,
          bh: maxY - minY + 1,
        });
      }
    }
    return { labels, comps };
  }

  function percentile(values, p) {
    if (!values.length) return 0;
    const sorted = Float32Array.from(values).sort();
    const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((p / 100) * sorted.length)));
    return sorted[idx];
  }

  // Fit degree-2/3 polynomial using Gaussian elimination for smooth CSF canal tracking
  function fitPolynomial(xs, ys, deg = 2) {
    const m = deg + 1;
    const A = Array.from({ length: m }, () => new Float64Array(m + 1));
    for (let i = 0; i < xs.length; i++) {
      const x = xs[i];
      const y = ys[i];
      for (let r = 0; r < m; r++) {
        for (let c = 0; c < m; c++) {
          A[r][c] += Math.pow(x, r + c);
        }
        A[r][m] += Math.pow(x, r) * y;
      }
    }
    // Solve A * coeff = b
    for (let col = 0; col < m; col++) {
      let pivot = col;
      for (let row = col + 1; row < m; row++) {
        if (Math.abs(A[row][col]) > Math.abs(A[pivot][col])) pivot = row;
      }
      if (pivot !== col) [A[col], A[pivot]] = [A[pivot], A[col]];
      const div = A[col][col] || 1e-9;
      for (let j = col; j <= m; j++) A[col][j] /= div;
      for (let row = 0; row < m; row++) {
        if (row === col) continue;
        const factor = A[row][col];
        for (let j = col; j <= m; j++) A[row][j] -= factor * A[col][j];
      }
    }
    return A.map((row) => row[m]);
  }

  function evalPoly(coeff, x) {
    let val = 0;
    for (let i = 0; i < coeff.length; i++) val += coeff[i] * Math.pow(x, i);
    return val;
  }

  // ==================== SPINE HEURISTIC (PORT OF pipeline/spine_seg.py) ====================
  function segmentSpineHeuristic(gray, w, h, threshold, minCompPx) {
    const f = Float32Array.from(gray);
    const smooth = boxBlurFloat(f, w, h, 2);

    const xLo = Math.floor(w * 0.35);
    const xHi = Math.floor(w * 0.72);
    const yLo = Math.floor(h * 0.08);
    const yHi = Math.floor(h * 0.85);

    const roiVals = [];
    for (let y = yLo; y < yHi; y++) {
      for (let x = xLo; x < xHi; x++) roiVals.push(smooth[y * w + x]);
    }
    const brightGate = percentile(roiVals, 85 - (threshold - 0.5) * 20);

    const validY = [];
    const validX = [];
    for (let y = yLo; y < yHi; y++) {
      let bestX = xLo;
      let bestV = -1;
      for (let x = xLo; x < xHi; x++) {
        const v = smooth[y * w + x];
        if (v > bestV) {
          bestV = v;
          bestX = x;
        }
      }
      if (bestV > brightGate) {
        validY.push(y / h);
        validX.push(bestX);
      }
    }

    if (validY.length < h * 0.22) {
      return {
        wt: new Uint8Array(w * h),
        tc: new Uint8Array(w * h),
        et: new Uint8Array(w * h),
        removedComps: 0,
      };
    }

    const coeff = fitPolynomial(validY, validX, 3);
    const bodyW = Math.round(w * 0.145);
    const gap = Math.round(w * 0.018);
    const colMask = new Uint8Array(w * h);
    const stripVals = [];
    const rowMean = new Float32Array(h);
    const gyRow = new Float32Array(h);

    for (let y = Math.floor(h * 0.06); y < Math.floor(h * 0.90); y++) {
      const cx = Math.round(evalPoly(coeff, y / h));
      const x1 = Math.max(0, Math.min(w, cx - gap));
      const x0 = Math.max(0, Math.min(w, x1 - bodyW));
      let rSum = 0;
      let gSum = 0;
      let cnt = 0;
      for (let x = x0; x < x1; x++) {
        colMask[y * w + x] = 1;
        stripVals.push(smooth[y * w + x]);
        rSum += smooth[y * w + x];
        if (y > 0 && y < h - 1) {
          gSum += Math.abs(smooth[(y + 1) * w + x] - smooth[(y - 1) * w + x]);
        }
        cnt++;
      }
      if (cnt > 0) {
        rowMean[y] = rSum / cnt;
        gyRow[y] = gSum / cnt;
      }
    }

    if (stripVals.length < 100) {
      return {
        wt: new Uint8Array(w * h),
        tc: new Uint8Array(w * h),
        et: new Uint8Array(w * h),
        removedComps: 0,
      };
    }

    const smoothRow = gaussianBlur1D(rowMean, 2);
    const localBase = gaussianBlur1D(smoothRow, Math.max(10, Math.floor(h / 24)));
    const discPeakThresh = 6.5 + (threshold - 0.5) * 8;
    const gySmooth = gaussianBlur1D(gyRow, 1);
    const gyActive = [];
    for (let y = Math.floor(h * 0.08); y < Math.floor(h * 0.85); y++) gyActive.push(gySmooth[y]);
    const endplateThresh = percentile(gyActive, 78);
    const lowFloor = percentile(stripVals, 15);

    const vBand = new Uint8Array(w * h);
    for (let y = Math.floor(h * 0.06); y < Math.floor(h * 0.90); y++) {
      const isCut = (smoothRow[y] - localBase[y] > discPeakThresh) || (gySmooth[y] > endplateThresh);
      if (isCut) continue;
      const row = y * w;
      for (let x = 0; x < w; x++) {
        if (colMask[row + x] && smooth[row + x] > lowFloor) {
          vBand[row + x] = 1;
        }
      }
    }

    // Morphological open then close to carve clean lumbar blocks
    let m = morphOp(vBand, w, h, 2, 2, false);
    m = morphOp(m, w, h, 2, 2, true);
    m = morphOp(m, w, h, 3, 3, true);
    m = morphOp(m, w, h, 3, 3, false);

    const { labels, comps } = labelComponents(m, w, h);
    const minArea = Math.max(minCompPx, Math.floor(w * h * 0.004));
    const maxArea = Math.floor(w * h * 0.048);
    const kept = [];
    let removed = 0;
    for (const c of comps) {
      const aspect = c.bw / Math.max(1, c.bh);
      if (c.area >= minArea && c.area <= maxArea && aspect >= 0.55 && aspect <= 2.6) {
        kept.push(c);
      } else {
        removed++;
      }
    }
    kept.sort((a, b) => a.cy - b.cy);
    const keepIds = new Set(kept.slice(0, 6).map((c) => c.id));
    if (kept.length > 6) removed += kept.length - 6;

    let finalMask = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) {
      if (keepIds.has(labels[i])) finalMask[i] = 1;
    }
    finalMask = fillHoles(finalMask, w, h);

    // For Spine mode, TC/ET stay empty; WT stores the vertebral mask
    return {
      wt: finalMask,
      tc: new Uint8Array(w * h),
      et: new Uint8Array(w * h),
      removedComps: removed,
    };
  }

  // ==================== BRAIN LESION HEURISTIC (DEMO ONLY) ====================
  function segmentBrainHeuristic(gray, w, h, threshold, minCompPx) {
    const f = Float32Array.from(gray);
    const smooth = boxBlurFloat(f, w, h, 2);

    // 1. Build foreground head/brain mask & take largest connected component
    const rawFg = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) {
      if (smooth[i] > 18) rawFg[i] = 1;
    }
    let fg = morphOp(rawFg, w, h, 2, 2, false);
    fg = morphOp(fg, w, h, 2, 2, true);
    fg = fillHoles(fg, w, h);

    const fgLab = labelComponents(fg, w, h);
    if (!fgLab.comps.length) {
      return {
        wt: new Uint8Array(w * h),
        tc: new Uint8Array(w * h),
        et: new Uint8Array(w * h),
        removedComps: 0,
      };
    }
    fgLab.comps.sort((a, b) => b.area - a.area);
    const mainId = fgLab.comps[0].id;
    const headMask = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) if (fgLab.labels[i] === mainId) headMask[i] = 1;

    // 2. Erode inward to suppress bright outer skull/scalp ring on non-skull-stripped photos
    const erodeR = Math.max(4, Math.round(Math.min(w, h) * 0.045));
    const interior = morphOp(headMask, w, h, erodeR, erodeR, false);
    const brainVals = [];
    for (let i = 0; i < w * h; i++) if (interior[i]) brainVals.push(smooth[i]);
    if (brainVals.length < 200) {
      return {
        wt: new Uint8Array(w * h),
        tc: new Uint8Array(w * h),
        et: new Uint8Array(w * h),
        removedComps: 0,
      };
    }

    const med = percentile(brainVals, 50);
    const p75 = percentile(brainVals, 75);
    const p25 = percentile(brainVals, 25);
    const iqrStd = Math.max(8, (p75 - p25) / 1.349);

    // Find brain centroid X for symmetry comparison (prevents false positives on healthy symmetric brains)
    const cx = Math.round(fgLab.comps[0].cx);

    // Combine robust z-score with contralateral asymmetry score
    const zThresh = 1.15 + threshold * 1.9; // at 0.50 -> 2.10 sigma above median
    const cand = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const idx = row + x;
        if (!interior[idx]) continue;
        const val = smooth[idx];
        const mirrorX = Math.max(0, Math.min(w - 1, 2 * cx - x));
        const contra = smooth[row + mirrorX];
        const z = (val - med) / iqrStd;
        const asym = (val - contra) / iqrStd;
        if (z > zThresh && asym > 0.65) {
          cand[idx] = 1;
        }
      }
    }

    // Smooth candidate mask cleanly
    let clean = morphOp(cand, w, h, 2, 2, false);
    clean = morphOp(clean, w, h, 3, 3, true);
    clean = morphOp(clean, w, h, 2, 2, false);
    clean = fillHoles(clean, w, h);

    // Filter small disconnected noise components
    const { labels, comps } = labelComponents(clean, w, h);
    let removed = 0;
    const keepIds = new Set();
    for (const c of comps) {
      if (c.area >= minCompPx) keepIds.add(c.id);
      else removed++;
    }

    const wt = new Uint8Array(w * h);
    const wtVals = [];
    for (let i = 0; i < w * h; i++) {
      if (keepIds.has(labels[i])) {
        wt[i] = 1;
        wtVals.push(smooth[i]);
      }
    }

    // Derive strictly nested TC ⊆ WT and ET ⊆ TC heuristic subregions
    const tc = new Uint8Array(w * h);
    const et = new Uint8Array(w * h);
    if (wtVals.length > 0) {
      const wtEroded = morphOp(wt, w, h, 2, 2, false);
      const tcFloor = percentile(wtVals, 48);
      const etFloor = percentile(wtVals, 76);
      for (let i = 0; i < w * h; i++) {
        if (wt[i] && (wtEroded[i] || smooth[i] >= tcFloor)) tc[i] = 1;
        if (tc[i] && smooth[i] >= etFloor) et[i] = 1;
      }
    }

    return { wt, tc, et, removedComps: removed };
  }

  // ==================== REGION STATS ====================
  function computeRegionStats(mask, w, h) {
    const { comps } = labelComponents(mask, w, h);
    let area = 0;
    let minX = w, maxX = 0, minY = h, maxY = 0;
    for (const c of comps) {
      area += c.area;
      if (c.minX < minX) minX = c.minX;
      if (c.maxX > maxX) maxX = c.maxX;
      if (c.minY < minY) minY = c.minY;
      if (c.maxY > maxY) maxY = c.maxY;
    }
    return {
      area,
      pct: (area / (w * h)) * 100,
      components: comps.length,
      bbox: area > 0 ? `[${minX}, ${minY}] → [${maxX}, ${maxY}]` : "—",
    };
  }

  // ==================== PRE-CHECKS (INLINE COMPACT STRIP) ====================
  function runInlinePreChecks(gray, w, h, metrics, anatomy) {
    const checks = [];
    const nonZero = gray.reduce((a, v) => a + (v > 10 ? 1 : 0), 0);
    const nzRatio = nonZero / (w * h);
    if (nzRatio < 0.04) {
      checks.push({ id: "EMPTY", status: "FAIL", text: "Near-empty or blank image" });
    } else {
      checks.push({ id: "SIGNAL", status: "PASS", text: `Foreground ${(nzRatio * 100).toFixed(0)}%` });
    }

    if (metrics.std < 12) {
      checks.push({ id: "CONTRAST", status: "WARN", text: "Low dynamic range" });
    } else {
      checks.push({ id: "CONTRAST", status: "PASS", text: `Std ${metrics.std.toFixed(1)}` });
    }

    if (metrics.noiseEstimate > 8.5) {
      checks.push({ id: "NOISE", status: "WARN", text: `Elevated noise (${metrics.noiseEstimate.toFixed(1)})` });
    } else {
      checks.push({ id: "NOISE", status: "PASS", text: `Noise ${metrics.noiseEstimate.toFixed(2)}` });
    }

    checks.push({
      id: "MODE",
      status: "PASS",
      text: anatomy === "spine" ? "Auto: Spine (STIR)" : "Auto: Brain (FLAIR)",
    });

    checks.push({
      id: "CAL",
      status: "WARN",
      text: "2D px only (no NIfTI mm spacing)",
    });

    return checks;
  }

  // ==================== FULL PIPELINE RUNNER ====================
  function runSegmentationOnCurrent() {
    if (!state.scan) return;
    const t0 = performance.now();
    const { gray, w, h, anatomy } = state.scan;
    const { threshold, minCompPx } = state.settings;
    const seg = anatomy === "spine"
      ? segmentSpineHeuristic(gray, w, h, threshold, minCompPx)
      : segmentBrainHeuristic(gray, w, h, threshold, minCompPx);
    const elapsedMs = performance.now() - t0;

    state.scan.seg = seg;
    state.scan.inferMs = elapsedMs;
    state.scan.stats = {
      wt: computeRegionStats(seg.wt, w, h),
      tc: computeRegionStats(seg.tc, w, h),
      et: computeRegionStats(seg.et, w, h),
      removedComps: seg.removedComps,
    };
    state.scan.timestamp = new Date().toISOString();
  }

  async function processInput(blob, filename, forcedAnatomy = null, isSample = false) {
    const errBox = document.getElementById("uploadErrorBox");
    errBox.classList.add("hidden");

    const low = filename.toLowerCase();
    if (low.endsWith(".nii") || low.endsWith(".nii.gz")) {
      errBox.textContent =
        "Volumetric 3D NIfTI (.nii / .nii.gz) requires the offline Python ONNX pipeline (pipeline/). " +
        "In Vercel browser mode, please upload a 2D PNG or JPEG slice, or click one of the demo cases below.";
      errBox.classList.remove("hidden");
      logAudit("upload_rejected_nifti_in_browser_mode", { filename });
      return;
    }

    if (!/\.(png|jpe?g)$/i.test(filename) && !blob.type.startsWith("image/")) {
      errBox.textContent = `Unsupported file type (${filename}). Please upload a .png or .jpg/.jpeg MRI image.`;
      errBox.classList.remove("hidden");
      logAudit("upload_rejected_invalid_type", { filename, mime: blob.type });
      return;
    }

    try {
      const arrayBuf = await blob.arrayBuffer();
      const sha256 = await computeSha256(arrayBuf);
      const img = await loadImageFromBlob(blob);
      const { gray, w, h, natW, natH } = extractGrayscale(img, MAX_PROC_DIM);
      const anatomy = forcedAnatomy || detectAnatomyFromName(filename);

      const { enhanced } = enhanceForDisplay(gray, w, h);
      const origMetrics = computeQualityMetrics(gray, w, h);
      const enhMetrics = computeQualityMetrics(enhanced, w, h);
      const preChecks = runInlinePreChecks(gray, w, h, origMetrics, anatomy);

      state.scan = {
        filename,
        isSample,
        sha256,
        fileSizeBytes: arrayBuf.byteLength,
        natW,
        natH,
        w,
        h,
        anatomy,
        gray,
        enhanced,
        origMetrics,
        enhMetrics,
        preChecks,
        seg: null,
        stats: null,
        inferMs: 0,
        timestamp: new Date().toISOString(),
      };

      // Reset default reviewer decisions for the new scan
      state.reviewer.decisions = anatomy === "spine"
        ? { "Vertebral Spine ROI": "Accept" }
        : { "Whole Tumor (WT)": "Accept", "Tumor Core (TC)": "Accept", "Enhancing Tumor (ET)": "Accept" };

      runSegmentationOnCurrent();

      document.getElementById("sidebarScanCount").textContent = "1 / 1";
      logAudit("scan_processed", {
        sha256,
        anatomy,
        is_sample: isSample,
        dimensions_px: `${w}x${h}`,
        threshold: state.settings.threshold,
        roi_pixels: state.scan.stats.wt.area,
        precheck_fail: preChecks.some((c) => c.status === "FAIL"),
        compute_ms: Number(state.scan.inferMs.toFixed(1)),
      });

      renderAllScanViews();
    } catch (err) {
      errBox.textContent = `Processing error (fail-safe halt): ${err.message}`;
      errBox.classList.remove("hidden");
      logAudit("processing_error", { message: err.message });
    }
  }

  // ==================== CANVAS RENDERERS ====================
  function render3PanelSnapshot(canvas) {
    if (!canvas || !state.scan) return;
    const { gray, w, h, seg, stats, anatomy, filename, isSample } = state.scan;
    const { opacity, overlayStyle, showWT, showTC, showET } = state.settings;

    const panelW = w;
    const panelH = h;
    const gap = 14;
    const padX = 18;
    const headerH = 74;
    const padBottom = 18;

    const totalW = padX * 2 + panelW * 3 + gap * 2;
    const totalH = headerH + panelH + padBottom;
    canvas.width = totalW;
    canvas.height = totalH;

    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#0F172A";
    ctx.fillRect(0, 0, totalW, totalH);

    const mod = anatomy === "spine" ? "STIR" : "FLAIR";
    const kind = anatomy === "spine" ? "Spine MRI Segmentation" : "Brain MRI Segmentation";
    const tag = isSample ? "DUMMY, FOR TESTING ONLY" : "DEMO HEURISTIC";
    const caseName = filename.replace(/\.[^.]+$/, "").replace(/^demo_/, "");

    ctx.textAlign = "center";
    ctx.fillStyle = "#60A5FA";
    ctx.font = "bold 17px Inter, Segoe UI, sans-serif";
    ctx.fillText(`${kind} — ${caseName} [${mod}]  |  ${tag}`, totalW / 2, 26);

    const titles = [
      { top: `${mod} Original MRI`, sub: "Raw 2D Slice", color: "#E2E8F0" },
      {
        top: overlayStyle === "brats" && anatomy === "brain"
          ? `${mod} + Multi-Region Overlay`
          : `${mod} + Red ${anatomy === "spine" ? "Spine" : "ROI"} Overlay`,
        sub: "(AI suggestion, pending clinician review)",
        color: "#93C5FD",
      },
      {
        top: `Segmented ${anatomy === "spine" ? "Spine" : "ROI"} Mask`,
        sub: `(Pixels: ${stats.wt.area.toLocaleString()} · ${stats.wt.pct.toFixed(2)}%)`,
        color: "#86EFAC",
      },
    ];

    // Prepare ImageData for the 3 panels
    const imgOrig = ctx.createImageData(w, h);
    const imgOver = ctx.createImageData(w, h);
    const imgMask = ctx.createImageData(w, h);

    for (let i = 0; i < w * h; i++) {
      const p = i * 4;
      const g = gray[i];

      imgOrig.data[p] = g;
      imgOrig.data[p + 1] = g;
      imgOrig.data[p + 2] = g;
      imgOrig.data[p + 3] = 255;

      let r = g, gg = g, b = g;
      if (overlayStyle === "brats" && anatomy === "brain") {
        if (showWT && seg.wt[i]) {
          r = r * (1 - opacity) + 250 * opacity;
          gg = gg * (1 - opacity) + 204 * opacity;
          b = b * (1 - opacity) + 21 * opacity;
        }
        if (showTC && seg.tc[i]) {
          r = r * (1 - opacity) + 239 * opacity;
          gg = gg * (1 - opacity) + 68 * opacity;
          b = b * (1 - opacity) + 68 * opacity;
        }
        if (showET && seg.et[i]) {
          r = r * (1 - opacity) + 59 * opacity;
          gg = gg * (1 - opacity) + 130 * opacity;
          b = b * (1 - opacity) + 246 * opacity;
        }
      } else if (seg.wt[i]) {
        r = g * (1 - opacity) + 220 * opacity;
        gg = g * (1 - opacity) + 38 * opacity;
        b = g * (1 - opacity) + 38 * opacity;
      }

      imgOver.data[p] = Math.round(r);
      imgOver.data[p + 1] = Math.round(gg);
      imgOver.data[p + 2] = Math.round(b);
      imgOver.data[p + 3] = 255;

      const mv = seg.wt[i] ? 255 : 0;
      imgMask.data[p] = mv;
      imgMask.data[p + 1] = mv;
      imgMask.data[p + 2] = mv;
      imgMask.data[p + 3] = 255;
    }

    const panels = [imgOrig, imgOver, imgMask];
    panels.forEach((imgData, idx) => {
      const px = padX + idx * (panelW + gap);
      ctx.fillStyle = titles[idx].color;
      ctx.font = "bold 13px Inter, Segoe UI, sans-serif";
      ctx.fillText(titles[idx].top, px + panelW / 2, 48);
      ctx.font = "12px Inter, Segoe UI, sans-serif";
      ctx.fillText(titles[idx].sub, px + panelW / 2, 65);
      ctx.putImageData(imgData, px, headerH);
      ctx.strokeStyle = "#334155";
      ctx.lineWidth = 1;
      ctx.strokeRect(px, headerH, panelW, panelH);
    });
  }

  function renderEnhanceComparison(canvas) {
    if (!canvas || !state.scan) return;
    const { gray, enhanced, w, h, origMetrics, enhMetrics, anatomy } = state.scan;
    const gap = 18;
    const padX = 20;
    const headerH = 74;
    const padBottom = 18;
    const totalW = padX * 2 + w * 2 + gap;
    const totalH = headerH + h + padBottom;
    canvas.width = totalW;
    canvas.height = totalH;

    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#0F172A";
    ctx.fillRect(0, 0, totalW, totalH);

    const mod = anatomy === "spine" ? "STIR" : "FLAIR";
    ctx.textAlign = "center";
    ctx.fillStyle = "#5EEAD4";
    ctx.font = "bold 16px Inter, Segoe UI, sans-serif";
    ctx.fillText(`Image Quality Improvement & Noise Reduction [${mod}] — DISPLAY ONLY`, totalW / 2, 26);

    const makeImg = (arr) => {
      const d = ctx.createImageData(w, h);
      for (let i = 0; i < w * h; i++) {
        const p = i * 4;
        d.data[p] = arr[i];
        d.data[p + 1] = arr[i];
        d.data[p + 2] = arr[i];
        d.data[p + 3] = 255;
      }
      return d;
    };

    const specs = [
      {
        title: "BEFORE · Raw Acquisition",
        sub: `Noise ${origMetrics.noiseEstimate.toFixed(2)}  |  RMS ${(origMetrics.rmsContrast * 100).toFixed(1)}%  |  Sharp ${origMetrics.laplacianSharpness.toFixed(0)}`,
        color: "#FCA5A5",
        img: makeImg(gray),
      },
      {
        title: "AFTER · Denoise + CLAHE",
        sub: `Noise ${enhMetrics.noiseEstimate.toFixed(2)}  |  RMS ${(enhMetrics.rmsContrast * 100).toFixed(1)}%  |  Sharp ${enhMetrics.laplacianSharpness.toFixed(0)}`,
        color: "#86EFAC",
        img: makeImg(enhanced),
      },
    ];

    specs.forEach((sp, i) => {
      const px = padX + i * (w + gap);
      ctx.fillStyle = sp.color;
      ctx.font = "bold 13px Inter, Segoe UI, sans-serif";
      ctx.fillText(sp.title, px + w / 2, 48);
      ctx.fillStyle = "#CBD5E1";
      ctx.font = "12px JetBrains Mono, monospace";
      ctx.fillText(sp.sub, px + w / 2, 65);
      ctx.putImageData(sp.img, px, headerH);
      ctx.strokeStyle = "#334155";
      ctx.strokeRect(px, headerH, w, h);
    });
  }

  function renderWipeCanvas() {
    const canvas = document.getElementById("wipeCanvas");
    if (!canvas || !state.scan) return;
    const { gray, enhanced, w, h } = state.scan;
    const pct = Number(document.getElementById("wipeSlider").value) / 100;
    const splitX = Math.round(w * pct);

    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(w, h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        const p = i * 4;
        const v = x < splitX ? gray[i] : enhanced[i];
        img.data[p] = v;
        img.data[p + 1] = v;
        img.data[p + 2] = v;
        img.data[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);

    // Split divider line
    ctx.strokeStyle = "#2DD4BF";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(splitX, 0);
    ctx.lineTo(splitX, h);
    ctx.stroke();

    ctx.font = "bold 11px Inter, sans-serif";
    ctx.fillStyle = "rgba(15,23,42,0.8)";
    ctx.fillRect(8, 8, 68, 20);
    ctx.fillRect(w - 110, 8, 102, 20);
    ctx.fillStyle = "#FCA5A5";
    ctx.fillText("BEFORE", 18, 22);
    ctx.fillStyle = "#86EFAC";
    ctx.fillText("AFTER CLAHE", w - 101, 22);
  }

  function renderMetricsBarChart() {
    const canvas = document.getElementById("metricsChartCanvas");
    if (!canvas || !state.scan) return;
    const o = state.scan.origMetrics;
    const e = state.scan.enhMetrics;
    const rows = [
      { label: "Mean", o: o.mean, e: e.mean },
      { label: "Std Dev", o: o.std, e: e.std },
      { label: "RMS ×100", o: o.rmsContrast * 100, e: e.rmsContrast * 100 },
      { label: "Entropy", o: o.entropy, e: e.entropy },
      { label: "Sharpness", o: o.laplacianSharpness, e: e.laplacianSharpness },
      { label: "Sobel Edge", o: o.sobelEdgeStrength, e: e.sobelEdgeStrength },
      { label: "Noise Est.", o: o.noiseEstimate, e: e.noiseEstimate },
    ];

    const W = 760;
    const H = 240;
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#FFFFFF";
    ctx.fillRect(0, 0, W, H);

    const padL = 42, padR = 20, padT = 36, padB = 42;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const groupW = plotW / rows.length;
    const barW = Math.min(26, groupW * 0.34);

    // Legend
    ctx.font = "bold 12px Inter, sans-serif";
    ctx.fillStyle = "#64748B";
    ctx.fillRect(padL, 12, 12, 12);
    ctx.fillStyle = "#0F172A";
    ctx.fillText("Original (Raw)", padL + 18, 22);
    ctx.fillStyle = "#0D9488";
    ctx.fillRect(padL + 135, 12, 12, 12);
    ctx.fillStyle = "#0F172A";
    ctx.fillText("Enhanced (Denoise + CLAHE)", padL + 153, 22);

    ctx.strokeStyle = "#CBD5E1";
    ctx.beginPath();
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(W - padR, padT + plotH);
    ctx.stroke();

    rows.forEach((r, idx) => {
      const mx = Math.max(r.o, r.e, 1e-6);
      const ho = (r.o / mx) * (plotH - 18);
      const he = (r.e / mx) * (plotH - 18);
      const gx = padL + idx * groupW + groupW / 2;

      ctx.fillStyle = "#94A3B8";
      ctx.fillRect(gx - barW - 2, padT + plotH - ho, barW, ho);
      ctx.fillStyle = "#0D9488";
      ctx.fillRect(gx + 2, padT + plotH - he, barW, he);

      ctx.fillStyle = "#334155";
      ctx.font = "bold 10px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(r.label, gx, padT + plotH + 16);

      ctx.font = "9px JetBrains Mono, monospace";
      ctx.fillStyle = "#475569";
      const pct = r.o > 0.001 ? ((r.e - r.o) / r.o) * 100 : 0;
      ctx.fillText(`${pct >= 0 ? "+" : ""}${pct.toFixed(0)}%`, gx, padT + plotH + 30);
    });
  }

  // ==================== INTERACTIVE 3D RELIEF PROJECTION ====================
  function draw3DScene(canvas, opts) {
    if (!canvas || !state.scan) return;
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(320, Math.round(rect.width || 760));
    const cssH = Math.max(300, Math.round(rect.height || 460));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
      canvas.width = cssW * dpr;
      canvas.height = cssH * dpr;
    }

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0B1120";
    ctx.fillRect(0, 0, cssW, cssH);

    const { gray, seg, w, h, anatomy } = state.scan;
    const { yaw, pitch, zoom } = state.view3d;
    const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
    const cosP = Math.cos(pitch), sinP = Math.sin(pitch);

    const scale = Math.min(cssW, cssH) * 0.42 * zoom;
    const project = (x, y, z) => {
      const x1 = x * cosY - z * sinY;
      const z1 = x * sinY + z * cosY;
      const y1 = y * cosP - z1 * sinP;
      const z2 = y * sinP + z1 * cosP;
      const persp = 3.2 / (3.2 + z2 + 1.1);
      return {
        sx: cssW / 2 + x1 * scale * persp,
        sy: cssH / 2 + y1 * scale * persp,
        depth: z2,
      };
    };

    // Optional reference grid
    if (opts.wireframe) {
      ctx.strokeStyle = "rgba(100,116,139,0.22)";
      ctx.lineWidth = 1;
      for (let g = -1; g <= 1; g += 0.5) {
        const a = project(-1, 0.25, g);
        const b = project(1, 0.25, g);
        ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
        const c = project(g, 0.25, -1);
        const d = project(g, 0.25, 1);
        ctx.beginPath(); ctx.moveTo(c.sx, c.sy); ctx.lineTo(d.sx, d.sy); ctx.stroke();
      }
    }

    // Subsample image into 3D point cloud relief with volumetric thickness
    const step = Math.max(4, Math.round(Math.max(w, h) / 68));
    const points = [];
    for (let py = 0; py < h; py += step) {
      for (let px = 0; px < w; px += step) {
        const idx = py * w + px;
        const val = gray[idx];
        const isWT = seg.wt[idx] === 1;
        const isTC = seg.tc[idx] === 1;
        if (val < 20 && !isWT) continue;

        const nx = (px / w - 0.5) * 1.85;
        const nz = (py / h - 0.5) * 1.85;
        const heightBase = (val / 255) * 0.42;

        if (opts.showAnatomy && !isWT) {
          const p = project(nx, -heightBase + 0.14, nz);
          const lum = Math.min(245, Math.max(45, Math.round(val * 1.05)));
          points.push({ ...p, r: 2.0, color: `rgba(${lum},${lum + 6},${Math.min(255, lum + 18)},0.68)` });
          // Subtle underside thickness for 3D solidity
          if (val > 55) {
            const pBot = project(nx, 0.18 + heightBase * 0.22, nz);
            points.push({ ...pBot, r: 1.4, color: `rgba(${Math.round(lum * 0.45)},${Math.round(lum * 0.5)},${Math.round(lum * 0.65)},0.35)` });
          }
        }

        if (opts.showROI && isWT && !(opts.showCore && isTC)) {
          const col = anatomy === "spine" ? "rgba(239,68,68,0.92)" : "rgba(250,204,21,0.90)";
          const pTop = project(nx, -heightBase - 0.12, nz);
          const pMid = project(nx, -heightBase + 0.02, nz);
          points.push({ ...pTop, r: 3.1, color: col });
          points.push({ ...pMid, r: 2.8, color: col });
        }

        if (opts.showCore && isTC) {
          const col = seg.et[idx] ? "rgba(59,130,246,0.96)" : "rgba(239,68,68,0.96)";
          const pTop = project(nx, -heightBase - 0.20, nz);
          points.push({ ...pTop, r: 3.4, color: col });
        }
      }
    }

    // Painter's algorithm sort (back to front)
    points.sort((a, b) => b.depth - a.depth);
    for (let i = 0; i < points.length; i++) {
      const pt = points[i];
      ctx.fillStyle = pt.color;
      ctx.beginPath();
      ctx.arc(pt.sx, pt.sy, pt.r, 0, Math.PI * 2);
      ctx.fill();
    }

    // HUD Overlay
    ctx.fillStyle = "#E2E8F0";
    ctx.font = "bold 12px JetBrains Mono, monospace";
    const mod = anatomy === "spine" ? "SPINE · STIR" : "BRAIN · FLAIR";
    ctx.fillText(`${mod}  |  Yaw ${(yaw * 57.3).toFixed(0)}°  Pitch ${(pitch * 57.3).toFixed(0)}°  Zoom ${zoom.toFixed(2)}x`, 14, 24);
    ctx.fillStyle = "#94A3B8";
    ctx.font = "11px Inter, sans-serif";
    ctx.fillText("Illustrative 3D slice relief (Browser Demo) — AI suggestion, pending clinician review", 14, cssH - 12);
  }

  function bind3DInteraction(canvasId) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    canvas.addEventListener("pointerdown", (e) => {
      state.view3d.dragging = true;
      state.view3d.lastX = e.clientX;
      state.view3d.lastY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!state.view3d.dragging) return;
      const dx = e.clientX - state.view3d.lastX;
      const dy = e.clientY - state.view3d.lastY;
      state.view3d.lastX = e.clientX;
      state.view3d.lastY = e.clientY;
      state.view3d.yaw += dx * 0.008;
      state.view3d.pitch = Math.max(-1.25, Math.min(1.25, state.view3d.pitch + dy * 0.008));
    });
    canvas.addEventListener("pointerup", () => { state.view3d.dragging = false; });
    canvas.addEventListener("pointercancel", () => { state.view3d.dragging = false; });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 0.92 : 1.08;
      state.view3d.zoom = Math.max(0.55, Math.min(2.2, state.view3d.zoom * factor));
    }, { passive: false });
  }

  function startAnimationLoop() {
    const tick = () => {
      if (state.scan) {
        const onTab3D = state.activePage === "review" && state.activeTab === "tab-3d";
        const onFull3D = state.activePage === "viewer3d";
        if (onTab3D) {
          const auto = document.getElementById("tab3dAutoRotate").checked;
          if (auto && !state.view3d.dragging) state.view3d.yaw += 0.006;
          draw3DScene(document.getElementById("tab3dCanvas"), {
            showAnatomy: document.getElementById("tab3dShowAnatomy").checked,
            showROI: document.getElementById("tab3dShowROI").checked,
            showCore: document.getElementById("tab3dShowCore").checked,
            wireframe: true,
          });
        } else if (onFull3D) {
          const auto = document.getElementById("full3dAutoRotate").checked;
          if (auto && !state.view3d.dragging) state.view3d.yaw += 0.006;
          draw3DScene(document.getElementById("full3dCanvas"), {
            showAnatomy: document.getElementById("full3dShowAnatomy").checked,
            showROI: document.getElementById("full3dShowROI").checked,
            showCore: document.getElementById("full3dShowCore").checked,
            wireframe: document.getElementById("full3dWireframe").checked,
          });
        }
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  // ==================== UI RENDERERS ====================
  function buildCreamPillsHtml(scan) {
    const { anatomy, stats } = scan;
    const modText = anatomy === "spine"
      ? "STIR (Short Tau Inversion Recovery)"
      : "FLAIR (Fluid-Attenuated Inversion Recovery)";
    const roiText = anatomy === "spine"
      ? "Vertebral spine segmentation (heuristic)"
      : "Candidate hyperintense lesion / tumor ROI (heuristic)";
    const volText = `${stats.wt.area.toLocaleString()} px (${stats.wt.pct.toFixed(2)}% of slice)`;
    return `
      <div class="cream-pill"><strong>Modality:</strong> ${modText}</div>
      <div class="cream-pill"><strong>ROI:</strong> ${roiText}</div>
      <div class="cream-pill"><strong>Segmented area:</strong> ${volText}</div>
    `;
  }

  function buildDeltaCardsHtml(o, e) {
    const items = [
      { label: "Noise Estimate", old: o.noiseEstimate, nw: e.noiseEstimate, lowerBetter: true, digits: 2 },
      { label: "RMS Contrast", old: o.rmsContrast * 100, nw: e.rmsContrast * 100, lowerBetter: false, digits: 1, unit: "%" },
      { label: "Laplacian Sharp.", old: o.laplacianSharpness, nw: e.laplacianSharpness, lowerBetter: false, digits: 0 },
      { label: "Entropy (bits)", old: o.entropy, nw: e.entropy, lowerBetter: false, digits: 2 },
      { label: "Sobel Edges", old: o.sobelEdgeStrength, nw: e.sobelEdgeStrength, lowerBetter: false, digits: 1 },
    ];
    return items.map((it) => {
      const diff = it.nw - it.old;
      const pct = it.old > 0.0001 ? (diff / it.old) * 100 : 0;
      const good = it.lowerBetter ? diff <= 0 : diff >= 0;
      const unit = it.unit || "";
      return `
        <div class="delta-card">
          <div class="delta-label">${it.label}</div>
          <div class="delta-val">${it.nw.toFixed(it.digits)}${unit}</div>
          <span class="delta-badge ${good ? "delta-good" : "delta-neutral"}">
            ${diff >= 0 ? "+" : ""}${pct.toFixed(1)}% vs raw
          </span>
        </div>
      `;
    }).join("");
  }

  function buildStatusBarHtml(scan) {
    return `
      <span>Engine: <code>${ENGINE_LABEL}</code></span>
      <span>|</span>
      <span>Threshold: <code>${state.settings.threshold.toFixed(2)}</code></span>
      <span>|</span>
      <span>Compute: <code>${scan.inferMs.toFixed(1)} ms</code></span>
      <span>|</span>
      <span>UTC: <code>${scan.timestamp}</code></span>
      <span class="badge-chip chip-info">ℹ️ AI suggestion, pending clinician review</span>
    `;
  }

  function renderUploadResults() {
    const scan = state.scan;
    if (!scan) return;
    document.getElementById("uploadResultsContainer").classList.remove("hidden");

    const switchLabel = scan.anatomy === "spine" ? "Switch to Brain Mode" : "Switch to Spine Mode";
    document.getElementById("toggleAnatomyBtn").textContent = switchLabel;

    document.getElementById("uploadMetaStrip").innerHTML = `
      <span><strong>File:</strong> ${escapeHtml(scan.filename)}</span>
      <span>|</span>
      <span><strong>Size:</strong> ${(scan.fileSizeBytes / 1024).toFixed(1)} KB (${scan.natW}×${scan.natH} px → proc ${scan.w}×${scan.h})</span>
      <span>|</span>
      <span><strong>SHA-256:</strong> <code>${scan.sha256.slice(0, 16)}…${scan.sha256.slice(-8)}</code></span>
      ${scan.isSample ? '<span class="badge-chip chip-warn">DUMMY, FOR TESTING ONLY</span>' : ""}
    `;

    document.getElementById("precheckBar").innerHTML = scan.preChecks.map((c) => {
      const cls = c.status === "PASS" ? "check-pass" : c.status === "WARN" ? "check-warn" : "check-fail";
      const ico = c.status === "PASS" ? "✅" : c.status === "WARN" ? "⚠️" : "⛔";
      return `<span class="check-pill ${cls}">${ico} ${c.status} · ${c.id}: ${escapeHtml(c.text)}</span>`;
    }).join("");

    document.getElementById("uploadSnapshotHeading").textContent = scan.anatomy === "spine"
      ? `Segmentation Output — ${scan.filename.replace(/\.[^.]+$/, "")} (Spine, STIR)`
      : `Segmentation Output — ${scan.filename.replace(/\.[^.]+$/, "")} (Brain, FLAIR)`;

    render3PanelSnapshot(document.getElementById("uploadSnapshotCanvas"));
    document.getElementById("uploadSummaryPills").innerHTML = buildCreamPillsHtml(scan);

    renderEnhanceComparison(document.getElementById("uploadEnhanceCanvas"));
    document.getElementById("uploadMetricDeltas").innerHTML = buildDeltaCardsHtml(scan.origMetrics, scan.enhMetrics);
  }

  function renderReviewPage() {
    const scan = state.scan;
    document.getElementById("reviewEmptyState").classList.toggle("hidden", !!scan);
    document.getElementById("reviewWorkspace").classList.toggle("hidden", !scan);
    if (!scan) return;

    document.getElementById("reviewStatusBar").innerHTML = buildStatusBarHtml(scan);
    const isBrats = state.settings.overlayStyle === "brats" && scan.anatomy === "brain";
    document.getElementById("bratsToggles").classList.toggle("hidden", !isBrats);

    render3PanelSnapshot(document.getElementById("reviewSnapshotCanvas"));
    document.getElementById("reviewSummaryPills").innerHTML = buildCreamPillsHtml(scan);
    renderEnhanceComparison(document.getElementById("reviewEnhanceCanvas"));
    renderWipeCanvas();
    renderMetricsBarChart();

    // Metrics table
    const o = scan.origMetrics;
    const e = scan.enhMetrics;
    const mRows = [
      ["Mean Intensity", o.mean, e.mean, "Overall image brightness (0–255)"],
      ["Standard Deviation", o.std, e.std, "Global intensity spread"],
      ["RMS Contrast", o.rmsContrast, e.rmsContrast, "Normalized root-mean-square contrast"],
      ["Entropy (bits)", o.entropy, e.entropy, "Information richness of histogram"],
      ["Laplacian Sharpness", o.laplacianSharpness, e.laplacianSharpness, "Variance of 2nd derivative (focus/detail)"],
      ["Sobel Edge Strength", o.sobelEdgeStrength, e.sobelEdgeStrength, "Mean boundary gradient magnitude"],
      ["Noise Estimate", o.noiseEstimate, e.noiseEstimate, "High-frequency Immerkaer estimate (lower = cleaner)"],
    ];
    document.getElementById("metricsTableBody").innerHTML = mRows.map(([name, ov, ev, desc]) => {
      const pct = ov > 0.0001 ? ((ev - ov) / ov) * 100 : 0;
      return `
        <tr>
          <td><strong>${name}</strong></td>
          <td><code>${ov.toFixed(3)}</code></td>
          <td><code>${ev.toFixed(3)}</code></td>
          <td><code>${pct >= 0 ? "+" : ""}${pct.toFixed(1)}%</code></td>
          <td>${desc}</td>
        </tr>
      `;
    }).join("");

    // Honest findings card
    const detected = scan.stats.wt.area > 0;
    const roiWord = scan.anatomy === "spine" ? "lumbar vertebral bodies" : "asymmetric hyperintense focus";
    const statusText = detected
      ? `Detected <strong>${scan.stats.wt.components}</strong> connected region(s) totaling <strong>${scan.stats.wt.area.toLocaleString()} px</strong> (${scan.stats.wt.pct.toFixed(2)}% of slice) resembling ${roiWord}.`
      : `No region exceeded the current heuristic threshold (${state.settings.threshold.toFixed(2)}). This does <strong>not</strong> rule out pathology.`;
    document.getElementById("findingsCard").innerHTML = `
      <strong>Findings Note (Browser Demo Heuristic — Pending Clinician Review)</strong>
      <p style="margin:0.35rem 0 0;">${statusText}</p>
      <p style="margin:0.35rem 0 0;font-size:0.85rem;color:#475569;">
        <strong>Limitation:</strong> Automated segmentation highlights intensity/structural regions only.
        It <strong>cannot determine</strong> the exact medical cause, tumor grade, malignancy, or clinical diagnosis.
        For volumetric 3D BraTS segmentation using <code>models/model_fp16.onnx</code>, run the offline Python <code>pipeline/</code>.
      </p>
    `;
  }

  function renderReportPage() {
    const scan = state.scan;
    document.getElementById("reportEmptyState").classList.toggle("hidden", !!scan);
    document.getElementById("reportWorkspace").classList.toggle("hidden", !scan);
    if (!scan) return;

    document.getElementById("reportStatusBar").innerHTML = buildStatusBarHtml(scan);
    document.getElementById("printMetaLine").textContent =
      `Engine: ${ENGINE_LABEL} | Version: ${APP_VERSION} | Generated (UTC): ${new Date().toISOString()}`;

    const s = scan.stats;
    const rows = scan.anatomy === "spine"
      ? [["Vertebral Spine ROI", s.wt, s.removedComps]]
      : [
          ["Whole Tumor (WT)", s.wt, s.removedComps],
          ["Tumor Core (TC)", s.tc, 0],
          ["Enhancing Tumor (ET)", s.et, 0],
        ];
    document.getElementById("reportSummaryBody").innerHTML = rows.map(([label, st, rem]) => `
      <tr>
        <td><strong>${label}</strong></td>
        <td><code>${st.area.toLocaleString()} px</code></td>
        <td><code>${st.pct.toFixed(2)}%</code></td>
        <td><code>${st.components}</code></td>
        <td><code>${st.bbox}</code></td>
        <td><code>${rem}</code></td>
      </tr>
    `).join("");

    document.getElementById("reportHashMeta").innerHTML =
      `<strong>Input SHA-256:</strong> ${scan.sha256}<br />` +
      `<strong>Dimensions:</strong> ${scan.natW}×${scan.natH} px (analyzed at ${scan.w}×${scan.h} px) | ` +
      `<strong>Threshold:</strong> ${state.settings.threshold.toFixed(2)} | ` +
      `<strong>Compute Time:</strong> ${scan.inferMs.toFixed(1)} ms<br />` +
      `<strong>Synthetic / Demo Tag:</strong> ${scan.isSample ? "DUMMY, FOR TESTING ONLY" : "User-supplied 2D image (Browser Heuristic)"}`;

    render3PanelSnapshot(document.getElementById("reportSnapshotCanvas"));
    renderEnhanceComparison(document.getElementById("reportEnhanceCanvas"));

    // Reviewer inputs & decision dropdowns
    document.getElementById("reviewerName").value = state.reviewer.name;
    document.getElementById("reviewerComments").value = state.reviewer.comments;
    const decGrid = document.getElementById("regionDecisionsGrid");
    decGrid.innerHTML = Object.entries(state.reviewer.decisions).map(([region, val]) => `
      <div class="decision-box">
        <label>${escapeHtml(region)}</label>
        <select data-region="${escapeHtml(region)}">
          <option value="Accept" ${val === "Accept" ? "selected" : ""}>Accept</option>
          <option value="Edit needed" ${val === "Edit needed" ? "selected" : ""}>Edit needed</option>
          <option value="Reject" ${val === "Reject" ? "selected" : ""}>Reject</option>
        </select>
      </div>
    `).join("");

    decGrid.querySelectorAll("select").forEach((sel) => {
      sel.addEventListener("change", () => {
        state.reviewer.decisions[sel.dataset.region] = sel.value;
        updateUnreliableWarning();
      });
    });
    updateUnreliableWarning();
  }

  function updateUnreliableWarning() {
    const anyReject = Object.values(state.reviewer.decisions).some((v) => v === "Reject");
    const anyFail = state.scan && state.scan.preChecks.some((c) => c.status === "FAIL");
    document.getElementById("unreliableWarning").classList.toggle("hidden", !(anyReject || anyFail));
  }

  function render3DPage() {
    const has = !!state.scan;
    document.getElementById("viewer3dEmptyState").classList.toggle("hidden", has);
    document.getElementById("viewer3dWorkspace").classList.toggle("hidden", !has);
  }

  function renderAllScanViews() {
    renderUploadResults();
    renderReviewPage();
    renderReportPage();
    render3DPage();
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ==================== EXPORT HELPERS ====================
  function downloadCanvasPng(canvasId, filename) {
    const c = document.getElementById(canvasId);
    if (!c || !state.scan) return;
    c.toBlob((blob) => {
      if (blob) triggerDownload(blob, filename);
    }, "image/png");
    logAudit("figure_exported_png", { canvas: canvasId, filename });
  }

  function downloadBinaryMaskPng() {
    if (!state.scan) return;
    const { seg, w, h } = state.scan;
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d");
    const img = ctx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const p = i * 4;
      const v = seg.wt[i] ? 255 : 0;
      img.data[p] = v;
      img.data[p + 1] = v;
      img.data[p + 2] = v;
      img.data[p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    c.toBlob((blob) => {
      if (blob) triggerDownload(blob, `neuroscan_mask_${state.scan.anatomy}.png`);
    }, "image/png");
    logAudit("mask_exported_png", { anatomy: state.scan.anatomy });
  }

  function downloadResultsJson() {
    if (!state.scan) return;
    const s = state.scan;
    const payload = {
      disclaimer: "Research prototype. Not a medical device. Not for clinical use.",
      app_version: APP_VERSION,
      engine: ENGINE_LABEL,
      timestamp_utc: s.timestamp,
      is_synthetic_dummy: s.isSample,
      file_sha256: s.sha256,
      dimensions_px: { original: [s.natW, s.natH], analyzed: [s.w, s.h] },
      anatomy_mode: s.anatomy,
      settings: state.settings,
      compute_ms: Number(s.inferMs.toFixed(2)),
      pre_checks: s.preChecks,
      region_stats_px: s.stats,
      quality_metrics: {
        original: s.origMetrics,
        enhanced_display_only: s.enhMetrics,
      },
      reviewer: state.reviewer,
    };
    triggerDownload(
      new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }),
      `neuroscan_results_${s.anatomy}.json`
    );
    logAudit("results_exported_json", { sha256: s.sha256 });
  }

  // ==================== SAMPLE LOADER ====================
  async function loadSamplePath(path, label, forcedType) {
    try {
      const res = await fetch(path);
      if (!res.ok) throw new Error(`Failed to fetch sample image (${res.status})`);
      const blob = await res.blob();
      const fn = path.split("/").pop() || `${label}.png`;
      await processInput(blob, fn, forcedType, true);
    } catch (err) {
      const errBox = document.getElementById("uploadErrorBox");
      errBox.textContent = `Could not load sample image: ${err.message}`;
      errBox.classList.remove("hidden");
      logAudit("sample_load_failed", { path, error: err.message });
    }
  }

  // ==================== WIRE UP EVENT LISTENERS ====================
  function init() {
    logAudit("session_initialized", { note: "Zero PHI in-memory session started" });

    // Navigation
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => navigateTo(btn.dataset.page));
    });
    document.querySelectorAll("[data-nav]").forEach((btn) => {
      btn.addEventListener("click", () => navigateTo(btn.dataset.nav));
    });

    // Mobile drawer
    document.getElementById("mobileMenuBtn").addEventListener("click", () => {
      document.getElementById("sidebar").classList.toggle("open");
      document.getElementById("sidebarOverlay").classList.toggle("open");
    });
    document.getElementById("sidebarOverlay").addEventListener("click", closeMobileDrawer);

    // Sidebar Audit Download
    document.getElementById("sidebarDownloadAudit").addEventListener("click", downloadAuditJsonl);

    // Consent gate
    const consentCb = document.getElementById("consentCheckbox");
    consentCb.addEventListener("change", () => {
      state.consentGiven = consentCb.checked;
      document.getElementById("consentLockedHint").classList.toggle("hidden", state.consentGiven);
      const ws = document.getElementById("uploadWorkspace");
      ws.classList.toggle("locked", !state.consentGiven);
      ws.setAttribute("aria-disabled", String(!state.consentGiven));
      document.getElementById("fileInput").disabled = !state.consentGiven;
      document.querySelectorAll(".sample-btn").forEach((b) => {
        b.disabled = !state.consentGiven;
      });
      logAudit("consent_updated", { consented: state.consentGiven });
    });

    // Dropzone & file input
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    dropzone.addEventListener("click", () => {
      if (state.consentGiven) fileInput.click();
    });
    dropzone.addEventListener("keydown", (e) => {
      if (state.consentGiven && (e.key === "Enter" || e.key === " ")) {
        e.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        processInput(fileInput.files[0], fileInput.files[0].name, null, false);
        fileInput.value = "";
      }
    });
    ["dragenter", "dragover"].forEach((ev) => {
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });
    dropzone.addEventListener("drop", (e) => {
      if (!state.consentGiven) return;
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) processInput(f, f.name, null, false);
    });

    // Sample buttons
    document.querySelectorAll(".sample-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!state.consentGiven) return;
        loadSamplePath(btn.dataset.sample, btn.dataset.label, btn.dataset.type);
      });
    });

    // Quick-load buttons on 3D page (auto-records consent note since synthetic demo)
    document.getElementById("quickLoadBrain3d").addEventListener("click", () => {
      loadSamplePath("sample_data/demo_brain_tumor_flair.png", "Brain Case 1", "brain");
    });
    document.getElementById("quickLoadSpine3d").addEventListener("click", () => {
      loadSamplePath("sample_data/demo_spinal_cord_damage_stir.png", "Spine SP12 (Demo)", "spine");
    });

    // Manual anatomy override switch
    document.getElementById("toggleAnatomyBtn").addEventListener("click", () => {
      if (!state.scan) return;
      state.scan.anatomy = state.scan.anatomy === "spine" ? "brain" : "spine";
      state.reviewer.decisions = state.scan.anatomy === "spine"
        ? { "Vertebral Spine ROI": "Accept" }
        : { "Whole Tumor (WT)": "Accept", "Tumor Core (TC)": "Accept", "Enhancing Tumor (ET)": "Accept" };
      state.scan.preChecks = runInlinePreChecks(
        state.scan.gray, state.scan.w, state.scan.h, state.scan.origMetrics, state.scan.anatomy
      );
      runSegmentationOnCurrent();
      logAudit("anatomy_mode_overridden", { new_anatomy: state.scan.anatomy });
      renderAllScanViews();
    });

    // Tabs on Segmentation Review
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeTab = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          const on = b === btn;
          b.classList.toggle("active", on);
          b.setAttribute("aria-selected", String(on));
        });
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === state.activeTab);
        });
        if (state.scan) {
          if (state.activeTab === "tab-enhance") {
            renderWipeCanvas();
            renderMetricsBarChart();
          }
        }
      });
    });

    // Review sliders & toggles
    document.getElementById("thresholdSlider").addEventListener("input", (e) => {
      state.settings.threshold = Number(e.target.value);
      document.getElementById("thresholdVal").textContent = state.settings.threshold.toFixed(2);
      if (state.scan) {
        runSegmentationOnCurrent();
        renderAllScanViews();
      }
    });
    document.getElementById("opacitySlider").addEventListener("input", (e) => {
      state.settings.opacity = Number(e.target.value);
      document.getElementById("opacityVal").textContent = `${Math.round(state.settings.opacity * 100)}%`;
      if (state.scan) {
        render3PanelSnapshot(document.getElementById("reviewSnapshotCanvas"));
        render3PanelSnapshot(document.getElementById("uploadSnapshotCanvas"));
      }
    });
    document.getElementById("minCompSlider").addEventListener("input", (e) => {
      state.settings.minCompPx = Number(e.target.value);
      document.getElementById("minCompVal").textContent = `${state.settings.minCompPx} px`;
      if (state.scan) {
        runSegmentationOnCurrent();
        renderAllScanViews();
      }
    });
    document.getElementById("overlayStyleSelect").addEventListener("change", (e) => {
      state.settings.overlayStyle = e.target.value;
      renderAllScanViews();
    });
    ["WT", "TC", "ET"].forEach((k) => {
      document.getElementById(`toggle${k}`).addEventListener("change", (e) => {
        state.settings[`show${k}`] = e.target.checked;
        render3PanelSnapshot(document.getElementById("reviewSnapshotCanvas"));
      });
    });

    // Wipe slider
    document.getElementById("wipeSlider").addEventListener("input", renderWipeCanvas);

    // 3D Controls
    bind3DInteraction("tab3dCanvas");
    bind3DInteraction("full3dCanvas");
    const reset3D = () => {
      state.view3d.yaw = 0.55;
      state.view3d.pitch = 0.35;
      state.view3d.zoom = 1.0;
    };
    document.getElementById("tab3dResetBtn").addEventListener("click", reset3D);
    document.getElementById("full3dResetBtn").addEventListener("click", reset3D);
    document.getElementById("tab3dShotBtn").addEventListener("click", () => downloadCanvasPng("tab3dCanvas", "neuroscan_3d_view.png"));
    document.getElementById("full3dShotBtn").addEventListener("click", () => downloadCanvasPng("full3dCanvas", "neuroscan_3d_view.png"));

    // Download buttons
    document.getElementById("download3PanelUpload").addEventListener("click", () => downloadCanvasPng("uploadSnapshotCanvas", "neuroscan_3panel.png"));
    document.getElementById("downloadEnhanceUpload").addEventListener("click", () => downloadCanvasPng("uploadEnhanceCanvas", "neuroscan_before_after.png"));
    document.getElementById("download3PanelReview").addEventListener("click", () => downloadCanvasPng("reviewSnapshotCanvas", "neuroscan_3panel.png"));
    document.getElementById("downloadEnhanceReview").addEventListener("click", () => downloadCanvasPng("reviewEnhanceCanvas", "neuroscan_before_after.png"));

    // Report actions
    document.getElementById("saveReviewBtn").addEventListener("click", () => {
      state.reviewer.name = document.getElementById("reviewerName").value.trim();
      state.reviewer.comments = document.getElementById("reviewerComments").value.trim();
      updateUnreliableWarning();
      logAudit("reviewer_decision_saved", {
        reviewer_role: state.reviewer.name || "unspecified",
        decisions: state.reviewer.decisions,
        has_comment: state.reviewer.comments.length > 0,
      });
      const btn = document.getElementById("saveReviewBtn");
      btn.textContent = "✅ Saved to Session & Audit Log";
      setTimeout(() => { btn.textContent = "💾 Save Reviewer Decision to Session & Audit Log"; }, 2200);
    });
    document.getElementById("printPdfBtn").addEventListener("click", () => {
      state.reviewer.name = document.getElementById("reviewerName").value.trim();
      state.reviewer.comments = document.getElementById("reviewerComments").value.trim();
      logAudit("pdf_print_triggered", { sha256: state.scan ? state.scan.sha256 : null });
      window.print();
    });
    document.getElementById("downloadJsonBtn").addEventListener("click", downloadResultsJson);
    document.getElementById("downloadMaskBtn").addEventListener("click", downloadBinaryMaskPng);
    document.getElementById("downloadAuditBtn").addEventListener("click", downloadAuditJsonl);

    startAnimationLoop();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
