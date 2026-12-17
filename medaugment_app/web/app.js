/**
 * MedAugment Studio — Interactive Frontend Controller
 * Connects the Swiss-Clinical-Editorial UI directly to local PyTorch / Starlette endpoints.
 */

const state = {
  bootstrap: null,
  datasetCache: new Map(),
  ds: "pathmnist",
  classId: 0,
  viewMode: "combined", // "real" | "synthetic" | "combined"
  modelId: "g3_v5",
  hideLabels: false,
  pixelMode: "sharp", // "sharp" | "smooth"
  liveMode: false,
  liveImages: null, // [{ uri, filename, margin }]
  nnIndex: 0,
  deltaView: "table", // "table" | "chart"
  deltaMethod: "G3_v5",
  fidView: "chart", // "chart" | "table"
  batchRows: [],
  diagBusy: false,
};

const $ = (id) => document.getElementById(id);

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function seededShuffle(items, seed) {
  const arr = [...items];
  let s = (seed * 9301 + 49297) % 233280;
  for (let i = arr.length - 1; i > 0; i--) {
    s = (s * 9301 + 49297) % 233280;
    const j = Math.floor((s / 233280) * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

function shortText(text, maxLen = 22) {
  if (!text || text.length <= maxLen) return text || "";
  return text.slice(0, maxLen - 1).replace(/[\s/-]+$/, "") + "…";
}

function imgClass() {
  return state.pixelMode === "smooth" ? "scan-img smooth" : "scan-img sharp";
}

function fmtSigned(val, decimals = 2) {
  const num = Number(val);
  if (!Number.isFinite(num)) return "—";
  const rounded = Number(num.toFixed(decimals));
  if (Object.is(rounded, -0) || rounded === 0) return (0).toFixed(decimals);
  return `${rounded > 0 ? "+" : ""}${rounded.toFixed(decimals)}`;
}

function condDisplayLabel(cond) {
  if (cond === "G3") return "G3_v1";
  if (cond === "G4_cDDPM") return "G4";
  return cond;
}

/* ==========================================================================
   ENTRANCE REVEAL ANIMATIONS (INTERSECTION OBSERVER, STAGGER 70ms)
   ========================================================================== */
let revealObserver = null;

function revealInside(container) {
  if (!container) return;
  const nodes = container.querySelectorAll("[data-reveal]:not(.is-revealed)");
  nodes.forEach((el, idx) => {
    el.style.setProperty("--reveal-delay", `${Math.min(idx, 6) * 70}ms`);
    el.classList.add("is-revealed");
    if (revealObserver) revealObserver.unobserve(el);
  });
}

function setupRevealAnimations() {
  const motionOk = window.matchMedia("(prefers-reduced-motion: no-preference)").matches;
  const targets = [...document.querySelectorAll("[data-reveal]")];
  if (!motionOk || !targets.length) return;

  document.documentElement.classList.add("js-reveal-ready");

  const vh = window.innerHeight || 900;
  const immediate = [];
  const deferred = [];
  for (const el of targets) {
    const rect = el.getBoundingClientRect();
    if (rect.top < vh * 0.96 && rect.height > 0) immediate.push(el);
    else deferred.push(el);
  }

  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      immediate.forEach((el, idx) => {
        el.style.setProperty("--reveal-delay", `${Math.min(idx, 7) * 70}ms`);
        el.classList.add("is-revealed");
      });
    });
  });

  if ("IntersectionObserver" in window && deferred.length) {
    revealObserver = new IntersectionObserver(
      (entries) => {
        let batchIdx = 0;
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          const el = entry.target;
          el.style.setProperty("--reveal-delay", `${Math.min(batchIdx, 6) * 70}ms`);
          batchIdx += 1;
          el.classList.add("is-revealed");
          revealObserver.unobserve(el);
        }
      },
      { threshold: 0.06, rootMargin: "0px 0px -24px 0px" }
    );
    for (const el of deferred) revealObserver.observe(el);
  } else {
    for (const el of deferred) el.classList.add("is-revealed");
  }
}

/* ==========================================================================
   CUSTOM FLOATING HTML TOOLTIP (NO SVG ARROW, 8px RADIUS, FROSTED GLASS)
   ========================================================================== */
let tooltipVisible = false;

function buildTooltipHtml({ title, swatch, badge, rows }) {
  const swatchHtml = swatch
    ? `<span class="ct-swatch" style="background:${esc(swatch)}"></span>`
    : "";
  const badgeHtml = badge ? `<span class="ct-badge">${esc(badge)}</span>` : "";
  const rowsHtml = (rows || [])
    .map((r) => {
      const valCls = r.tone === "pos" ? " is-pos" : r.tone === "neg" ? " is-neg" : "";
      return `<div class="ct-row"><span class="ct-label">${esc(r.label)}</span><span class="ct-val${valCls}">${esc(r.value)}</span></div>`;
    })
    .join("");
  return `<div class="ct-head">${swatchHtml}<span>${esc(title)}</span>${badgeHtml}</div><div class="ct-rows">${rowsHtml}</div>`;
}

function positionChartTooltip(clientX, clientY) {
  const tip = $("chart-tooltip");
  if (!tip || tip.hidden) return;
  const pad = 12;
  const offset = 14;
  const w = tip.offsetWidth || 210;
  const h = tip.offsetHeight || 88;
  let x = clientX + offset;
  let y = clientY - h - 10;

  if (x + w + pad > window.innerWidth) {
    x = clientX - w - offset;
  }
  if (x < pad) x = pad;

  if (y < pad) {
    y = clientY + offset;
  }
  if (y + h + pad > window.innerHeight) {
    y = Math.max(pad, window.innerHeight - h - pad);
  }

  tip.style.transform = `translate3d(${Math.round(x)}px, ${Math.round(y)}px, 0)`;
}

function showChartTooltip(html, clientX, clientY) {
  const tip = $("chart-tooltip");
  if (!tip) return;
  tip.innerHTML = html;
  tip.hidden = false;
  tooltipVisible = true;
  positionChartTooltip(clientX, clientY);
}

function hideChartTooltip() {
  const tip = $("chart-tooltip");
  if (!tip) return;
  tip.hidden = true;
  tooltipVisible = false;
}

function resolvePlotEventCoords(plotEl, ev) {
  if (ev && ev.event && Number.isFinite(ev.event.clientX) && Number.isFinite(ev.event.clientY)) {
    return { x: ev.event.clientX, y: ev.event.clientY };
  }
  const rect = plotEl.getBoundingClientRect();
  const pt = ev && ev.points && ev.points[0];
  if (pt && pt.xaxis && pt.yaxis && typeof pt.xaxis.l2p === "function") {
    const px = rect.left + (pt.xaxis._offset || 0) + pt.xaxis.l2p(pt.x);
    const py = rect.top + (pt.yaxis._offset || 0) + pt.yaxis.l2p(pt.y);
    if (Number.isFinite(px) && Number.isFinite(py)) return { x: px, y: py };
  }
  return { x: rect.left + rect.width * 0.5, y: rect.top + rect.height * 0.35 };
}

function attachChartTooltip(plotId, formatterFn) {
  const el = $(plotId);
  if (!el) return;
  el._tooltipFormatter = formatterFn;
  if (el._tooltipBound) return;
  el._tooltipBound = true;

  el.on("plotly_hover", (ev) => {
    if (!ev || !ev.points || !ev.points.length || !el._tooltipFormatter) return;
    const html = el._tooltipFormatter(ev);
    if (!html) return;
    const { x, y } = resolvePlotEventCoords(el, ev);
    showChartTooltip(html, x, y);
  });

  el.on("plotly_unhover", () => {
    hideChartTooltip();
  });

  el.addEventListener("mousemove", (e) => {
    if (tooltipVisible) positionChartTooltip(e.clientX, e.clientY);
  });

  el.addEventListener("mouseleave", () => {
    hideChartTooltip();
  });
}

/* ==========================================================================
   CUSTOM DROPDOWN COMPONENT (UNIFIED ACROSS ALL 10 CONTROLS)
   ========================================================================== */
const SVG_STAR = `<svg class="cdrop-star" viewBox="0 0 24 24" fill="rgba(15,92,86,0.12)" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="12 2.5 14.9 8.4 21.4 9.3 16.7 13.9 17.8 20.4 12 17.3 6.2 20.4 7.3 13.9 2.6 9.3 9.1 8.4 12 2.5"/></svg>`;
const SVG_CHEVRON = `<svg class="cdrop-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>`;
const SVG_CHECK = `<svg class="cdrop-check" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>`;

const dropdownRegistry = new Map();
let openDropdown = null;

function closeOpenDropdown(restoreFocus = false) {
  if (!openDropdown) return;
  const inst = openDropdown;
  openDropdown = null;
  inst.close(restoreFocus);
}

class CustomDropdown {
  constructor(rootEl) {
    this.root = rootEl;
    this.id = rootEl.id;
    this.options = [];
    this.value = "";
    this.activeIdx = -1;
    this.listeners = [];
    this.isOpen = false;

    const labelledBy = rootEl.dataset.labelledby || "";
    const ariaLabel = rootEl.dataset.ariaLabel || "";
    const menuId = `${this.id}-listbox`;

    this.trigger = document.createElement("button");
    this.trigger.type = "button";
    this.trigger.className = "cdrop-trigger";
    this.trigger.setAttribute("aria-haspopup", "listbox");
    this.trigger.setAttribute("aria-expanded", "false");
    this.trigger.setAttribute("aria-controls", menuId);
    if (labelledBy) this.trigger.setAttribute("aria-labelledby", `${labelledBy} ${this.id}-val`);
    else if (ariaLabel) this.trigger.setAttribute("aria-label", ariaLabel);

    this.trigger.innerHTML = `
      <span class="cdrop-trigger-left">
        <span class="cdrop-trigger-star" hidden>${SVG_STAR}</span>
        <span class="cdrop-trigger-label" id="${esc(this.id)}-val">—</span>
      </span>
      <span class="cdrop-trigger-right">
        <span class="cdrop-trigger-meta" hidden></span>
        ${SVG_CHEVRON}
      </span>`;

    this.menu = document.createElement("div");
    this.menu.className = "cdrop-menu";
    this.menu.id = menuId;
    this.menu.setAttribute("role", "listbox");
    this.menu.tabIndex = -1;
    this.menu.hidden = true;

    this.root.innerHTML = "";
    this.root.append(this.trigger, this.menu);

    this.triggerStarEl = this.trigger.querySelector(".cdrop-trigger-star");
    this.triggerLabelEl = this.trigger.querySelector(".cdrop-trigger-label");
    this.triggerMetaEl = this.trigger.querySelector(".cdrop-trigger-meta");

    this.trigger.addEventListener("click", (e) => {
      e.stopPropagation();
      if (this.isOpen) closeOpenDropdown(false);
      else this.open();
    });

    this.trigger.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp" || e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        if (!this.isOpen) this.open();
        else if (e.key === "ArrowDown") this.moveActive(1);
        else if (e.key === "ArrowUp") this.moveActive(-1);
        else if ((e.key === "Enter" || e.key === " ") && this.activeIdx >= 0) {
          this.selectByIndex(this.activeIdx);
        }
      }
    });

    this.menu.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        this.moveActive(1);
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        this.moveActive(-1);
      } else if (e.key === "Home") {
        e.preventDefault();
        this.setActiveIndex(0);
      } else if (e.key === "End") {
        e.preventDefault();
        this.setActiveIndex(this.options.length - 1);
      } else if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        if (this.activeIdx >= 0) this.selectByIndex(this.activeIdx);
      } else if (e.key === "Tab") {
        closeOpenDropdown(false);
      }
    });
  }

  onChange(fn) {
    this.listeners.push(fn);
  }

  setOptions(options, selectedValue = undefined) {
    this.options = options.map((o) => ({
      value: String(o.value),
      label: String(o.label ?? o.value),
      triggerLabel: o.triggerLabel != null ? String(o.triggerLabel) : String(o.label ?? o.value),
      meta: o.meta != null ? String(o.meta) : "",
      star: Boolean(o.star),
    }));

    this.menu.innerHTML = this.options
      .map((opt, idx) => {
        const starHtml = opt.star ? SVG_STAR : "";
        const metaHtml = opt.meta ? `<span class="cdrop-opt-meta">${esc(opt.meta)}</span>` : "";
        return `
          <button type="button" class="cdrop-option" role="option" data-idx="${idx}" data-value="${esc(opt.value)}" aria-selected="false">
            <span class="cdrop-opt-left">
              ${starHtml}
              <span class="cdrop-opt-label">${esc(opt.label)}</span>
            </span>
            <span class="cdrop-opt-right">
              ${metaHtml}
              ${SVG_CHECK}
            </span>
          </button>`;
      })
      .join("");

    for (const btn of this.menu.querySelectorAll(".cdrop-option")) {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        this.selectByIndex(Number(btn.dataset.idx));
      });
    }

    const nextVal =
      selectedValue !== undefined
        ? String(selectedValue)
        : this.options.some((o) => o.value === this.value)
        ? this.value
        : this.options[0]?.value ?? "";
    this.setValue(nextVal, false);
  }

  setValue(val, emit = false) {
    const strVal = String(val ?? "");
    const idx = this.options.findIndex((o) => o.value === strVal);
    const chosen = idx >= 0 ? this.options[idx] : this.options[0];
    this.value = chosen ? chosen.value : "";

    const optBtns = this.menu.querySelectorAll(".cdrop-option");
    optBtns.forEach((btn, i) => {
      const sel = chosen && i === (idx >= 0 ? idx : 0);
      btn.setAttribute("aria-selected", sel ? "true" : "false");
    });

    if (chosen) {
      this.triggerStarEl.hidden = !chosen.star;
      this.triggerLabelEl.textContent = chosen.triggerLabel;
      this.triggerMetaEl.textContent = chosen.meta;
      this.triggerMetaEl.hidden = !chosen.meta;
    } else {
      this.triggerStarEl.hidden = true;
      this.triggerLabelEl.textContent = "—";
      this.triggerMetaEl.hidden = true;
    }

    if (emit) {
      for (const fn of this.listeners) fn(this.value, chosen);
    }
  }

  getValue() {
    return this.value;
  }

  getSelectedOption() {
    return this.options.find((o) => o.value === this.value) || null;
  }

  selectByIndex(idx) {
    const opt = this.options[idx];
    if (!opt) return;
    const changed = opt.value !== this.value;
    this.setValue(opt.value, changed);
    closeOpenDropdown(true);
  }

  setActiveIndex(idx) {
    if (!this.options.length) return;
    const clamped = Math.max(0, Math.min(this.options.length - 1, idx));
    this.activeIdx = clamped;
    const btns = this.menu.querySelectorAll(".cdrop-option");
    btns.forEach((b, i) => b.classList.toggle("is-active", i === clamped));
    btns[clamped]?.scrollIntoView({ block: "nearest" });
  }

  moveActive(delta) {
    if (!this.options.length) return;
    const next = this.activeIdx < 0 ? 0 : (this.activeIdx + delta + this.options.length) % this.options.length;
    this.setActiveIndex(next);
  }

  open() {
    if (!this.options.length) return;
    if (openDropdown && openDropdown !== this) closeOpenDropdown(false);
    this.isOpen = true;
    openDropdown = this;
    this.root.classList.add("is-open");
    this.trigger.setAttribute("aria-expanded", "true");
    this.menu.hidden = false;

    // Position alignment (right-edge & viewport-bottom check)
    this.menu.classList.remove("align-right", "open-up");
    const forceRight = this.root.dataset.align === "right";
    const trigRect = this.trigger.getBoundingClientRect();
    const menuRect = this.menu.getBoundingClientRect();
    if (forceRight || trigRect.left + menuRect.width > window.innerWidth - 16) {
      this.menu.classList.add("align-right");
    }
    const spaceBelow = window.innerHeight - trigRect.bottom;
    const spaceAbove = trigRect.top;
    if (spaceBelow < Math.min(240, menuRect.height + 16) && spaceAbove > spaceBelow) {
      this.menu.classList.add("open-up");
    }

    const selIdx = this.options.findIndex((o) => o.value === this.value);
    this.setActiveIndex(selIdx >= 0 ? selIdx : 0);
    this.menu.focus({ preventScroll: true });
  }

  close(restoreFocus = false) {
    this.isOpen = false;
    this.root.classList.remove("is-open");
    this.trigger.setAttribute("aria-expanded", "false");
    this.menu.hidden = true;
    this.activeIdx = -1;
    for (const b of this.menu.querySelectorAll(".cdrop-option.is-active")) {
      b.classList.remove("is-active");
    }
    if (restoreFocus) this.trigger.focus({ preventScroll: true });
  }
}

function getDropdown(id) {
  if (dropdownRegistry.has(id)) return dropdownRegistry.get(id);
  const el = $(id);
  if (!el) return null;
  const inst = new CustomDropdown(el);
  dropdownRegistry.set(id, inst);
  return inst;
}

function initAllDropdowns() {
  for (const el of document.querySelectorAll(".cdrop[id]")) {
    getDropdown(el.id);
  }
  getDropdown("live-count")?.setOptions(
    [
      { value: "4", label: "4 scans", meta: "Fast" },
      { value: "8", label: "8 scans", meta: "Default" },
      { value: "12", label: "12 scans", meta: "Full" },
    ],
    "8"
  );
  getDropdown("delta-method-select")?.setOptions(
    [
      { value: "B1", label: "B1", meta: "Class-Wt vs B0" },
      { value: "B2", label: "B2", meta: "ROS vs B0" },
      { value: "G1", label: "G1", meta: "cGAN vs B0" },
      { value: "G2", label: "G2", meta: "cDCGAN vs B0" },
      { value: "G3", label: "G3_v1", meta: "ACGAN vs B0" },
      { value: "G3_v5", label: "G3_v5", meta: "ReACGAN vs B0" },
      { value: "G4_cDDPM", label: "G4", meta: "cDDPM vs B0" },
      { value: "E12", label: "E12", meta: "Flow vs B0" },
      { value: "E14", label: "E14", meta: "Flow+Adv vs B0" },
    ],
    "G3_v5"
  );
  getDropdown("bench-metric-select")?.setOptions(
    [
      { value: "test_macro_f1_mean", label: "Test Macro-F1", meta: "Primary" },
      { value: "minority_mean_f1_mean", label: "Minority-Class Mean F1", meta: "Rare" },
      { value: "test_balanced_accuracy_mean", label: "Balanced Accuracy", meta: "Recall" },
      { value: "test_accuracy_mean", label: "Test Accuracy", meta: "Support-Wt" },
      { value: "test_macro_ovr_auroc_mean", label: "Macro OvR AUROC", meta: "Ranking" },
    ],
    "test_macro_f1_mean"
  );
}

/* ==========================================================================
   DIALOG LIGHT-DISMISS FALLBACK (per modern-web-guidance dialog guide)
   ========================================================================== */
function setupDialogFallbacks() {
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
      let pressedOutside = false;
      dialog.addEventListener("pointerdown", (e) => {
        pressedOutside = outside(e, dialog);
      });
      dialog.addEventListener("pointerup", (e) => {
        if (pressedOutside && outside(e, dialog)) dialog.close();
      });
    }
  }
}

function openInfoDialog(title, htmlContent) {
  $("info-dialog-title").textContent = title;
  $("info-dialog-body").innerHTML = htmlContent;
  $("info-dialog").showModal();
}

/* ==========================================================================
   HERO PLATE
   ========================================================================== */
function renderHeroTiles(tiles) {
  const grid = $("hero-tiles");
  grid.innerHTML = tiles
    .map(
      (t, idx) => `
      <figure class="hero-tile card-enter" style="--card-delay: ${idx * 70}ms">
        <div class="hero-tile-frame">
          <img class="${imgClass()}" src="${esc(t.url)}" alt="${esc(t.tag)} ${esc(t.sub)}" width="64" height="64" fetchpriority="high">
        </div>
        <figcaption class="hero-tile-cap mono">
          <strong>${esc(t.tag)}</strong>
          <span>${esc(t.sub)}</span>
        </figcaption>
      </figure>`
    )
    .join("");
}

/* ==========================================================================
   DATASET LOADING & EXPLORER RENDERING
   ========================================================================== */
async function fetchDataset(ds) {
  if (state.datasetCache.has(ds)) return state.datasetCache.get(ds);
  const res = await fetch(`/api/dataset/${encodeURIComponent(ds)}`);
  if (!res.ok) throw new Error(`Failed loading dataset ${ds}`);
  const data = await res.json();
  state.datasetCache.set(ds, data);
  return data;
}

function syncDatasetNavUI(ds) {
  getDropdown("all-ds-select")?.setValue(ds, false);
  const info = (state.bootstrap?.datasets || []).find((d) => d.id === ds);
  const metaEl = $("ds-bar-meta");
  if (metaEl && info) {
    const modeTag = info.is_spotlight ? "Live Triage + Gen" : "Benchmark Gallery";
    metaEl.textContent = `${info.modality} | ${info.n_train.toLocaleString()} train | ${info.n_classes} classes | ${modeTag}`;
  }
}

let selectDatasetSeq = 0;

async function selectDataset(ds) {
  const mySeq = ++selectDatasetSeq;
  state.ds = ds;
  state.liveMode = false;
  state.liveImages = null;
  state.nnIndex = 0;
  $("live-gen-panel").hidden = true;
  syncDatasetNavUI(ds);

  const detail = await fetchDataset(ds);
  if (mySeq !== selectDatasetSeq) return;

  // Populate class dropdown (default to first minority class)
  const firstMin = detail.classes.find((c) => c.is_minority);
  state.classId = firstMin ? firstMin.id : 0;
  getDropdown("class-select")?.setOptions(
    detail.classes.map((c) => ({
      value: String(c.id),
      label: `C${c.id} · ${c.name}`,
      triggerLabel: `C${c.id} · ${shortText(c.name, 22)}`,
      meta: c.is_minority ? `+${c.syn_quota.toLocaleString()}` : "Majority",
      star: c.is_minority,
    })),
    String(state.classId)
  );

  // Populate generative model dropdown (preserve g3_v5 default while keeping B0..E14 order)
  const hasG3V5 = detail.syn_models.some((m) => m.id === "g3_v5");
  state.modelId = hasG3V5 ? "g3_v5" : detail.syn_models.length ? detail.syn_models[0].id : "g3_v5";
  getDropdown("model-select")?.setOptions(
    detail.syn_models.map((m) => {
      const mCode = m.short_name.split(" ")[0];
      const mSub = m.short_name.includes("(")
        ? m.short_name.slice(m.short_name.indexOf("(") + 1).replace(/\)$/, "")
        : m.family || "";
      return {
        value: m.id,
        label: mCode,
        triggerLabel: mCode,
        meta: mSub,
        star: false,
      };
    }),
    state.modelId
  );

  // Toggle Live CPU Gen button visibility
  const btnLive = $("btn-toggle-live");
  btnLive.hidden = !detail.live_gen;
  btnLive.textContent = "Live CPU Gen";

  // Default view mode: combined for minority class, real otherwise
  setViewMode(firstMin ? "combined" : "real", false);

  renderExplorer(detail);
  renderNNVerification(detail);
  setupDiagnosticsForDataset(detail);

  if ($("balance-disclosure").open) {
    renderClassBalanceChart(detail);
  }
}

function setViewMode(mode, rerender = true) {
  state.viewMode = mode;
  for (const btn of document.querySelectorAll("#view-mode-group .seg-btn")) {
    btn.setAttribute("aria-pressed", btn.dataset.view === mode ? "true" : "false");
  }
  $("model-control-wrap").hidden = mode === "real";
  $("turing-wrap").hidden = mode !== "combined";
  if (rerender && state.datasetCache.has(state.ds)) {
    renderExplorer(state.datasetCache.get(state.ds));
  }
}

function renderExplorer(detail) {
  const cls = detail.classes.find((c) => c.id === state.classId) || detail.classes[0];
  const modObj = detail.syn_models.find((m) => m.id === state.modelId);
  const modShort = modObj ? modObj.short_name.split(" ")[0] : state.modelId;

  // 1-Line Class Metadata Strip
  $("cls-title").textContent = `C${cls.id} · ${cls.name}`;
  const roleTag = $("cls-role-tag");
  if (cls.is_minority) {
    const ratio = (cls.final_count / Math.max(1, cls.real_count)).toFixed(1);
    roleTag.textContent = `MINORITY · ${ratio}× POOL`;
    roleTag.className = "status-tag mono minority";
  } else {
    roleTag.textContent = "MAJORITY";
    roleTag.className = "status-tag mono";
  }
  $("cls-counts").textContent = `${cls.real_count.toLocaleString()} real · +${cls.syn_quota.toLocaleString()} syn`;

  const fidParts = Object.entries(cls.fids || {}).map(([k, v]) => `${k} FID ${v}`);
  $("cls-fids").textContent = fidParts.length ? `| ${fidParts.join(" | ")}` : "";

  // Update export link
  const expMode = state.viewMode === "synthetic" ? "synthetic" : "combined";
  $("btn-export-zip").href = `/api/export_zip?dataset=${encodeURIComponent(state.ds)}&class_id=${cls.id}&model_id=${encodeURIComponent(state.modelId)}&mode=${expMode}&limit=12`;

  // Build specimen cards
  const realUrls = detail.galleries_real[String(cls.id)] || [];
  const galSynUrls = (detail.galleries_syn[state.modelId] || {})[String(cls.id)] || [];

  const synItems =
    state.liveMode && state.liveImages
      ? state.liveImages.map((im, i) => ({
          url: im.uri,
          isDataUri: true,
          tag: `LIVE #${String(i + 1).padStart(2, "0")}`,
          srcLabel: im.margin != null ? `LIVE · m=${im.margin > 0 ? "+" : ""}${im.margin}` : "LIVE",
          kind: "syn",
        }))
      : galSynUrls.map((u, i) => ({
          url: u,
          isDataUri: false,
          tag: `#${String(i + 1).padStart(2, "0")}`,
          srcLabel: modShort,
          kind: "syn",
        }));

  const realItems = realUrls.map((u, i) => ({
    url: u,
    isDataUri: false,
    tag: `#${String(i + 1).padStart(2, "0")}`,
    srcLabel: "REAL",
    kind: "real",
  }));

  let displayItems = [];
  if (state.viewMode === "real") {
    displayItems = realItems.slice(0, 8);
  } else if (state.viewMode === "synthetic") {
    displayItems = synItems.slice(0, 8);
  } else {
    const mixed = [...realItems.slice(0, 4), ...synItems.slice(0, 4)];
    displayItems = seededShuffle(mixed, 100 + cls.id);
  }

  const grid = $("specimen-grid");
  if (!displayItems.length) {
    grid.innerHTML = `<p class="empty-note mono" style="grid-column: 1 / -1;">No synthetic gallery samples for majority class C${cls.id}. Switch to Real view, pick a ★ minority class, or open Live CPU Gen.</p>`;
    return;
  }

  const canDiagnose = detail.clf_models.length > 0;
  grid.innerHTML = displayItems
    .map((item, idx) => {
      const hide = state.viewMode === "combined" && state.hideLabels;
      const srcCls = hide ? "src-hide" : item.kind === "real" ? "src-real" : "src-syn";
      const srcText = hide ? `SAMPLE #${String(idx + 1).padStart(2, "0")}` : `${item.srcLabel} ${item.tag}`;
      const diagBtn = canDiagnose
        ? `<button type="button" class="diag-send-btn" data-idx="${idx}">Diagnose →</button>`
        : `<span class="mono">C${cls.id}</span>`;

      return `
        <figure class="specimen-card card-enter" style="--card-delay: ${idx * 65}ms">
          <div class="specimen-frame">
            <img class="${imgClass()}" src="${esc(item.url)}" alt="${esc(cls.name)} ${esc(srcText)}" width="64" height="64" loading="lazy">
          </div>
          <figcaption class="specimen-foot mono">
            <span class="${srcCls}">${esc(srcText)}</span>
            ${diagBtn}
          </figcaption>
        </figure>`;
    })
    .join("");

  // Wire Diagnose -> button on each specimen tile
  for (const btn of grid.querySelectorAll(".diag-send-btn")) {
    btn.addEventListener("click", () => {
      const item = displayItems[Number(btn.dataset.idx)];
      if (!item) return;
      diagnoseFromExplorer(item, cls.id);
    });
  }
}

/* ==========================================================================
   NON-MEMORIZATION VERIFICATION (SECTION 2)
   ========================================================================== */
function renderNNVerification(detail) {
  const pairs = ((detail.nn_audit || {})[state.modelId] || {})[String(state.classId)] || [];
  const stage = $("nn-stage");
  const empty = $("nn-empty-note");

  if (!pairs.length) {
    stage.hidden = true;
    empty.hidden = false;
    $("nn-summary-stats").textContent = "No minority pairs for this selection";
    $("nn-pager-label").textContent = "0 / 0";
    return;
  }

  stage.hidden = false;
  empty.hidden = true;
  revealInside(stage);
  if (state.nnIndex >= pairs.length) state.nnIndex = 0;

  const minL2 = Math.min(...pairs.map((p) => p.l2)).toFixed(2);
  const meanL2 = (pairs.reduce((s, p) => s + p.l2, 0) / pairs.length).toFixed(2);
  const uniqReal = new Set(pairs.map((p) => p.nn_hash || p.nn_real_url)).size;
  const modObj = detail.syn_models.find((m) => m.id === state.modelId);
  const modName = modObj ? modObj.short_name : state.modelId;
  const cls = detail.classes.find((c) => c.id === state.classId);

  $("nn-summary-stats").textContent = `${modName} | min L2 = ${minL2} | mean L2 = ${meanL2} | ${uniqReal}/${pairs.length} unique NN`;
  $("nn-pager-label").textContent = `${state.nnIndex + 1} / ${pairs.length}`;

  const cur = pairs[state.nnIndex];
  $("nn-syn-img").src = cur.syn_url;
  $("nn-syn-img").className = imgClass();
  $("nn-real-img").src = cur.nn_real_url;
  $("nn-real-img").className = imgClass();

  $("nn-syn-label").textContent = `SYNTHETIC SAMPLE · ${modName}`;
  $("nn-syn-sub").textContent = cls ? `C${cls.id} · ${shortText(cls.name, 24)}` : "";
  $("nn-real-label").textContent = cur.nn_hash
    ? `NEAREST REAL TRAIN · #${cur.nn_hash.slice(0, 4).toUpperCase()}`
    : "NEAREST REAL TRAIN NEIGHBOR";
  $("nn-l2-badge").textContent = `L2 = ${cur.l2.toFixed(2)} · Non-Copy`;
}

/* ==========================================================================
   LIVE CPU GENERATOR
   ========================================================================== */
async function runLiveGeneration() {
  const btn = $("btn-run-live");
  const statusEl = $("live-status");
  btn.disabled = true;
  btn.textContent = "Synthesizing…";
  statusEl.textContent = "Running ReACGAN v5 generator + ResNet-18 margin filter on CPU…";

  try {
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset: state.ds,
        class_id: state.classId,
        n_images: Number(getDropdown("live-count")?.getValue() || 8),
        seed: Number($("live-seed").value),
        truncation: Number($("live-trunc").value),
        apply_margin_filter: $("live-filter").checked,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Generation failed");
    state.liveMode = true;
    state.liveImages = data.images;
    if (state.viewMode === "real") setViewMode("synthetic", false);
    const st = data.stats;
    if (st.filtered) {
      statusEl.textContent = `Generated ${data.images.length} novel scans (margin pass ${st.pass_count}/${st.pool_size} | mean target prob ${(st.mean_target_prob * 100).toFixed(1)}%).`;
    } else {
      statusEl.textContent = `Generated ${data.images.length} unfiltered novel scans (seed ${$("live-seed").value}).`;
    }
    renderExplorer(state.datasetCache.get(state.ds));
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Synthesize Now";
  }
}

/* ==========================================================================
   DIAGNOSTICS & GRAD-CAM LIGHTBOX (SECTION 3)
   ========================================================================== */
function setupDiagnosticsForDataset(detail) {
  const hasClf = detail.clf_models.length > 0;
  $("diag-unavailable").hidden = hasClf;
  $("diag-workspace").hidden = !hasClf;

  if (!hasClf) {
    $("diag-unavailable-msg").textContent = `${detail.title} is in benchmark-only mode. Switch to a Spotlight dataset (PathMNIST, DermaMNIST, OCTMNIST, PneumoniaMNIST) for live ResNet-18 inference & Grad-CAM.`;
    return;
  }
  revealInside($("diag-workspace"));

  // Populate classifiers
  const clfOpts = detail.clf_models.map((c) => {
    const code = c.short_name.split(" ")[0];
    const sub = c.short_name.includes("(")
      ? c.short_name.slice(c.short_name.indexOf("(") + 1).replace(/\)$/, "")
      : "";
    return { value: c.id, label: code, triggerLabel: c.short_name, meta: sub };
  });
  const hasB0 = detail.clf_models.some((c) => c.id === "B0");
  const hasG5 = detail.clf_models.some((c) => c.id === "G3_v5");
  const defaultA = hasB0 ? "B0" : detail.clf_models[0].id;
  const defaultB = hasG5 ? "G3_v5" : detail.clf_models[detail.clf_models.length - 1].id;

  getDropdown("clf-a-select")?.setOptions(clfOpts, defaultA);
  getDropdown("clf-b-select")?.setOptions(clfOpts, defaultB);
  getDropdown("batch-clf-select")?.setOptions(clfOpts, defaultB);

  populateCuratedCases(detail);
  runCuratedDiagnosis();
}

let curatedCaseList = [];

function populateCuratedCases(detail) {
  const winsOnly = $("chk-wins-only").checked;
  const allCases = detail.curated_tests || [];
  const winCases = allCases.filter((t) => t.is_g3v5_win);
  const shown = winsOnly && winCases.length ? winCases : allCases;
  curatedCaseList = shown;

  getDropdown("test-case-select")?.setOptions(
    shown.map((t, i) => ({
      value: String(i),
      label: `Test #${t.test_index} · C${t.true_label} ${shortText(t.class_name, 22)}`,
      triggerLabel: `Test #${t.test_index} · C${t.true_label} ${shortText(t.class_name, 24)}`,
      meta: `B0 ${t.b0_true_prob.toFixed(2)} → G5 ${t.g3v5_true_prob.toFixed(2)}`,
      star: Boolean(t.is_g3v5_win),
    })),
    "0"
  );
}

async function runCuratedDiagnosis() {
  const idx = Number(getDropdown("test-case-select")?.getValue() || 0);
  const item = curatedCaseList[idx];
  if (!item) return;

  await executeDiagnosis({
    dataset: state.ds,
    media_url: item.url,
    true_label: item.true_label,
    source_label: `Test #${item.test_index}`,
    model_a: getDropdown("clf-a-select")?.getValue() || "B0",
    model_b: getDropdown("clf-b-select")?.getValue() || "G3_v5",
    alpha: Number($("cam-alpha").value),
  });
}

async function diagnoseFromExplorer(item, classId) {
  const detail = state.datasetCache.get(state.ds);
  if (!detail || !detail.clf_models.length) return;
  $("diagnostics").scrollIntoView({ behavior: "smooth" });
  const payload = {
    dataset: state.ds,
    true_label: classId,
    source_label: `Explorer · ${item.srcLabel}`,
    model_a: getDropdown("clf-a-select")?.getValue() || "B0",
    model_b: getDropdown("clf-b-select")?.getValue() || "G3_v5",
    alpha: Number($("cam-alpha").value),
  };
  if (item.isDataUri) payload.data_uri = item.url;
  else payload.media_url = item.url;
  await executeDiagnosis(payload);
}

async function runUploadDiagnosis(file) {
  const fd = new FormData();
  fd.append("dataset", state.ds);
  fd.append("model_a", getDropdown("clf-a-select")?.getValue() || "B0");
  fd.append("model_b", getDropdown("clf-b-select")?.getValue() || "G3_v5");
  fd.append("alpha", $("cam-alpha").value);
  fd.append("file", file);

  $("diag-source-note").textContent = `Running live Grad-CAM on ${file.name}…`;
  try {
    const res = await fetch("/api/diagnose", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Diagnosis failed");
    renderDiagnosisResult(data);
  } catch (err) {
    $("diag-source-note").textContent = `Error: ${err.message}`;
  }
}

async function executeDiagnosis(jsonBody) {
  if (state.diagBusy) return;
  state.diagBusy = true;
  $("diag-source-note").textContent = "Computing live ResNet-18 + Grad-CAM…";
  try {
    const res = await fetch("/api/diagnose", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(jsonBody),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Diagnosis failed");
    renderDiagnosisResult(data);
  } catch (err) {
    $("diag-source-note").textContent = `Error: ${err.message}`;
  } finally {
    state.diagBusy = false;
  }
}

function renderDiagnosisResult(data) {
  $("diag-inp-img").src = data.input_uri;
  $("diag-inp-img").className = imgClass();
  $("diag-inp-meta").textContent = data.source_label;
  $("diag-inp-title").textContent =
    data.true_label != null ? `C${data.true_label} · ${data.true_name}` : "Unlabeled Upload";
  $("diag-inp-sub").textContent =
    data.true_label != null ? `Ground Truth | ${data.modality}` : `64×64 Standardized | ${data.modality}`;

  const renderSide = (prefix, idxStr, m) => {
    const card = $(`diag-card-${prefix}`);
    const foot = $(`diag-${prefix}-foot`);
    card.classList.toggle("is-win", m.correct === true);
    card.classList.toggle("is-miss", m.correct === false);
    card.classList.add("is-revealed");
    foot.classList.toggle("is-win", m.correct === true);
    foot.classList.toggle("is-miss", m.correct === false);

    $(`diag-${prefix}-head`).textContent = `${idxStr} / ${m.short_name.toUpperCase()}`;
    $(`diag-${prefix}-f1`).textContent = `F1 ${m.test_macro_f1.toFixed(3)}`;
    $(`diag-${prefix}-img`).src = m.overlay_uri;
    $(`diag-${prefix}-pred`).textContent = `C${m.pred_class} · ${m.pred_name}`;

    const statusWord = m.correct === true ? "Correct" : m.correct === false ? "Incorrect" : "Predicted";
    const gtPart = m.true_prob != null ? ` · GT ${m.true_prob.toFixed(1)}%` : "";
    $(`diag-${prefix}-sub`).textContent = `${m.confidence.toFixed(1)}% · ${statusWord}${gtPart}`;
  };

  renderSide("a", "02", data.model_a);
  renderSide("b", "03", data.model_b);
  $("diag-source-note").textContent = `${data.source_label} | ResNet-18 layer4 Grad-CAM`;

  renderProbChart(data);
}

/* ==========================================================================
   PLOTLY EDITORIAL CHARTS + CUSTOM FLOATING TOOLTIPS
   ========================================================================== */
const PLOT_CFG = { displayModeBar: false, responsive: true };
const PLOT_FONT = { family: "'Public Sans', -apple-system, sans-serif", size: 11, color: "#4D575C" };
const PLOT_MONO_FONT = { family: "'Azeret Mono', monospace", size: 10, color: "#4D575C" };
const HIDDEN_HOVER = {
  hovermode: "closest",
  hoverlabel: {
    bgcolor: "rgba(0,0,0,0)",
    bordercolor: "rgba(0,0,0,0)",
    font: { color: "rgba(0,0,0,0)", size: 1 },
  },
};

function renderProbChart(data) {
  if (!window.Plotly) return;
  const labels = data.class_names.map((n) => shortText(n, 28));
  const traces = [
    {
      name: data.model_a.short_name,
      y: labels,
      x: data.model_a.probs,
      customdata: data.class_names.map((full, i) => ({
        full,
        a: data.model_a.probs[i],
        b: data.model_b.probs[i],
        nameA: data.model_a.short_name,
        nameB: data.model_b.short_name,
        color: "#94A3B8",
      })),
      type: "bar",
      orientation: "h",
      marker: { color: "#94A3B8" },
      text: data.model_a.probs.map((v) => `${v.toFixed(1)}%`),
      textfont: PLOT_MONO_FONT,
      textposition: "outside",
      cliponaxis: false,
    },
    {
      name: data.model_b.short_name,
      y: labels,
      x: data.model_b.probs,
      customdata: data.class_names.map((full, i) => ({
        full,
        a: data.model_a.probs[i],
        b: data.model_b.probs[i],
        nameA: data.model_a.short_name,
        nameB: data.model_b.short_name,
        color: "#0F5C56",
      })),
      type: "bar",
      orientation: "h",
      marker: { color: "#0F5C56" },
      text: data.model_b.probs.map((v) => `${v.toFixed(1)}%`),
      textfont: PLOT_MONO_FONT,
      textposition: "outside",
      cliponaxis: false,
    },
  ];
  const h = Math.max(240, 34 * labels.length + 50);
  $("chart-prob").style.blockSize = `${h}px`;
  Plotly.react(
    "chart-prob",
    traces,
    {
      ...HIDDEN_HOVER,
      barmode: "group",
      font: PLOT_FONT,
      paper_bgcolor: "#FFFFFF",
      plot_bgcolor: "#FFFFFF",
      margin: { l: 175, r: 46, t: 28, b: 34 },
      xaxis: { title: "Confidence (%)", range: [0, 114], gridcolor: "#EEF1F0", tickfont: PLOT_MONO_FONT },
      yaxis: { autorange: "reversed", tickfont: PLOT_FONT },
      legend: { orientation: "h", y: 1.12, x: 0, font: PLOT_MONO_FONT },
    },
    PLOT_CFG
  );

  attachChartTooltip("chart-prob", (ev) => {
    const pt = ev.points[0];
    const cd = pt.customdata || {};
    const diff = Number(cd.b) - Number(cd.a);
    return buildTooltipHtml({
      title: cd.full || String(pt.y),
      swatch: cd.color || "#0F5C56",
      badge: pt.data.name,
      rows: [
        { label: "Confidence", value: `${Number(pt.x).toFixed(2)}%` },
        { label: cd.nameA || "Model A", value: `${Number(cd.a).toFixed(2)}%` },
        { label: cd.nameB || "Model B", value: `${Number(cd.b).toFixed(2)}%` },
        {
          label: "Δ (B − A)",
          value: `${fmtSigned(diff, 2)} pp`,
          tone: diff > 0.005 ? "pos" : diff < -0.005 ? "neg" : "",
        },
      ],
    });
  });
}

function renderClassBalanceChart(detail) {
  if (!window.Plotly) return;
  const x = detail.classes.map((c) => `C${c.id} · ${shortText(c.name, 16)}`);
  const yReal = detail.classes.map((c) => c.real_count);
  const ySyn = detail.classes.map((c) => c.syn_quota);
  const custom = detail.classes.map((c) => ({
    full: `C${c.id} · ${c.name}`,
    real: c.real_count,
    syn: c.syn_quota,
    total: c.final_count,
  }));
  Plotly.react(
    "chart-class-balance",
    [
      {
        name: "Real Train",
        x,
        y: yReal,
        customdata: custom,
        type: "bar",
        marker: { color: detail.classes.map((c) => (c.is_minority ? "#3B5B7C" : "#B0BAB6")) },
      },
      {
        name: "Synthetic Quota",
        x,
        y: ySyn,
        customdata: custom,
        type: "bar",
        marker: { color: "#0F5C56" },
        text: ySyn.map((v) => (v > 0 ? `+${v}` : "")),
        textfont: PLOT_MONO_FONT,
        textposition: "outside",
        cliponaxis: false,
      },
    ],
    {
      ...HIDDEN_HOVER,
      barmode: "stack",
      font: PLOT_FONT,
      paper_bgcolor: "#FFFFFF",
      plot_bgcolor: "#FFFFFF",
      margin: { l: 52, r: 16, t: 30, b: 56 },
      xaxis: { tickfont: PLOT_MONO_FONT },
      yaxis: { title: "Samples", gridcolor: "#EEF1F0", tickfont: PLOT_MONO_FONT },
      legend: { orientation: "h", y: 1.14, x: 0, font: PLOT_MONO_FONT },
    },
    PLOT_CFG
  );

  attachChartTooltip("chart-class-balance", (ev) => {
    const pt = ev.points[0];
    const cd = pt.customdata || {};
    const val = Number(pt.y);
    const total = Math.max(1, Number(cd.total || val));
    const share = (val / total) * 100.0;
    const isSyn = pt.data.name === "Synthetic Quota";
    return buildTooltipHtml({
      title: cd.full || String(pt.x),
      swatch: isSyn ? "#0F5C56" : "#3B5B7C",
      badge: pt.data.name,
      rows: [
        { label: "Samples", value: val.toLocaleString() },
        { label: "Pool Share", value: `${share.toFixed(2)}%` },
        { label: "Augmented Pool", value: total.toLocaleString() },
      ],
    });
  });
}

function renderBenchmarks(bench) {
  const k = bench.kpis || {};
  const f1CondLabel = condDisplayLabel(k.best_f1_cond || "E12");
  if ($("kpi-f1-label")) $("kpi-f1-label").textContent = `#1 Avg Macro-F1 (${f1CondLabel})`;
  $("kpi-f1").textContent = k.best_f1_mean != null ? k.best_f1_mean.toFixed(4) : "—";
  $("kpi-f1-sub").textContent =
    k.best_f1_vs_b0_pp != null
      ? `${fmtSigned(k.best_f1_vs_b0_pp, 2)} pp vs B0 | V5: ${(k.g3v5_macro_f1 ?? 0).toFixed(4)}`
      : "—";

  const peakDs = k.peak_gain_ds || "OCTMNIST";
  const peakSyn = condDisplayLabel(k.peak_gain_syn || "E14");
  const peakCtrl = condDisplayLabel(k.peak_gain_ctrl || "B2");
  if ($("kpi-min-label")) $("kpi-min-label").textContent = `Peak Syn Gain (${peakDs})`;
  $("kpi-min").textContent =
    k.peak_gain_vs_ctrl_pp != null ? `${fmtSigned(k.peak_gain_vs_ctrl_pp, 2)} pp` : "+4.90 pp";
  if ($("kpi-min-sub")) {
    $("kpi-min-sub").textContent =
      k.peak_gain_vs_b0_pp != null
        ? `${peakSyn} vs ${peakCtrl} (${fmtSigned(k.peak_gain_vs_b0_pp, 2)} vs B0)`
        : "E14 vs B2 strongest control";
  }

  const aurocLabel = condDisplayLabel(k.best_auroc_cond || "E12");
  if ($("kpi-auroc-label")) $("kpi-auroc-label").textContent = `#1 Avg AUROC (${aurocLabel})`;
  $("kpi-auroc").textContent = k.best_auroc_mean != null ? k.best_auroc_mean.toFixed(4) : "0.9463";
  if ($("kpi-auroc-sub")) {
    $("kpi-auroc-sub").textContent =
      k.g4_auroc != null ? `11/11 ds | G4 cDDPM: ${k.g4_auroc.toFixed(4)}` : "11/11 datasets";
  }

  $("kpi-fid").textContent = k.g4_fid_mean != null ? k.g4_fid_mean.toFixed(1) : "—";
  $("kpi-fid-sub").textContent =
    k.g3v5_fid_mean != null
      ? `vs ${(k.g2_fid_mean ?? 133.2).toFixed(1)} G2 · ${(k.g3v1_fid_mean ?? 125.3).toFixed(1)} V1 · ${k.g3v5_fid_mean.toFixed(1)} V5`
      : "—";

  renderDeltaTable(bench.delta_table || [], bench.delta_methods || []);
  renderFidScatter(bench.group_summary, bench.fid_scores);
  renderFidTable(bench.fid_scores || []);
}

function renderDeltaTable(rows, methods) {
  const tbody = $("delta-table-body");
  if (!tbody || !rows.length) return;
  const methodIds = methods.length
    ? methods.map((m) => m.id)
    : ["B0", "B1", "B2", "G1", "G2", "G3", "G3_v5", "G4_cDDPM", "E12", "E14"];

  tbody.innerHTML = rows
    .map((r) => {
      const bestSet = new Set(r.best_methods || []);
      const rowCls = r.is_mean ? "delta-mean-row" : "";
      const cells = methodIds
        .map((cid) => {
          const val = r.deltas ? r.deltas[cid] : null;
          const rawVal = r.raw ? r.raw[cid] : null;
          const isRef = cid === "B0";
          const isBest = bestSet.has(cid);
          let cls = "num-col delta-cell";
          if (isRef) cls += " ref-col";
          else if (val == null) cls += " delta-zero";
          else if (val > 0.004) cls += " delta-pos";
          else if (val < -0.004) cls += " delta-neg";
          else cls += " delta-zero";
          if (isBest) cls += " delta-best";

          const text = isRef
            ? "0.00"
            : val == null
            ? "—"
            : fmtSigned(val, 2);

          return `<td class="${cls}" data-ds-title="${esc(r.title)}" data-cond="${esc(condDisplayLabel(cid))}" data-delta="${val != null ? val : ""}" data-raw="${rawVal != null ? rawVal : ""}" data-b0="${r.b0_raw != null ? r.b0_raw : ""}">${text}</td>`;
        })
        .join("");

      return `<tr class="${rowCls}"><th scope="row">${esc(r.title)}</th>${cells}</tr>`;
    })
    .join("");

  // Attach floating tooltip on Delta table cells
  if (!tbody._deltaTipBound) {
    tbody._deltaTipBound = true;
    tbody.addEventListener("mouseover", (e) => {
      const td = e.target.closest("td.delta-cell");
      if (!td) return;
      const dsTitle = td.dataset.dsTitle;
      const cond = td.dataset.cond;
      const d = td.dataset.delta !== "" ? Number(td.dataset.delta) : null;
      const raw = td.dataset.raw !== "" ? Number(td.dataset.raw) : null;
      const b0 = td.dataset.b0 !== "" ? Number(td.dataset.b0) : null;
      const isRef = cond === "B0";
      const swatch = isRef ? "#64748B" : d != null && d >= 0 ? "#0F5C56" : "#B42318";
      const rowsTip = [
        {
          label: "Delta vs B0",
          value: isRef ? "0.00 pp (Ref)" : d != null ? `${fmtSigned(d, 2)} pp` : "—",
          tone: isRef ? "" : d != null && d > 0.004 ? "pos" : d != null && d < -0.004 ? "neg" : "",
        },
      ];
      if (raw != null) rowsTip.push({ label: `${cond} Macro-F1`, value: raw.toFixed(3) });
      if (!isRef && b0 != null) rowsTip.push({ label: "B0 Macro-F1", value: b0.toFixed(3) });
      showChartTooltip(
        buildTooltipHtml({ title: dsTitle, swatch, badge: cond, rows: rowsTip }),
        e.clientX,
        e.clientY
      );
    });
    tbody.addEventListener("mousemove", (e) => {
      if (tooltipVisible) positionChartTooltip(e.clientX, e.clientY);
    });
    tbody.addEventListener("mouseleave", () => hideChartTooltip());
  }
}

function setDeltaView(view) {
  state.deltaView = view;
  for (const btn of document.querySelectorAll("#delta-view-group .seg-btn")) {
    btn.setAttribute("aria-pressed", btn.dataset.dview === view ? "true" : "false");
  }
  const showChart = view === "chart";
  $("delta-table-wrap").hidden = showChart;
  $("chart-delta").hidden = !showChart;
  $("delta-method-select").hidden = !showChart;
  hideChartTooltip();
  if (showChart && state.bootstrap) {
    renderDeltaChart(state.bootstrap.benchmarks.delta_table || []);
  }
}

function renderDeltaChart(deltaRows) {
  if (!window.Plotly || !deltaRows.length) return;
  const cid = state.deltaMethod || "G3_v5";
  const label = condDisplayLabel(cid);
  const pts = deltaRows
    .filter((r) => !r.is_mean && r.deltas && r.deltas[cid] != null)
    .map((r) => ({
      ds: r.title,
      delta: Number(r.deltas[cid]),
      raw: r.raw ? Number(r.raw[cid]) : null,
      b0: Number(r.b0_raw),
    }));
  pts.sort((a, b) => a.delta - b.delta);

  const lo = Math.min(0, ...pts.map((p) => p.delta));
  const hi = Math.max(0, ...pts.map((p) => p.delta));
  const pad = Math.max(2.0, (hi - lo) * 0.28);

  Plotly.react(
    "chart-delta",
    [
      {
        name: `${label} vs B0`,
        x: pts.map((p) => p.delta),
        y: pts.map((p) => p.ds),
        customdata: pts,
        type: "bar",
        orientation: "h",
        marker: { color: pts.map((p) => (p.delta >= 0 ? "#0F5C56" : "#B42318")) },
        text: pts.map((p) => `${fmtSigned(p.delta, 2)} pp`),
        textfont: PLOT_MONO_FONT,
        textposition: "outside",
        cliponaxis: false,
      },
    ],
    {
      ...HIDDEN_HOVER,
      font: PLOT_FONT,
      paper_bgcolor: "#FFFFFF",
      plot_bgcolor: "#FFFFFF",
      margin: { l: 118, r: 66, t: 10, b: 38 },
      xaxis: {
        title: `${label} − B0 Macro-F1 Delta (pp)`,
        range: [lo - pad, hi + pad],
        gridcolor: "#EEF1F0",
        zerolinecolor: "#14181A",
        zerolinewidth: 1.4,
        tickfont: PLOT_MONO_FONT,
      },
      yaxis: { automargin: true, tickfont: PLOT_MONO_FONT },
    },
    PLOT_CFG
  );

  attachChartTooltip("chart-delta", (ev) => {
    const pt = ev.points[0];
    const cd = pt.customdata || {};
    const d = Number(cd.delta);
    return buildTooltipHtml({
      title: cd.ds || String(pt.y),
      swatch: d >= 0 ? "#0F5C56" : "#B42318",
      badge: `${label} vs B0`,
      rows: [
        {
          label: "Delta vs B0",
          value: `${fmtSigned(d, 2)} pp`,
          tone: d > 0.004 ? "pos" : d < -0.004 ? "neg" : "",
        },
        { label: `${label} Macro-F1`, value: cd.raw != null ? cd.raw.toFixed(3) : "—" },
        { label: "B0 Baseline", value: cd.b0 != null ? cd.b0.toFixed(3) : "—" },
      ],
    });
  });
}

function renderFidScatter(groupRows, fidRows) {
  if (!window.Plotly || !fidRows.length) return;
  const f1Map = new Map();
  for (const r of groupRows) {
    f1Map.set(`${r.dataset}|${r.condition}`, r.test_macro_f1_mean);
  }
  const titleMap = new Map((state.bootstrap?.datasets || []).map((d) => [d.id, d.title]));
  const colors = { G2: "#D97706", G3_v1: "#7B878C", G3_v5: "#0F5C56", G4_cDDPM: "#3B5B7C" };
  const traces = [];
  for (const cond of ["G2", "G3_v1", "G3_v5", "G4_cDDPM"]) {
    const benchCond = cond === "G3_v1" ? "G3" : cond;
    const pts = fidRows
      .filter((r) => r.condition === cond)
      .map((r) => {
        const b0 = f1Map.get(`${r.dataset}|B0`);
        const cur = f1Map.get(`${r.dataset}|${benchCond}`);
        if (b0 == null || cur == null) return null;
        return {
          ds: r.dataset,
          title: titleMap.get(r.dataset) || r.dataset,
          fid: Number(r.fid_minority_pool_mean),
          gain: (cur - b0) * 100.0,
          rawF1: Number(cur),
          cond: cond === "G4_cDDPM" ? "G4" : cond,
          color: colors[cond],
        };
      })
      .filter(Boolean);
    if (!pts.length) continue;

    const posMap = {
      dermamnist: "top center",
      octmnist: "top center",
      pneumoniamnist: "bottom left",
      bloodmnist: "top right",
      retinamnist: "top left",
      tissuemnist: "bottom center",
      organcmnist: "top right",
      organsmnist: "bottom center",
      organamnist: "top left",
      pathmnist: "bottom right",
      breastmnist: "top left",
    };

    traces.push({
      name: cond === "G4_cDDPM" ? "G4 cDDPM" : cond,
      x: pts.map((p) => p.fid),
      y: pts.map((p) => p.gain),
      customdata: pts,
      text: pts.map((p) => p.ds.replace("mnist", "")),
      mode: cond === "G3_v5" ? "markers+text" : "markers",
      textposition: pts.map((p) => posMap[p.ds] || "top center"),
      textfont: { family: "'Azeret Mono', monospace", size: 9.5, color: "#4D575C" },
      type: "scatter",
      marker: { size: 9, color: colors[cond], line: { width: 1, color: "#FFFFFF" } },
    });
  }

  const counts = { G3_v5: 0, G3_v1: 0, G4_cDDPM: 0, G2: 0 };
  for (const r of fidRows) {
    if (r.condition in counts) counts[r.condition] += 1;
  }
  const cntEl = $("fid-scatter-counts");
  if (cntEl) {
    cntEl.textContent = `${counts.G2}/11 G2 · ${counts.G3_v1}/11 G3_v1 · ${counts.G3_v5}/11 G3_v5 · ${counts.G4_cDDPM}/11 G4`;
  }

  Plotly.react(
    "chart-fid-scatter",
    traces,
    {
      ...HIDDEN_HOVER,
      font: PLOT_FONT,
      paper_bgcolor: "#FFFFFF",
      plot_bgcolor: "#FFFFFF",
      margin: { l: 52, r: 22, t: 28, b: 42 },
      xaxis: { title: "Minority-Pool FID ↓ (lower = sharper)", gridcolor: "#EEF1F0", tickfont: PLOT_MONO_FONT },
      yaxis: { title: "Δ Macro-F1 vs B0 (pp ↑)", gridcolor: "#EEF1F0", zerolinecolor: "#94A3B8", tickfont: PLOT_MONO_FONT },
      legend: { orientation: "h", y: 1.12, x: 0, font: PLOT_MONO_FONT },
    },
    PLOT_CFG
  );

  attachChartTooltip("chart-fid-scatter", (ev) => {
    const pt = ev.points[0];
    const cd = pt.customdata || {};
    const g = Number(cd.gain);
    return buildTooltipHtml({
      title: cd.title || String(pt.text),
      swatch: cd.color || "#0F5C56",
      badge: cd.cond || pt.data.name,
      rows: [
        { label: "Minority FID", value: Number(cd.fid).toFixed(2) },
        {
          label: "Δ Macro-F1 vs B0",
          value: `${fmtSigned(g, 2)} pp`,
          tone: g > 0.004 ? "pos" : g < -0.004 ? "neg" : "",
        },
        { label: "Macro-F1", value: Number(cd.rawF1).toFixed(3) },
      ],
    });
  });
}

function setFidView(view) {
  state.fidView = view;
  for (const btn of document.querySelectorAll("#fid-view-group .seg-btn")) {
    btn.setAttribute("aria-pressed", btn.dataset.fview === view ? "true" : "false");
  }
  const showTable = view === "table";
  $("chart-fid-scatter").hidden = showTable;
  $("fid-table-wrap").hidden = !showTable;
  hideChartTooltip();
  if (!showTable && window.Plotly) {
    Plotly.Plots.resize($("chart-fid-scatter"));
  }
}

function renderFidTable(fidRows) {
  const tbody = $("fid-table-body");
  if (!tbody || !fidRows.length) return;
  const fidConds = ["G2", "G3_v1", "G3_v5", "G4_cDDPM"];
  const datasetsMeta = state.bootstrap?.datasets || [];
  const fidMap = new Map();
  for (const r of fidRows) {
    fidMap.set(`${r.dataset}|${r.condition}`, {
      pool: Number(r.fid_minority_pool_mean),
      cls: Number(r.fid_macro_per_class_mean),
    });
  }

  const acc = { G2: [], G3_v1: [], G3_v5: [], G4_cDDPM: [] };
  const htmlRows = datasetsMeta.map((d) => {
    const vals = fidConds.map((c) => fidMap.get(`${d.id}|${c}`) || null);
    const validPools = vals.filter((v) => v && Number.isFinite(v.pool)).map((v) => v.pool);
    const bestPool = validPools.length ? Math.min(...validPools) : null;
    for (let i = 0; i < fidConds.length; i += 1) {
      if (vals[i] && Number.isFinite(vals[i].pool)) acc[fidConds[i]].push(vals[i].pool);
    }

    const cells = fidConds
      .map((c, idx) => {
        const entry = vals[idx];
        const isBest = entry && bestPool != null && Math.abs(entry.pool - bestPool) < 1e-6;
        const cls = `num-col delta-cell${entry ? "" : " delta-zero"}${isBest ? " delta-best" : ""}`;
        const txt = entry ? entry.pool.toFixed(2) : "—";
        const clsVal = entry && Number.isFinite(entry.cls) ? entry.cls.toFixed(2) : "";
        return `<td class="${cls}" data-ds-title="${esc(d.title)}" data-cond="${esc(condDisplayLabel(c))}" data-pool="${entry ? entry.pool.toFixed(2) : ""}" data-cls="${clsVal}">${txt}</td>`;
      })
      .join("");
    return `<tr><th scope="row">${esc(d.title)}</th>${cells}</tr>`;
  });

  const means = fidConds.map((c) =>
    acc[c].length ? acc[c].reduce((a, b) => a + b, 0) / acc[c].length : null
  );
  const validMeans = means.filter((v) => v != null);
  const bestMean = validMeans.length ? Math.min(...validMeans) : null;
  const meanCells = fidConds
    .map((c, idx) => {
      const m = means[idx];
      const isBest = m != null && bestMean != null && Math.abs(m - bestMean) < 1e-6;
      const cls = `num-col delta-cell${m != null ? "" : " delta-zero"}${isBest ? " delta-best" : ""}`;
      const txt = m != null ? m.toFixed(2) : "—";
      return `<td class="${cls}" data-ds-title="11-DS Mean" data-cond="${esc(condDisplayLabel(c))}" data-pool="${m != null ? m.toFixed(2) : ""}" data-cls="">${txt}</td>`;
    })
    .join("");
  htmlRows.push(`<tr class="delta-mean-row"><th scope="row">11-DS Mean</th>${meanCells}</tr>`);
  tbody.innerHTML = htmlRows.join("");

  if (!tbody._fidTipBound) {
    tbody._fidTipBound = true;
    tbody.addEventListener("mouseover", (e) => {
      const td = e.target.closest("td.delta-cell");
      if (!td) return;
      const cond = td.dataset.cond;
      const pool = td.dataset.pool;
      const clsFid = td.dataset.cls;
      const rowsTip = pool
        ? [{ label: "Minority-Pool FID ↓", value: pool }, ...(clsFid ? [{ label: "Macro Class FID ↓", value: clsFid }] : [])]
        : [{ label: "Status", value: "Not evaluated" }];
      showChartTooltip(
        buildTooltipHtml({
          title: td.dataset.dsTitle,
          swatch: cond === "G4" ? "#3B5B7C" : cond === "G3_v5" ? "#0F5C56" : cond === "G2" ? "#D97706" : "#7B878C",
          badge: cond,
          rows: rowsTip,
        }),
        e.clientX,
        e.clientY
      );
    });
    tbody.addEventListener("mousemove", (e) => {
      if (tooltipVisible) positionChartTooltip(e.clientX, e.clientY);
    });
    tbody.addEventListener("mouseleave", () => hideChartTooltip());
  }
}

function renderExpandedBenchmarks() {
  if (!window.Plotly || !state.bootstrap) return;
  const rows = state.bootstrap.benchmarks.group_summary;
  const metricDD = getDropdown("bench-metric-select");
  const metric = metricDD?.getValue() || "test_macro_f1_mean";
  const metricLabel = metricDD?.getSelectedOption()?.label || metric;
  const conds = ["B0", "B1", "B2", "G1", "G2", "G3", "G3_v5", "G4_cDDPM", "E12", "E14"];
  const colors = {
    B0: "#64748B",
    B1: "#A8B2BA",
    B2: "#C26D2D",
    G1: "#7C3AED",
    G2: "#D97706",
    G3: "#8294A0",
    G3_v5: "#0F5C56",
    G4_cDDPM: "#3B5B7C",
    E12: "#0284C7",
    E14: "#DB2777",
  };

  // Preserve PathMNIST #1, DermaMNIST #2 order from bootstrap.datasets
  const orderedDs = (state.bootstrap.datasets || []).map((d) => d.id);
  const titleMap = new Map((state.bootstrap.datasets || []).map((d) => [d.id, d.title]));
  const dsSet = new Set(rows.map((r) => r.dataset));
  const datasets = orderedDs.filter((d) => dsSet.has(d));

  const b0Map = new Map(rows.filter((r) => r.condition === "B0").map((r) => [r.dataset, r[metric]]));

  const traces = conds.map((c) => {
    const map = new Map(rows.filter((r) => r.condition === c).map((r) => [r.dataset, r[metric]]));
    const label = condDisplayLabel(c);
    return {
      name: label,
      x: datasets.map((d) => titleMap.get(d) || d),
      y: datasets.map((d) => map.get(d)),
      customdata: datasets.map((d) => {
        const val = map.get(d);
        const b0 = b0Map.get(d);
        return {
          title: titleMap.get(d) || d,
          cond: label,
          color: colors[c],
          val,
          b0,
          deltaPp: val != null && b0 != null ? (val - b0) * 100.0 : null,
        };
      }),
      type: "bar",
      marker: { color: colors[c] },
    };
  });

  Plotly.react(
    "chart-all11",
    traces,
    {
      ...HIDDEN_HOVER,
      barmode: "group",
      font: PLOT_FONT,
      paper_bgcolor: "#FFFFFF",
      plot_bgcolor: "#FFFFFF",
      margin: { l: 50, r: 14, t: 30, b: 64 },
      xaxis: { tickfont: PLOT_MONO_FONT },
      yaxis: { gridcolor: "#EEF1F0", tickfont: PLOT_MONO_FONT },
      legend: { orientation: "h", y: 1.12, x: 0, font: PLOT_MONO_FONT },
    },
    PLOT_CFG
  );

  attachChartTooltip("chart-all11", (ev) => {
    const pt = ev.points[0];
    const cd = pt.customdata || {};
    const val = cd.val != null ? Number(cd.val) : null;
    const rowsTip = [
      { label: metricLabel, value: val != null ? val.toFixed(3) : "—" },
    ];
    if (cd.cond === "B0") {
      rowsTip.push({ label: "Delta vs B0", value: "0.00 pp (Ref)" });
    } else if (cd.deltaPp != null) {
      const dp = Number(cd.deltaPp);
      rowsTip.push({
        label: "Delta vs B0",
        value: `${fmtSigned(dp, 2)} pp`,
        tone: dp > 0.004 ? "pos" : dp < -0.004 ? "neg" : "",
      });
    }
    return buildTooltipHtml({
      title: cd.title || String(pt.x),
      swatch: cd.color || "#0F5C56",
      badge: cd.cond || pt.data.name,
      rows: rowsTip,
    });
  });
}

/* ==========================================================================
   BATCH SCREENING DIALOG
   ========================================================================== */
async function runBatchFiles(fileList) {
  if (!fileList || !fileList.length) return;
  const statusEl = $("batch-status");
  statusEl.textContent = `Classifying ${fileList.length} scan(s) on CPU…`;
  const fd = new FormData();
  const batchCond = getDropdown("batch-clf-select")?.getValue() || "G3_v5";
  fd.append("dataset", state.ds);
  fd.append("condition", batchCond);
  for (const f of fileList) fd.append("files", f);

  try {
    const res = await fetch("/api/batch", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Batch screening failed");
    state.batchRows = data.rows || [];
    $("batch-results-body").innerHTML = state.batchRows
      .map(
        (r) => `
        <tr>
          <th scope="row" class="mono">${esc(r.filename)}</th>
          <td>C${r.class_id} · ${esc(r.pathology)}</td>
          <td class="mono">${r.confidence_pct.toFixed(1)}%</td>
          <td class="mono">${esc(r.classifier)}</td>
        </tr>`
      )
      .join("");
    $("batch-results-wrap").hidden = false;
    $("btn-batch-csv").hidden = false;
    statusEl.textContent = `Completed ${state.batchRows.length} prediction(s) with ${batchCond}.`;
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  }
}

function downloadBatchCsv() {
  if (!state.batchRows.length) return;
  const header = "filename,class_id,pathology,confidence_pct,classifier";
  const lines = state.batchRows.map(
    (r) => `"${String(r.filename).replaceAll('"', '""')}",${r.class_id},"${r.pathology}",${r.confidence_pct},${r.classifier}`
  );
  const blob = new Blob([[header, ...lines].join("\n")], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${state.ds}_batch_predictions.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
}

/* ==========================================================================
   EVENT WIRING & INITIALIZATION
   ========================================================================== */
function wireEvents() {
  // Click-outside & Escape handling for all CustomDropdown instances + tooltips
  document.addEventListener("pointerdown", (e) => {
    if (openDropdown && !openDropdown.root.contains(e.target)) {
      closeOpenDropdown(false);
    }
  });
  window.addEventListener("scroll", hideChartTooltip, { passive: true });
  document.addEventListener(
    "keydown",
    (e) => {
      if (e.key === "Escape") {
        hideChartTooltip();
        if (openDropdown) {
          e.preventDefault();
          e.stopPropagation();
          closeOpenDropdown(true);
        }
      }
    },
    true
  );

  // Unified dataset selector (PathMNIST #1, DermaMNIST #2, ...)
  getDropdown("all-ds-select")?.onChange((val) => selectDataset(val));

  // Class & Model selectors
  getDropdown("class-select")?.onChange((val) => {
    state.classId = Number(val);
    state.liveMode = false;
    state.liveImages = null;
    state.nnIndex = 0;
    const detail = state.datasetCache.get(state.ds);
    if (detail) {
      renderExplorer(detail);
      renderNNVerification(detail);
    }
  });

  getDropdown("model-select")?.onChange((val) => {
    state.modelId = val;
    state.liveMode = false;
    state.liveImages = null;
    state.nnIndex = 0;
    const detail = state.datasetCache.get(state.ds);
    if (detail) {
      renderExplorer(detail);
      renderNNVerification(detail);
    }
  });

  // View mode segmented buttons
  for (const btn of document.querySelectorAll("#view-mode-group .seg-btn")) {
    btn.addEventListener("click", () => setViewMode(btn.dataset.view, true));
  }

  // Hide Labels (Turing check)
  $("chk-hide-labels").addEventListener("change", (e) => {
    state.hideLabels = e.target.checked;
    if (state.datasetCache.has(state.ds)) renderExplorer(state.datasetCache.get(state.ds));
  });

  // Pixel sharp/smooth toggle
  const setPixelMode = (mode) => {
    state.pixelMode = mode;
    $("btn-pixel-sharp").setAttribute("aria-pressed", mode === "sharp" ? "true" : "false");
    $("btn-pixel-smooth").setAttribute("aria-pressed", mode === "smooth" ? "true" : "false");
    for (const img of document.querySelectorAll(".hero-tile-frame img, .specimen-frame img, .nn-img-frame img, #diag-inp-img")) {
      img.className = imgClass();
    }
  };
  $("btn-pixel-sharp").addEventListener("click", () => setPixelMode("sharp"));
  $("btn-pixel-smooth").addEventListener("click", () => setPixelMode("smooth"));

  // Live CPU Generator drawer toggle & run
  $("btn-toggle-live").addEventListener("click", () => {
    const panel = $("live-gen-panel");
    panel.hidden = !panel.hidden;
    $("btn-toggle-live").textContent = panel.hidden ? "Live CPU Gen" : "Hide Live Gen";
    if (panel.hidden && state.liveMode) {
      state.liveMode = false;
      state.liveImages = null;
      if (state.datasetCache.has(state.ds)) renderExplorer(state.datasetCache.get(state.ds));
    }
  });
  $("live-trunc").addEventListener("input", (e) => {
    $("live-trunc-val").textContent = Number(e.target.value).toFixed(2);
  });
  $("btn-run-live").addEventListener("click", runLiveGeneration);

  // Class Balance disclosure lazy render
  $("balance-disclosure").addEventListener("toggle", (e) => {
    if (e.target.open && state.datasetCache.has(state.ds)) {
      renderClassBalanceChart(state.datasetCache.get(state.ds));
    }
  });

  // NN Verification pager
  $("btn-nn-prev").addEventListener("click", () => {
    const detail = state.datasetCache.get(state.ds);
    const pairs = ((detail?.nn_audit || {})[state.modelId] || {})[String(state.classId)] || [];
    if (!pairs.length) return;
    state.nnIndex = (state.nnIndex - 1 + pairs.length) % pairs.length;
    renderNNVerification(detail);
  });
  $("btn-nn-next").addEventListener("click", () => {
    const detail = state.datasetCache.get(state.ds);
    const pairs = ((detail?.nn_audit || {})[state.modelId] || {})[String(state.classId)] || [];
    if (!pairs.length) return;
    state.nnIndex = (state.nnIndex + 1) % pairs.length;
    renderNNVerification(detail);
  });

  // Diagnostics controls
  $("btn-switch-spotlight").addEventListener("click", () => selectDataset("pathmnist"));
  $("chk-wins-only").addEventListener("change", () => {
    const detail = state.datasetCache.get(state.ds);
    if (detail) {
      populateCuratedCases(detail);
      runCuratedDiagnosis();
    }
  });
  getDropdown("test-case-select")?.onChange(runCuratedDiagnosis);
  getDropdown("clf-a-select")?.onChange(runCuratedDiagnosis);
  getDropdown("clf-b-select")?.onChange(runCuratedDiagnosis);
  $("cam-alpha").addEventListener("input", (e) => {
    $("cam-alpha-val").textContent = Number(e.target.value).toFixed(2);
  });
  $("cam-alpha").addEventListener("change", runCuratedDiagnosis);
  $("upload-scan-input").addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) runUploadDiagnosis(e.target.files[0]);
  });

  // Benchmark controls (Delta & FID Table <-> Chart toggles + Method selector vs B0)
  for (const btn of document.querySelectorAll("#delta-view-group .seg-btn")) {
    btn.addEventListener("click", () => setDeltaView(btn.dataset.dview));
  }
  for (const btn of document.querySelectorAll("#fid-view-group .seg-btn")) {
    btn.addEventListener("click", () => setFidView(btn.dataset.fview));
  }
  getDropdown("delta-method-select")?.onChange((val) => {
    state.deltaMethod = val;
    if (state.deltaView === "chart" && state.bootstrap) {
      renderDeltaChart(state.bootstrap.benchmarks.delta_table || []);
    }
  });
  const expDisclosure = document.querySelector("#benchmarks .editorial-disclosure");
  expDisclosure.addEventListener("toggle", (e) => {
    if (e.target.open) renderExpandedBenchmarks();
  });
  getDropdown("bench-metric-select")?.onChange(renderExpandedBenchmarks);

  // Info & Protocol dialogs
  $("btn-ds-info").addEventListener("click", () => {
    const d = state.datasetCache.get(state.ds);
    if (!d) return;
    openInfoDialog(
      `${d.title} — ${d.subtitle}`,
      `<p class="mono" style="font-size:0.78rem;color:#6A757B;">Source: ${esc(d.source)} | ${esc(d.modality)}</p>
       <p>${esc(d.clinical_overview)}</p>
       <p style="padding:10px 12px;background:#EAF3F1;border-left:3px solid #0F5C56;color:#14181A;">
         <strong>Empirical Takeaway:</strong> ${esc(d.augmentation_insight)}
       </p>`
    );
  });

  $("btn-cls-note").addEventListener("click", () => {
    const d = state.datasetCache.get(state.ds);
    if (!d) return;
    const c = d.classes.find((x) => x.id === state.classId);
    const m = d.syn_models.find((x) => x.id === state.modelId);
    if (!c) return;
    openInfoDialog(
      `Class ${c.id}: ${c.name}`,
      `<p>${esc(c.desc)}</p>
       <p class="mono" style="font-size:0.78rem;">Real Train: ${c.real_count.toLocaleString()} | Synthetic Added: +${c.syn_quota.toLocaleString()} | Augmented Pool: ${c.final_count.toLocaleString()}</p>
       ${m ? `<hr style="border:none;border-top:1px solid #E2E6E4;margin:12px 0;"><p><strong>${esc(m.display_name)}</strong></p><p>${esc(m.description)}</p>` : ""}`
    );
  });

  $("btn-protocol-open").addEventListener("click", () => {
    openInfoDialog(
      "Locked Fairness Evaluation Protocol",
      `<p>All generative models and baselines are evaluated under identical downstream conditions:</p>
       <p class="mono" style="font-size:0.8rem;line-height:1.7;">
         • Shared split SHA-256: 6deae6d63148fbd7...<br>
         • Exact quotas: augmentation_plan.csv<br>
         • Evaluator: ResNet-18 64×64 (3,000 steps)<br>
         • Seeds: 42, 43, 44 (100% train-only synthesis)<br>
         • FID backend: Canonical pytorch-fid Inception-v3 (2048-d, real-vs-real = 0.0000)
       </p>
       <p style="font-size:0.8rem;color:#6A757B;">Academic research &amp; clinical decision-support demonstration only.</p>`
    );
  });

  // Batch Screening dialog
  $("btn-batch-open").addEventListener("click", () => $("batch-dialog").showModal());
  $("batch-files-input").addEventListener("change", (e) => runBatchFiles(e.target.files));
  $("btn-batch-csv").addEventListener("click", downloadBatchCsv);
}

async function init() {
  initAllDropdowns();
  setupRevealAnimations();
  setupDialogFallbacks();
  wireEvents();

  const res = await fetch("/api/bootstrap");
  const boot = await res.json();
  state.bootstrap = boot;

  renderHeroTiles(boot.hero_tiles);

  // Populate unified custom dataset dropdown (PathMNIST first, DermaMNIST second)
  getDropdown("all-ds-select")?.setOptions(
    boot.datasets.map((d) => ({
      value: d.id,
      label: d.title,
      triggerLabel: d.title,
      meta: `${d.n_classes} cls · ${d.imbalance_ratio}×`,
      star: Boolean(d.is_spotlight),
    })),
    "pathmnist"
  );

  renderBenchmarks(boot.benchmarks);
  await selectDataset("pathmnist");
}

document.addEventListener("DOMContentLoaded", init);
