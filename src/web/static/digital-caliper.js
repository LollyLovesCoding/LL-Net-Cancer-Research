"use strict";

const STEP_DURATION_MS = 1000;

document.querySelectorAll("[data-digital-caliper]").forEach((panel) => {
  const button = panel.querySelector("[data-analysis-button]");
  const buttonLabels = {
    ready: panel.querySelectorAll("[data-analysis-label]"),
    running: panel.querySelectorAll("[data-analysis-running]"),
    replay: panel.querySelectorAll("[data-analysis-replay]"),
  };
  const buttonSpinner = panel.querySelector("[data-analysis-spinner]");
  const results = panel.querySelector("[data-analysis-content]");
  const image = panel.querySelector(".caliper-image");
  const frameLoading = panel.querySelector("[data-frame-loading]");
  const imageError = panel.querySelector("[data-caliper-image-error]");
  const status = panel.querySelector("[data-caliper-status]");
  const error = panel.querySelector("[data-caliper-error]");
  const dataPanel = panel.querySelector("[data-caliper-data]");
  const result = panel.querySelector("[data-caliper-result]");
  const frameCount = Number(panel.dataset.frameCount);
  const frameUrlTemplate = panel.dataset.frameUrlTemplate;
  let running = false;

  function delay(durationMs = STEP_DURATION_MS) {
    return new Promise((resolve) => window.setTimeout(resolve, durationMs));
  }

  function frameUrl(frameNumber) {
    const filename = `frame_${String(frameNumber).padStart(3, "0")}.png`;
    const framePattern = /frame_\d{3}\.png(?=\?|$)/;
    if (!framePattern.test(frameUrlTemplate)) {
      throw new Error("Invalid digital-caliper frame URL template.");
    }
    return frameUrlTemplate.replace(framePattern, filename);
  }

  function preloadFrame(url) {
    return new Promise((resolve, reject) => {
      const preloaded = new Image();
      preloaded.addEventListener("load", () => resolve(url), { once: true });
      preloaded.addEventListener(
        "error",
        () => reject(new Error(`Could not preload the 3D frame: ${url}`)),
        { once: true },
      );
      preloaded.src = url;
    });
  }

  async function loadResults() {
    const response = await fetch(panel.dataset.resultsUrl, {
      headers: { Accept: "application/json" },
    });
    if (!response.ok) {
      throw new Error(`Result request failed: ${response.status}`);
    }

    const values = await response.json();
    const resultValues = {};
    for (const name of ["c1", "c2", "c3", "c4", "c5", "nn"]) {
      const value = Number(values[name]);
      if (!Number.isFinite(value)) {
        throw new Error(`Invalid numeric result for ${name}.`);
      }
      resultValues[name] = value;
    }

    const classification = String(values.result).toLowerCase();
    if (!["malignant", "benign"].includes(classification)) {
      throw new Error("Invalid nodule risk result.");
    }
    resultValues.result = classification;
    return resultValues;
  }

  function resetValues() {
    for (const name of ["c1", "c2", "c3", "c4", "c5", "nn", "result"]) {
      panel.querySelector(`[data-value-loader="${name}"]`).hidden = true;
      const value = panel.querySelector(`[data-measure="${name}"]`);
      if (value) {
        value.textContent = "";
        value.hidden = true;
      }
      const unit = panel.querySelector(`[data-value-unit="${name}"]`);
      if (unit) unit.hidden = true;
    }
    result.classList.remove("caliper-risk--malignant", "caliper-risk--benign");
    result.hidden = true;
  }

  function setButtonState(state) {
    for (const [labelState, labels] of Object.entries(buttonLabels)) {
      labels.forEach((label) => {
        label.hidden = labelState !== state;
      });
    }
    buttonSpinner.hidden = state !== "running";
  }

  async function revealValue(name, values) {
    const loader = panel.querySelector(`[data-value-loader="${name}"]`);
    loader.hidden = false;
    await delay(name === "nn" ? 5000 : name === "result" ? 10000 : STEP_DURATION_MS);
    loader.hidden = true;

    if (name === "result") {
      result.textContent = values.result;
      result.classList.add(`caliper-risk--${values.result}`);
      result.hidden = false;
      return;
    }

    const value = panel.querySelector(`[data-measure="${name}"]`);
    value.textContent = values[name].toFixed(2);
    value.hidden = false;
    panel.querySelector(`[data-value-unit="${name}"]`).hidden = false;
  }

  async function analyze() {
    if (running) return;
    running = true;
    button.disabled = true;
    button.setAttribute("aria-expanded", "true");
    setButtonState("running");
    results.hidden = false;
    status.hidden = true;
    error.hidden = true;
    imageError.hidden = true;
    dataPanel.hidden = true;
    frameLoading.hidden = false;
    image.hidden = true;
    resetValues();

    try {
      if (!Number.isInteger(frameCount) || frameCount < 1) {
        throw new Error("Invalid digital-caliper frame count.");
      }
      const frameUrls = Array.from(
        { length: frameCount },
        (_, index) => frameUrl(index + 1),
      );
      const preloadedFrames = await Promise.all(frameUrls.map(preloadFrame));

      frameLoading.hidden = true;
      image.hidden = false;
      for (let index = 0; index < preloadedFrames.length; index += 1) {
        image.src = preloadedFrames[index];
        image.alt = `3D visualization of nodule 106364, layer ${index + 1} of ${frameCount}`;
        await delay();
      }

      const values = await loadResults();
      dataPanel.hidden = false;
      for (const name of ["c1", "c2", "c3", "c4", "c5", "nn", "result"]) {
        await revealValue(name, values);
      }
      button.disabled = false;
      setButtonState("replay");
    } catch (analysisError) {
      console.error("Digital-caliper analysis failed.", analysisError);
      frameLoading.hidden = true;
      if (image.hidden) {
        imageError.hidden = false;
      } else {
        status.hidden = false;
        error.hidden = false;
      }
      button.disabled = false;
      setButtonState("ready");
    } finally {
      running = false;
    }
  }

  button.addEventListener("click", () => {
    void analyze();
  });
});
