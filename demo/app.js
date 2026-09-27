let session = null;
let metadata = null;

const modelFile = document.getElementById("modelFile");
const metadataFile = document.getElementById("metadataFile");
const loadButton = document.getElementById("loadButton");
const predictButton = document.getElementById("predictButton");
const statusBox = document.getElementById("modelStatus");
const output = document.getElementById("output");
const featuresBox = document.getElementById("features");
const namedFeatures = document.getElementById("namedFeatures");
const rawFeatureLabel = document.getElementById("rawFeatureLabel");
const featureHint = document.getElementById("featureHint");

function getMetadataFeatureNames(meta) {
  if (!meta || typeof meta !== "object") return [];

  if (meta.onnx && Array.isArray(meta.onnx.feature_names)) {
    return meta.onnx.feature_names;
  }
  if (Array.isArray(meta.feature_names)) {
    return meta.feature_names;
  }
  if (Array.isArray(meta.input_features_required_by_pipeline)) {
    return meta.input_features_required_by_pipeline;
  }
  return [];
}

function getMetadataFeatureCount(meta) {
  if (!meta || typeof meta !== "object") return null;
  if (meta.onnx && Number.isInteger(meta.onnx.n_features)) {
    return meta.onnx.n_features;
  }
  if (Number.isInteger(meta.n_features)) {
    return meta.n_features;
  }
  return null;
}

function parseRawFeatures(text) {
  return text
    .trim()
    .split(/[\s,;]+/)
    .filter(Boolean)
    .map((value) => Number(value));
}

function renderNamedInputs(featureNames) {
  namedFeatures.innerHTML = "";

  if (!featureNames.length || featureNames.length > 256) {
    namedFeatures.hidden = true;
    rawFeatureLabel.hidden = false;
    return;
  }

  for (const name of featureNames) {
    const wrapper = document.createElement("label");
    wrapper.className = "feature-item";

    const caption = document.createElement("span");
    caption.textContent = name;

    const input = document.createElement("input");
    input.type = "number";
    input.step = "any";
    input.dataset.featureName = name;

    wrapper.appendChild(caption);
    wrapper.appendChild(input);
    namedFeatures.appendChild(wrapper);
  }

  namedFeatures.hidden = false;
  rawFeatureLabel.hidden = true;
}

function collectFeatures() {
  const inputs = namedFeatures.querySelectorAll("input[data-feature-name]");

  if (!namedFeatures.hidden && inputs.length) {
    return Array.from(inputs).map((input) => Number(input.value));
  }

  return parseRawFeatures(featuresBox.value);
}

async function loadOptionalMetadata() {
  metadata = null;

  if (!metadataFile.files.length) return;

  const text = await metadataFile.files[0].text();
  metadata = JSON.parse(text);

  const featureNames = getMetadataFeatureNames(metadata);
  const nFeatures = getMetadataFeatureCount(metadata);

  renderNamedInputs(featureNames);

  if (featureNames.length) {
    featureHint.textContent =
      `Loaded ${featureNames.length} feature names from metadata.json.`;
  } else if (nFeatures) {
    featureHint.textContent =
      `Model metadata expects ${nFeatures} numeric features in training order.`;
  }
}

loadButton.addEventListener("click", async () => {
  try {
    if (!modelFile.files.length) {
      throw new Error("Choose a model.onnx file first.");
    }

    statusBox.textContent = "Loading model...";
    output.textContent = "";

    await loadOptionalMetadata();

    const modelBuffer = await modelFile.files[0].arrayBuffer();

    session = await ort.InferenceSession.create(modelBuffer, {
      executionProviders: ["wasm"],
    });

    if (session.inputNames.length !== 1) {
      throw new Error(
        `This demo currently expects one ONNX input tensor; model exposes ${session.inputNames.length}.`
      );
    }

    const featureNames = getMetadataFeatureNames(metadata);
    const nFeatures = getMetadataFeatureCount(metadata);

    statusBox.textContent =
      `Loaded. Input: ${session.inputNames[0]}. Outputs: ${session.outputNames.join(", ")}.`;

    if (!featureNames.length && nFeatures) {
      featuresBox.placeholder =
        `Enter exactly ${nFeatures} numeric values in training feature order.`;
    }

    predictButton.disabled = false;
  } catch (error) {
    session = null;
    predictButton.disabled = true;
    statusBox.textContent = `Load failed: ${error.message}`;
  }
});

predictButton.addEventListener("click", async () => {
  try {
    if (!session) throw new Error("Load a model first.");

    const values = collectFeatures();

    if (!values.length) {
      throw new Error("Enter at least one feature value.");
    }

    if (values.some((value) => !Number.isFinite(value))) {
      throw new Error("All feature values must be finite numbers.");
    }

    const expected = getMetadataFeatureCount(metadata);
    if (expected && values.length !== expected) {
      throw new Error(
        `Expected ${expected} features from metadata, received ${values.length}.`
      );
    }

    const inputName = session.inputNames[0];
    const tensor = new ort.Tensor(
      "float32",
      Float32Array.from(values),
      [1, values.length]
    );

    const results = await session.run({ [inputName]: tensor });

    const serializable = {};
    for (const name of session.outputNames) {
      const value = results[name];
      serializable[name] = {
        dims: value.dims,
        type: value.type,
        data: Array.from(value.data),
      };
    }

    output.textContent = JSON.stringify(serializable, null, 2);
  } catch (error) {
    output.textContent = `Prediction failed: ${error.message}`;
  }
});
