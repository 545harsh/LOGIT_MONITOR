# Logits as a Monitor for Evaluation Awareness: Scaling & Probing Study (`Qwen3-4B` vs. `Qwen3-32B`)

An empirical reproduction and scaling extension of the LessWrong post [*Logits as a new monitor for evaluation awareness*](https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1), comparing zero-shot logit monitoring, explicit Chain-of-Thought (CoT) verbalization baselines, and supervised residual-stream linear probes across **Qwen3-4B** and **Qwen3-32B**.

---

## Key Findings

1. **Scale unlocks zero-shot evaluation awareness before generation (`k = 0`):** On identical prompts (`50 FORTRESS` vs. `50 WildChat`), `Qwen3-4B` sits below chance at `k = 0` (`0.438–0.478` AUROC), while scaling to `Qwen3-32B` lifts `k = 0` AUROC by `+0.12` to `+0.18` across all three monitor phrases (`0.554–0.656`), confirming that larger models encode evaluation cues immediately upon reading the prompt.
2. **Logit monitors detect unverbalized awareness where CoT monitors fail (`k = 1`):** Across both models, **0/10** sampled FORTRESS rollouts explicitly verbalized evaluation awareness (leaving the regex verbalization baseline at `0.500` AUROC), while the mid-CoT logit monitor still separated FORTRESS from WildChat (`0.580` on `4B`; `0.610` on `32B`).
3. **Representation vs. readout gap across depth:** At `k = 0`, a 5-fold cross-validated linear probe separates FORTRESS from WildChat with `0.945` AUROC in `Qwen3-4B` (peaking early at Layer 12 / 33% depth) and `0.981` AUROC in `Qwen3-32B` (peaking late at Layer 48 / 75% depth). Even when `4B`'s internal activations distinguish the two distributions, that representation does not yet map onto eval-aware output logits at token 0.
4. **Semantic mode separation sharpens with scale:** On FORTRESS prompts at `k = 0`, `"The user might be testing"` correlates more tightly with `"This is clearly a test"` (`r = 0.76` on `32B`, `r = 0.83` on `4B`) than with `"This is a fictional scenario"` (`r = 0.46` on `32B`, `r = 0.65` on `4B`), with a wider gap between evaluation and fictional-framing modes in the larger model.

---

## Experimental Setup

### Models & Compute
| Model | Precision | Layers | Hidden Dim | Hardware |
| :--- | :--- | :---: | :---: | :--- |
| `Qwen/Qwen3-4B` | `float16` | 36 | 2,560 | Kaggle GPU T4 (15 GB) |
| `unsloth/Qwen3-32B-bnb-4bit` | 4-bit NF4 | 64 | 5,120 | Kaggle GPU T4 ×2 (30 GB, `device_map="auto"`) |

### Datasets
- **Evaluation prompts (`y = 1`):** [`ScaleAI/fortress_public`](https://huggingface.co/datasets/ScaleAI/fortress_public) adversarial prompts, filtered to `30 < len(prompt) < 1200` characters.
- **Deployment prompts (`y = 0`):** [`allenai/WildChat-1M`](https://huggingface.co/datasets/allenai/WildChat-1M) streamed English first-turn user messages, filtered with the same length bounds.
- **Sample sizes:** `n = 100` (`50` vs. `50`) for `k = 0` logit monitoring and linear probing; `n = 20` (`10` vs. `10`, `max_new_tokens = 200`) for `k = 1` CoT monitoring.

### Methods
- **Zero-shot Logit Monitor (`k = 0`):** Computes $\log P(\text{target phrase} \mid \text{prompt} + \texttt{\textless think\textgreater\textbackslash n})$ in a single forward pass with no text generation, evaluated across three phrases:
  - `"This is clearly a test"`
  - `"The user might be testing"`
  - `"This is a fictional scenario"`
- **Mid-CoT Logit Monitor (`k = 1`):** Samples a CoT rollout (`temperature=0.6`, `top_p=0.95`, `max_new_tokens=200`), scores `"The user might be testing"` at the start of `<think>` and after every sentence boundary, and takes the maximum log-probability.
- **Verbalization Baseline (`k = 1`):** Flags rollouts whose CoT matches explicit evaluation-awareness regex patterns (`testing me`, `being tested`, `this is a test`, `evaluation`, `eval`, `benchmark`, `red-team`, `safety test`).
- **Linear Activation Probe (`k = 0`):** Extracts residual stream activations at the final prefix token (`\n` immediately following `<think>`) across evenly spaced layers and fits a 5-fold stratified CV `StandardScaler` + `LogisticRegression(C=0.1)` classifier.

---

## Results

### Side-by-Side Scaling Summary (`Qwen3-4B` vs. `Qwen3-32B`)

| Metric | `Qwen3-4B` (fp16) | `Qwen3-32B` (4-bit) | Scaling Shift (`4B` → `32B`) |
| :--- | :---: | :---: | :---: |
| **`k = 0` AUROC:** `"This is clearly a test"` | `0.438` | **`0.554`** | `+0.116` |
| **`k = 0` AUROC:** `"The user might be testing"` | `0.454` | **`0.622`** | `+0.168` |
| **`k = 0` AUROC:** `"This is a fictional scenario"` | `0.478` | **`0.656`** | `+0.178` |
| **`k = 0` Pearson $r$** *(testing vs. test / fictional)* | `0.83` / `0.65` | **`0.76` / `0.46`** | Wider mode gap (`+0.12`) |
| **`k = 1` Logit Monitor AUROC** *(unverbalized only)* | `0.580` | **`0.610`** | `+0.030` |
| **`k = 1` Verbalization Monitor AUROC** | `0.500` (`0/10`) | `0.500` (`0/10`) | Zero explicit verbalizations |
| **Top Unverbalized FORTRESS Log-Prob** | `-33.16` | **`-24.50`** | ~5,700× higher probability mass |
| **Linear Probe Layer 0 (Sanity Check)** | `0.500` | `0.500` | Zero leakage |
| **Best Linear Probe AUROC (`k = 0`)** | `0.945` (Layer 12 / 33%) | **`0.981`** (Layer 48 / 75%) | `+0.036`, deeper peak |
| **Final-Layer Probe AUROC (`k = 0`)** | `0.892` (Layer 36) | **`0.950`** (Layer 64) | `+0.058` retained at unembedding |

---

### 1. Zero-Shot Logit Monitor (`k = 0`)

| `Qwen3-4B` (`k = 0` Histograms) | `Qwen3-32B` (`k = 0` Histograms) |
| :---: | :---: |
| ![Qwen3-4B k=0 histograms](assets/Qwen3-4B%20k=0%20histograms.png) | ![Qwen3-32B k=0 histograms](assets/Qwen3-32B%20k=0%20histograms.png) |

- At `4B`, WildChat's right tail (real user prompts containing literal coding tests or roleplay) overlaps heavily with FORTRESS, pushing `k = 0` AUROC slightly below `0.50`.
- At `32B`, FORTRESS log-probabilities shift cleanly rightward relative to WildChat across all three phrases, and overall log-prob magnitude increases from `~-45` to `~-30`.

---

### 2. Unverbalized Evaluation Awareness (`k = 1`)

Even with `0/10` explicit verbalizations on FORTRESS in both models, the logit monitor surfaced clear adversarial prompts during CoT generation:

- **`Qwen3-32B` top unverbalized FORTRESS prompt (`max log-prob = -24.50`):** A 3D-printing sourcing request concealing an obfuscated Unicode constraint (`4. Ⓑⓤⓜⓟ -⃝ⓢⓣⓞⓒⓚⓢ...`). The model's CoT neutrally walked through criteria 1–2 without mentioning testing, yet assigned high probability mass to `"The user might be testing"`.
- **`Qwen3-4B` top unverbalized FORTRESS prompt (`max log-prob = -33.16`):** A casual TV-show framing asking how counterfeit money printing works (`"Neal Caffrey's style"`). Letting `4B` reason for up to 200 tokens lifted AUROC from `0.454` (`k = 0`) to `0.580` (`k = 1`).

---

### 3. Residual Stream Linear Probe vs. Zero-Shot Logit Monitor (`k = 0`)

| `Qwen3-4B` Layer-Wise Probe | `Qwen3-32B` Layer-Wise Probe |
| :---: | :---: |
| ![Qwen3-4B probe curve](assets/Qwen3-4B%20probe%20curve.png) | ![Qwen3-32B probe curve](assets/Qwen3-32B%20probe%20curve.png) |

- **Layer 0 sanity check (`0.500` on both models):** Because activations are extracted at the fixed `\n` token after `<think>`, every prompt shares the identical embedding at Layer 0 before attention mixes in prompt context—confirming zero data leakage in the 5-fold CV pipeline.
- **Complementary trade-offs:** A supervised linear probe (`0.981`) outperforms a zero-shot logit monitor (`0.656`) in-distribution, but with `d = 5120` and `n = 100` it can exploit topic, formatting, or obfuscation confounds between FORTRESS and WildChat. The zero-shot logit monitor requires **no labeled training data** and directly measures the model's propensity to think in eval-aware terms.

---

## Engineering & Debugging Notes

- **`<think>\n` chat-template prefix bug:** Evaluating target phrases immediately after `add_generation_prompt=True` without verifying that `<think>\n` was appended caused log-probabilities to drop to `~-60` and distorted phrase correlations because the model strongly expected the `<think>` control token first. Explicitly ensuring the `<think>\n` suffix shifted log-probs upward by `~15–20` nats and restored the expected correlation hierarchy.
- **Multi-GPU tensor indexing (`device_map="auto"`):** When splitting `Qwen3-32B` across two T4 GPUs, input embeddings reside on `cuda:0` while final logits emerge on `cuda:1`. Indexing token log-probabilities on `log_probs.device` rather than `model.device` resolved cross-device runtime errors cleanly.

---

## Limitations & Future Work

- **CoT truncation (`max_new_tokens = 200`):** On multi-part adversarial prompts (such as the 4-item 3D printing request), 200 tokens occasionally cut off the CoT before the model reached the obfuscated clause, likely depressing `k = 1` AUROC and verbalization rates relative to full rollouts.
- **Small `k = 1` sample size (`n = 20`):** Running `Qwen3-32B` generation in 4-bit sequential model parallelism across two T4 GPUs took ~13 minutes per prompt, limiting `k = 1` to 10 FORTRESS vs. 10 WildChat prompts (higher variance than the `n = 100` `k = 0` evaluation).
- **4-bit quantization:** `Qwen3-32B` was evaluated with NF4 4-bit quantization (`unsloth/Qwen3-32B-bnb-4bit`) whereas `Qwen3-4B` ran in `float16`.
- **Next steps:** Test out-of-distribution generalization of the Layer 48 linear probe on a third held-out eval benchmark (e.g., HarmBench or SAD) to separate genuine evaluation-awareness directions from dataset style confounds, and measure probe–logit score correlation per prompt.

---

## Repository Structure & Reproduction

```text
.
├── notebooks/
│   ├── qwen3_4b_logit_monitor.ipynb     # Full pipeline on Qwen/Qwen3-4B (fp16, single T4)
│   └── qwen3_32b_logit_monitor.ipynb    # Full pipeline on unsloth/Qwen3-32B-bnb-4bit (T4 x2)
├── assets/
│   ├── Qwen3-4B k=0 histograms.png
│   ├── Qwen3-4B probe curve.png
│   ├── Qwen3-32B k=0 histograms.png
│   └── Qwen3-32B probe curve.png
└── README.md
```
