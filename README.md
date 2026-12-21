<h1 align="center">Clause-Compositional Inference and Aligned Training for Target-Hidden Loop Verification</h1>

<p align="center">
CRAFT learns to generate ACSL loop invariants for C programs while the verification target stays hidden.
</p>

<p align="center">
<a href="paper/main.pdf"><img src="https://img.shields.io/badge/ICLR%202027-Accepted-147D68" alt="ICLR 2027 accepted"></a>
<a href="paper/main.pdf"><img src="https://img.shields.io/badge/Paper-PDF-blue" alt="Paper PDF"></a>
<a href="#setup"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.10+"></a>
<a href="src/output_verify.py"><img src="https://img.shields.io/badge/Verified%20with-Frama--C%2FWP-8A2BE2" alt="Frama-C/WP"></a>
</p>

<p align="center">
<a href="paper/figures/overview.pdf"><img src="paper/figures/overview.png" alt="CRAFT pools candidate clauses, filters them jointly and credits the responses that contributed surviving clauses."></a>
</p>

CRAFT combines invariant clauses from multiple model responses. Houdini filters them jointly before Frama-C/WP checks the surviving clauses against the original verification target.

[Quick start](#quick-start) · [Repository structure](#repository-structure) · [Paper source](paper/main.tex)

## Setup

Use Linux with Python 3.10+, Frama-C/WP, Why3, Alt-Ergo and Z3.

```bash
python3 -m pip install -r requirements.txt
why3 config detect
frama-c -wp-detect
```

## Quick start

Set `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `MODEL` for your OpenAI-compatible endpoint.

```bash
cat > loop.c <<'C'
/*@ requires n >= 0; */
void count(int n) {
    int i = 0;
    while (i < n) { i++; }
    /*@ assert i == n; */
}
C

python3 -m rl_pipeline.inference --backend api --model "$MODEL" \
  --base-url "${OPENAI_BASE_URL:?Set your API endpoint}" \
  --inputs loop.c --output predictions.jsonl
```

Check `predictions.jsonl` for the inferred invariants and the `verified` verdict.

To compare standalone and composed proofs, run the following from the same directory with the original C files in place. This reuses the saved responses without calling the model again.

```bash
python3 -m rl_pipeline.eval.metrics predictions.jsonl --ks 1 4 8
```

**pass@k** counts programs where at least one of the first *k* responses verifies on its own. **compose@k** counts programs where jointly filtering and combining those same responses yields a proof.

## Repository structure

The [inference pipeline](rl_pipeline/inference/inference.py) hides the target, pools candidate clauses and restores the target for the final proof. Training uses the same clause filter to identify which responses contributed useful invariants.

| Component | Code | Purpose |
| --- | --- | --- |
| Program preparation | [`rl_pipeline/common/`](rl_pipeline/common/) · [`prompt/`](prompt/) | Parse C and ACSL, hide assertions and build model prompts. |
| Verification | [`src/`](src/) · [Clause filters](rl_pipeline/reward/filters.py) | Prune candidates with Houdini and check proof obligations with Frama-C/WP. |
| Training rewards | [`rl_pipeline/sampler/`](rl_pipeline/sampler/) · [`rl_pipeline/reward/`](rl_pipeline/reward/) | Sample loop executions, construct candidate negative traces and score each response. |
| Model training | [SFT](training/sft.sh) · [GRPO](training/grpo.sh) | Launch supervised fine-tuning or reinforcement learning with the [reward service](rl_pipeline/reward/service.py). |
| Evaluation | [`rl_pipeline/eval/`](rl_pipeline/eval/) · [Metrics](rl_pipeline/eval/metrics.py) | Replay saved responses and report verification rates. |

The SFT launcher selects `llama3` for Llama 3 and `qwen3_nothink` for Qwen3. Set `SFT_TEMPLATE` to override automatic selection.

Training and evaluation require your own datasets and model access. This repository contains the paper and code.
