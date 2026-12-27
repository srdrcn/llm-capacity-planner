# Fork: GPU sizing web service and automatic data updates

This fork of [nemmusu/llm-capacity-planner](https://github.com/nemmusu/llm-capacity-planner) adds three things.
The planning engine is the same, with three fixes to how mixture-of-experts models are read (Gemma 4's experts per token,
fused experts without `.weight` in their name, n-gram tables counted as read whole for every token).

## 1. Web service (`src/server.ts`, `src/web/`)

A page in Turkish that asks three things (what for, how many people, which model) and answers with the card to buy, how
many, the price and the reasons, the worst case and the assumptions to change.

```bash
npm ci
npm run serve                  # http://localhost:8080
```

### Where its data comes from

Nothing below is stored in the program. A source that does not answer is said as such on the page (HTTP 503), never
replaced by old built-in values.

| What | Read from | Kept in memory |
| --- | --- | --- |
| Models: configuration, tensor sizes, search, proposals | ModelScope, then Hugging Face (`MODEL_SOURCES`) | proposals 6 h |
| Cards and list prices | the `@huggingface/tasks` package on public npm mirrors (jsDelivr, unpkg), Epoch AI | 24 h |
| Speed measurements | [Spheron](https://www.spheron.network/tools/llm-benchmarks/); checked on [InferenceX](https://inferencex.semianalysis.com/) | 24 h |
| Latest vLLM release | PyPI | 24 h |

**Speed.** The speed model's efficiencies are fitted again on Spheron's runs at the start and once a day. They are used
only when they predict models left out of the fit better than the shipped values and, when InferenceX can be read, its
runs too (never learned from). Otherwise the shipped values stay. The error found this way is the range of the worst case.

**Still written by hand**, and to be reviewed from time to time:

- `data/compat.json`, which model runs on which card with vLLM: rules read from the engine's code at one release. The page
  warns when a model has no rule.
- `CROSS_CHECK` in `src/web/speed.ts`: the three InferenceX benchmarks whose exact checkpoint is known. Without them only
  the cross-check is lost.
- What people do (`src/web/advice.ts`): requests an hour, prompt and answer lengths for each purpose. All can be changed
  on the page.

n-gram tables (Qwen4, DeepSeek V4.1) are counted in GPU memory; vLLM can keep them in the server's RAM, so memory is on
the safe side for these models.

### API

| Endpoint | |
| --- | --- |
| `GET /` | the page |
| `POST /api/advise` | `{"model":"Qwen/Qwen3-32B","people":200,"purpose":"chat"}`: what to buy and why |
| `POST /api/plan` | `{"model":"Qwen/Qwen3-32B","tokens":"128k","typicalTokens":"32k","concurrent":64,"engine":"vllm","cache":"fp8"}`: memory only, every card |
| `GET /api/models`, `GET /api/models?q=` | the models proposed now; search |
| `GET /api/gpus` | the cards read, with prices |
| `GET /api/status` | the sources, when they were read, how the speed values did on the checks |
| `GET /healthz` | probe |

Errors come back as `{"error": "..."}`: 400 for a bad request, 404 for an unknown model, 422 for a gated model or one the
planner cannot read, 503 when a source does not answer.

Environment: `PORT`, `MODEL_SOURCES` (`modelscope,huggingface` by default; `huggingface` alone never asks ModelScope),
`HF_TOKEN` (gated models; sent to Hugging Face only), `HTTPS_PROXY` / `NO_PROXY`, `HF_ENDPOINT` (an internal mirror such as
Artifactory or Nexus), `XDG_CACHE_HOME` (disk cache of the model files read), `PLAN_CONCURRENCY` (plans at once, default 4).

Hosts to open in a firewall: `www.modelscope.cn`, `huggingface.co`, `cdn.jsdelivr.net`, `unpkg.com`, `epoch.ai`,
`www.spheron.network`, `inferencex.semianalysis.com`, `pypi.org`.

## 2. Automatic data updates (`scripts/sync/`, `.github/workflows/sync-*.yml`)

| Job | When | What it does |
| --- | --- | --- |
| `sync:compat` | weekly | Finds the latest vLLM / SGLang tags with `git ls-remote`. When newer than the matrix, it looks for every line of engine code a rule cites at the new tag. All found: the matrix moves to the new release and a pull request is opened. Some missing: a **draft** pull request lists the rules a person must verify. |
| `sync:epoch` | daily | Compares `data/hardware.json` with Epoch AI's ML hardware dataset. New NVIDIA cards are written as drafts to `data/pending-gpus.json`, differing memory or bandwidth values are listed in `data/epoch-sync.md`, and a pull request is opened. |

Run them by hand:

```bash
npm run sync:compat -- --report compat.md
npm run sync:epoch -- --write --report epoch.md      # air-gapped: add --file ml_hardware.csv
```

**Why pull requests rather than direct updates:** the catalog values come from NVIDIA datasheets, each with its
source. Epoch is a cross-check that catches new cards; it never changes a value silently.

- Completing a draft card: take its compute capability from [NVIDIA's list](https://developer.nvidia.com/cuda-gpus).
  FP8 / NVFP4 / MXFP4 support follows from it (`formatsFromCompute`; the rule matches all 26 catalog cards). Then fill
  in the CUDA-visible memory, NVLink and GPUs per server, move the entry to `hardware.json` and run `npm test`.
- What the matrix check covers: whether the code each rule cites is still there. It does not cover the KV cache layout
  in `src/model/vllm-kv.ts`, which must be checked by hand for a new vLLM release.
- Both jobs regenerate `data/report.json`, which is fingerprinted over `data/*.json`.

The workflows use `peter-evans/create-pull-request`. Enable *Settings → Actions → General → Allow GitHub Actions to
create and approve pull requests*. On GitHub Enterprise the action must be mirrored and the runner must reach
`github.com` and `epoch.ai`.

## 3. Public demo on Render (free)

`render.yaml` is a Render Blueprint: in the Render dashboard choose *New → Blueprint*, connect this repository and
apply. It builds the `Containerfile` on the free plan (512 MB, no credit card) and redeploys on every push to `main`.
A free service sleeps after 15 minutes without traffic and takes about a minute to wake. Set `HF_TOKEN` in the
dashboard to read gated models.

## 4. OpenShift (`Containerfile`, `deploy/openshift/`)

```bash
# edit the proxy in deploy/openshift/configmap.yaml and the HF token in secret.yaml
oc new-project gpu-sizing
oc apply -k deploy/openshift
oc start-build gpu-sizing --follow
oc get route gpu-sizing
```

The image is based on UBI9 Node.js 22 and runs as any UID (restricted SCC). It holds no model or card data: the
hosts of section 1 must be reachable. The BuildConfig builds from this repository: with its webhook set up, a merged pull request rebuilds the image and the
Deployment rolls out the new one.
