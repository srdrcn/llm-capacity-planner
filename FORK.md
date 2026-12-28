# Fork: GPU sizing web service and automatic data updates

This fork of [nemmusu/llm-capacity-planner](https://github.com/nemmusu/llm-capacity-planner) adds a web service with a page
in Turkish, automatic data updates and ways to run it. The command keeps its own speed model and calibration; the reading
of models, the conversation memory and the compatibility matrix are shared and were extended (mixture-of-experts names,
n-gram tables, hybrid and looped layers, sparse attention, vLLM 0.36.0).

## 1. Web service (`src/server.ts`, `src/web/`, `src/page/`, `src/sizing/`, `src/kernels/`)

The page asks what a model is for, how many people use it and which model, and answers with cards, their number, their
price and the reasons, in plain words and with a moving picture of the servers at their busiest moment. Everything can be
changed and answers at once: the number of cards, the card, the budget, buying or renting, prices, how people use it.

```bash
npm ci
npm run serve                  # http://localhost:8080
```

**[docs/web.md](docs/web.md) says how it calculates, what each number rests on, how far it was off on servers other people
measured, and what was tried and left out.**

| Part of the page | What it does |
| --- | --- |
| *Siz önerin · Kartım var · Bütçem var* | proposes cards; says what a given number of cards does; or what a sum of money buys, or rents for a month |
| *Neden?* | the reasons with this answer's own numbers, and what fills a card's memory |
| *Büyürse* | speed as more people come, and the cards they will need |
| *Kartlar*, *Modeller* | every card, and other models or smaller versions of the same one, side by side |
| *Kendi verim* | a usage record of one's own and a test on a real server, read in the browser only |
| *Teknik* | the start command for vLLM, the sources, and how the calculation does on servers other people measured |

### Where its data comes from

Read while it runs; the page has no built-in list of cards, models, prices or speeds. A source that does not answer is
said as such. [docs/web.md](docs/web.md#2-sources-read-while-it-runs) has the list with the
terms of each.

**Still written by hand**, and to be reviewed from time to time: `data/compat.json` (which model starts on which card with
vLLM, at one release; section 2), the three InferenceX models used for comparison (`src/web/check.ts`), the usage defaults
(`src/sizing/load.ts`) and what a server costs without its cards (`src/sizing/advice.ts`). The last two can be changed on
the page.

`data/kernels.json` and `data/accuracy.json` are the calculation and its record, with their dates; the service renews both
by itself while it runs. To renew the ones it starts with: `npm run dev:kernels`.

### API

| Endpoint | |
| --- | --- |
| `GET /` | the page |
| `GET /api/model?id=Qwen/Qwen3-32B` | the model on every card: the ways to run it, the time of a step, the room for conversations. The page works out the rest. |
| `GET /api/models`, `GET /api/models?q=` | the models proposed now; search |
| `GET /api/gpus` | the cards read, with list prices and rents |
| `GET /api/status` | the sources, when they were read, and how the calculation does on measured servers |
| `POST /api/plan` | `{"model":"Qwen/Qwen3-32B","tokens":"128k","typicalTokens":"32k","concurrent":64,"engine":"vllm","cache":"fp8"}`: memory only, every card, as the command computes it |
| `GET /healthz` | probe |

Errors come back as `{"error": "..."}`: 400 for a bad request, 404 for an unknown model, 422 for a gated model or one that
cannot be read, 503 when a source does not answer.

Environment: `PORT`, `MODEL_SOURCES` (`modelscope,huggingface` by default; `huggingface` alone never asks ModelScope),
`HF_TOKEN` (gated models; sent to Hugging Face only), `HTTPS_PROXY` / `NO_PROXY`, `HF_ENDPOINT` (an internal mirror such as
Artifactory or Nexus), `XDG_CACHE_HOME` (disk cache of the model files read), `PLAN_CONCURRENCY` (models read at once,
default 4).

Hosts to open in a firewall: `www.modelscope.cn`, `huggingface.co`, `cdn.jsdelivr.net`, `unpkg.com`, `epoch.ai`,
`en.wikipedia.org`, `getdeploying.com`, `pypi.org`, `files.pythonhosted.org`, `raw.githubusercontent.com`,
`recipes.vllm.ai`, `www.spheron.network`, `inferencex.semianalysis.com`. Without the last three the page works, with less
to say.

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
