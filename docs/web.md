# How the web page calculates, and what it rests on

The page (`npm run serve`) asks what a model is for, how many people use it and which model, and answers with cards, their
number, their price and the reasons. This document says where each number comes from, how far it was off on servers other
people measured, and what was tried and left out. The command line (`docs/METHODOLOGY.md`) has a speed model of its own;
the two share the reading of models, the weights, the conversation memory and the compatibility matrix.

1. [From a question to an answer](#1-from-a-question-to-an-answer)
2. [Sources read while it runs](#2-sources-read-while-it-runs)
3. [Memory](#3-memory)
4. [The time of a step](#4-the-time-of-a-step)
5. [From steps to people](#5-from-steps-to-people)
6. [What people do: the defaults](#6-what-people-do-the-defaults)
7. [How far off it is](#7-how-far-off-it-is)
8. [Prices](#8-prices)
9. [One's own data](#9-ones-own-data)
10. [Tried and left out](#10-tried-and-left-out)
11. [Projects it learned from](#11-projects-it-learned-from)

## 1. From a question to an answer

| Step | Where | What it does |
| --- | --- | --- |
| Read the model | `src/web/model.ts` | settings, tensor names and sizes (safetensors headers, no weights), chat template |
| Weights and room on each card | `src/model/weights-exact.ts`, `src/planner/room.ts` | what vLLM puts on a card, what is left for conversations |
| Time of a step on each card | `src/kernels/cost.ts` | NVIDIA's measurements of single operations, condensed to about 15 numbers |
| — the browser takes over here — | `src/sizing`, `src/page` | nothing below asks the server again |
| Load of the busiest moment | `src/sizing/load.ts` | requests a second, their lengths, how much is read before |
| What one copy takes | `src/sizing/steady.ts`, `size.ts` | how many answers are written at once, how fast, how long one waits |
| Copies, cards, servers, money | `src/sizing/advice.ts` | the fewest cards of each kind, then the cheapest kind |

The number of people, of cards, the budget and the moving picture therefore change at once: the server answers once for a
model, the page works out the rest.

An answer is **Rahat** (safe) when it holds even if every step takes 30 % longer than computed and the memory is as small
as it can be, **Sınırda** (borderline) when it holds only if the calculation is right, **Yetmez** (not enough) otherwise.
The proposed number is the first safe one. Section 7 says what the 30 % rests on.

## 2. Sources read while it runs

The page has no built-in list of cards, models, prices or speeds (`data/hardware.json` and `data/models` belong to the
command line). When a source does not answer, the page says what is missing.

| What | Source | Terms | Read again | Without it |
| --- | --- | --- | --- | --- |
| Models | [ModelScope](https://www.modelscope.cn) and [Hugging Face](https://huggingface.co): the proposals from both, a model's files from the first that has them | each model's licence | proposals 6 h, a model's files 6 h | the other site |
| Cards, list prices | [`@huggingface/tasks`](https://www.npmjs.com/package/@huggingface/tasks) on jsDelivr or unpkg | MIT | daily | no answer (503) |
| Bandwidth, TFLOPS, NVLink | [Epoch AI](https://epoch.ai/data/machine-learning-hardware) | CC BY 4.0 | daily | cards Wikipedia lacks are not offered |
| Bandwidth of workstation and consumer cards | [Wikipedia](https://en.wikipedia.org/wiki/List_of_Nvidia_graphics_processing_units) | CC BY-SA 4.0 | daily | those cards are not offered |
| Rents | [GetDeploying](https://getdeploying.com/dataset/gpu-prices) | CC BY 4.0 | daily | no rents |
| Time of single operations | [NVIDIA AISim](https://github.com/ai-dynamo/aisimulate), its dataset [`ai-dynamo/aisim-data`](https://huggingface.co/datasets/ai-dynamo/aisim-data) at the revision AISim works with | Apache-2.0 | daily | the ones it was built with |
| Latest vLLM and the models it lists | [PyPI](https://pypi.org/project/vllm/), vLLM's `registry.py` at that release | Apache-2.0 | daily | the page says it could not look |
| What vLLM's team ran and how | [vLLM recipes](https://recipes.vllm.ai) | Apache-2.0 | list daily, a recipe with each model | the compatibility matrix alone |
| Servers other people measured | [InferenceX](https://inferencex.semianalysis.com/), [Spheron](https://www.spheron.network/tools/llm-benchmarks/), [FastGPU](https://fastgpu.co/llm-tokens-per-second) (CC BY 4.0) | compared with, never learned from | daily | the last comparison, with its date |

**Which models are proposed** (`src/web/discover.ts`). The listings of both sites are put together, about 1,000 models:
neither has all of them (Tencent's and some of NVIDIA's are listed only on Hugging Face, Mistral's newest only on
ModelScope). Downloads are those of a month on both sites; the day is the one the model's page was opened. The page shows
them twice, the most downloaded first and the newest first. Proposed is what vLLM's team has tried by its list of
recipes, and what more than 100,000 a month download of the makers on that list. Left out are models older than a year, copies
and versions other people made, models under 6 billion parameters, those that are not for talking or had their safety
training removed, and versions their maker has replaced. **Nothing is left out without a word:** the page names the rules
and, for each, how many models it leaves out and the most downloaded of them; all can be found by the search. A licence
other than Apache-2.0 or MIT is no reason to leave a model out, it is marked. So is a model whose files are only in its
maker's own layout (`params.json` instead of `config.json`), which the page cannot compute yet. A listing that does not come is asked for again;
if it stays away the page says that models may be missing and tries within the hour. The server works out the proposed
models while nobody asks anything, as reading the files of a large one can take it a minute. When the sites do not agree on a
model's size the list shows none, and the computed one once the model is chosen.

**Which cards are proposed** (`src/web/cards.ts`): data centre and workstation cards of NVIDIA from the Ada generation
(2022) on, with 40 GB or more. Consumer cards, older generations, boards made for China and the slower Max-Q versions are
not proposed; the page says so under the table of cards, where all can be shown and chosen.

Two files are the calculation itself and its record, not facts about a card or a model: `data/kernels.json` (the
coefficients of section 4, dated) and `data/accuracy.json` (section 7). The service starts with them because reading and
fitting the tables takes a small server a while. When AISim moves to newer measurements they are read in quiet moments,
tried on the measured servers, and used only if they do no worse there.

Text from outside never reaches the page as markup, and a recipe's words reach the start command only through a list of
known settings with plain values (`src/web/recipe.ts`): people paste that command into a shell.

**Still written by hand:** `data/compat.json` (which kind of model starts on which card; each rule cites a line of vLLM's
code at one release, checked weekly), the names of three InferenceX models (`src/web/check.ts`), the defaults of section 6
and the server prices of section 8.

## 3. Memory

Weights are counted tensor by tensor from the files and split as vLLM splits them; word tables that vLLM keeps in the
server's RAM (Qwen4, DeepSeek V4.1) are reported apart. What is left follows vLLM's own start (0.34 and later, where the
conversation memory grows to fill the card): weights, the CUDA context, compiled graphs, the largest batch, and for
DeepSeek's sparse attention the tables its search sets aside.

A conversation takes what its layers keep:

- full, grouped and latent attention: keys and values for each token; with a window, only for the window;
- hybrid models (Qwen3.5/3.8, Nemotron, Kimi K3, Ling 3, GLM-5.3-Flash): the state of the recurrent layers once for each
  conversation, in vLLM's block layout (`src/model/vllm-kv.ts`);
- layers a token passes through several times (Inkling 2, GLM-5.4) keep each pass;
- sparse attention: a search key of 132 bytes a token and layer (DeepSeek type), only in the layers that search;
- formats: usual (BF16), FP8 and, where vLLM's team runs the model that way, NVFP4. Sparse latent attention keeps 656
  bytes a layer and token in FP8 on Hopper and on RTX PRO cards, 576 on B200/B300, 352 in NVFP4.

Checked on real servers: 25 start-ups in FastGPU's data (median deviation 1.6 %, mean 6.7 %; the widest is gpt-oss-120b on
an A100, 1.54 times, where weights nearly fill the card) and 510 start-ups in InferenceX's logs (0.90 to 1.07 times). In
none of the 25 was the worst case the page plans with above the real room.

## 4. The time of a step

vLLM works in steps: in each, every running answer gets one more token. A step is the sum of its operations, and NVIDIA
publishes how long each takes on its cards: matrix products, attention for reading and for writing, experts, exchange
between cards, recurrent layers, sampling. `src/kernels/fit.ts` fits every operation with terms that have a physical
meaning and cannot be negative (work ÷ compute, bytes ÷ bandwidth, a start-up time), so that sizes between and beyond the
measured ones stay sensible. For one model on one card the sum condenses to a handful of numbers (`StepCost`).

- A card that was not measured takes the times of one of its generation, scaled by its own bandwidth and compute.
- Attention that searches (DeepSeek V3.2/V4, GLM-5, Hy4, Qwen4, MiniMax M3) scores all earlier search keys with a few
  small heads and reads only what it found. NVIDIA measured such layers of some models whole. For the other models the
  search costs what it does in the whole layers measured on that card (the middle one), and on a card without any (A100,
  L40S) 1.44 times its keys' bytes ÷ bandwidth for writing and 152 operations a pair and key value for reading, the middle
  of the five cards that have them. Layers that read what the layer before them found (GLM-5.2, 5.3, 5.4, Hy4) do without
  a search; NVIDIA measures those of GLM apart.
- Small operations between the kernels (norms, copies) are not measured. They count 4 µs each, the round number that
  leaves the 195 current-version runs of section 7 neither faster nor slower than computed.
- vLLM's own time outside the card is at least 25 µs a request and step.
- Not counted: guessing words ahead (speculative decoding). In 775 pairs of InferenceX runs with and without it, words
  came 1.9 to 2.1 times as fast for one request, 1.2 to 1.55 times for 64 at once and 1.0 to 1.4 times for 256. The page
  says when a recipe has it.

## 5. From steps to people

Requests arrive at random at the rate of the busiest five minutes. Each is read (what is not remembered from before) and
then written, step by step, together with the others; the more there are, the longer a step. `src/sizing/steady.ts` solves
this as a birth-and-death chain: how many answers run at once, how many at the busiest moment (19 of 20 moments are
quieter), how fast words come then, how long the first one takes. A copy's limit is the highest rate at which people still
get the wanted speed and start, and conversations still fit.

Against a simulation of every single request (`src/sizing/simulate.ts`) in 28 cases, in the median: requests at once and the
busiest moment within 3 %, the speed of the slowest twentieth 1.10 times the simulated one, the first word 0.92 times.

## 6. What people do: the defaults

Every one can be changed on the page (*Varsayımlar*) or taken from one's own records (section 9).

| | Chat | Documents | Coding agents |
| --- | --- | --- | --- |
| Requests a person in the busiest hour | 2 | 1 | 180 (12 people) … 90 (35) … 50 (75) … 30 (250) … 20 (1,000) |
| Tokens of a request | 6,000 | 16,000 | 100,000 |
| of them remembered from before | 40 % | 40 % | 95 % |
| Tokens of an answer (when the model thinks) | 450 (2,000) | 800 (2,300) | 850 |
| Longest request | 40,000 | 64,000 | 200,000 |
| Wanted speed, tokens a second | 20 (30 when it thinks) | 20 (30) | 30 |

What they rest on (*own count*: worked out from the raw records, under CC BY 4.0 or Apache-2.0):

- **How often people ask.** Companies measure 0.8 to 3.2 chat requests a person with access and working day
  ([5,191 staff of one firm](https://arxiv.org/abs/2608.27364),
  [UK DBT](https://assets.publishing.service.gov.uk/media/68adbe409e1cebdd2c96a19d/dbt-microsoft-365-copilot-evaluation.pdf),
  [UK Home Office](https://www.gov.uk/government/publications/m365-copilot-evaluation-report/m365-copilot-evaluation-report)),
  that is below 1 in the busiest hour. The page plans with 2, for a tool people like and for the extra calls a chat
  program makes by itself.
- **The busiest hour** has 17 % of a working day's requests: 17.0 to 18.1 % in
  [BurstGPT](https://github.com/HPMLL/BurstGPT) (own count, one organisation, 159 weekdays) and the 17 % of
  [telephone planning](https://www.cisco.com/c/en/us/td/docs/ios/solutions_docs/voip_solutions/TA_ISD.html). Its busiest five
  minutes are 1.52 times its mean where chance alone gives 1.32 (own count): the calculation has the chance in it and adds
  the other 15 %.
- **Coding agents.** How many requests to provide for a developer, by the size of the team, follows
  [Claude Code's guide](https://code.claude.com/docs/en/costs); [Cloudflare](https://blog.cloudflare.com/internal-ai-engineering-stack/)
  counts 186 a user and working day over 3,683 users, [TraceLab](https://arxiv.org/abs/2606.30560) a median of 120.
  Lengths and the share remembered are those of InferenceX's open set of Claude Code sessions
  ([Apache-2.0](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k): 68,266 requests, mean request
  101,000 tokens, answer 860, 95 % remembered).
- **Lengths of chats and documents** come from [Alibaba's](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon)
  and [Kimi's](https://github.com/kvcache-ai/Mooncake) records (own count): file questions 6,800 tokens in and 630 out,
  answers of a thinking model 3,650 on average but 1,670 in the middle. Requests grow with every turn
  ([OpenRouter](https://openrouter.ai/state-of-ai/2026), [arXiv 2609.04774](https://arxiv.org/abs/2609.04774)). Lengths are
  spread as in the records: many short ones, a few very long ones.
- **Remembered from before:** 27 to 56 % for people ([OpenRouter](https://openrouter.ai/state-of-ai/2026),
  [DeepSeek](https://github.com/deepseek-ai/open-infra-index), [Alibaba](https://arxiv.org/abs/2609.04774)).
- **Wanted speed:** 95 % of English readers are content with 13 words a second or fewer
  ([arXiv 2504.17999](https://arxiv.org/abs/2504.17999)). Turkish needs 1.4 to 2 times the tokens for the same text
  ([measurements](https://github.com/alidoganerr/turkic-token-tax)); 20 tokens a second still satisfy about eight readers in
  ten or more. A model that thinks first gets 30, or its answers would begin too late.

Records about documents are few: that column is the least certain, and how often people ask differs most from company to
company. Section 9 is there for that reason.

## 7. How far off it is

All figures are for the time between two words of an answer, computed against measured, for vLLM servers other people ran.
"Typical" is the median deviation.

**Measurements never seen while the calculation was made.** 709 runs of 162 models (Vultr's public model pages, 8 × B200)
were split by model into an open and a closed half before the first look.

| | Runs | Models | Typical | Mean |
| --- | --- | --- | --- | --- |
| Closed half, vLLM 0.24 and later, first look | 118 | 23 | **26 %** | 33 % |
| the same after two reading mistakes it revealed were corrected | 106 | 21 | 16 % | 21 % |
| DeepSeek-V4-Pro (InferenceX), first look (15 % and 19 % with today's code) | 66 | 1 | 9 % | 15 % |
| All 709 runs with today's code: vLLM 0.24 and later | 195 | 39 | 14 % | 19 % |
| … every version from 0.15 on | 709 | 162 | 20 % | 24 % |

The first line is the honest one for a model nobody checked; the second is no longer unseen data. The three first looks
were made with the measurements of vLLM 0.24; today's are of 0.32. Older engines are slower than computed (0.80 times for
0.15 to 0.23), because the engine has become faster since.

**What the newer measurements changed.** On InferenceX runs since May 2026 the typical error fell from 11 to 9 %, for
GLM-5.3 the mean from 44 to 28 %. On runs of older engines it rose (all 1,854: 9 to 10 %), and for DeepSeek-V4-Pro.

**Known sets**, which the page compares itself with every day (`data/accuracy.json`): InferenceX 416 runs, typical 8 %;
Spheron 146 runs, 11 %; FastGPU 88 runs, 14 %. Eight runs in ten are within 15, 19 and 27 %. On the 1,854 InferenceX runs
the first version of the page had a typical error of 22 % (mean 36 %) with its learned values; this one has 10 % (14 %).

**The 30 % margin** covers 79.5 % of the 195 current-version runs above and 92.0 % of the 1,854 InferenceX ones.

**A check by vLLM's own team.** Their recipe for GLM-5.4 gives measurements on 8 × H200 that were read after the
calculation was done: 15.5 ms computed against 17.0 measured for one request, 22.0 against 23.0 for 8, 51.5 against 44.5
for 64 (16.3, 22.6 and 52.2 at the first look). The first word is less good (0.45 s against 0.70 for 8 requests, 0.73
against 1.75 for 64).

**Known misses.**

- The first word: typically 40 % off, 41 % in the mean, on the 1,854 InferenceX runs. The page uses it only as a limit of
  seconds.
- Qwen4 with 256 requests at once is 1.4 times slower than computed (H100 and RTX PRO 6000).
- GLM-5.3 is up to 1.6 times faster than computed under heavy load, hybrid models with one
  request 15 to 25 % faster: the page asks for more cards than needed there.
- Special builds of vLLM for models no release has yet: a third of their runs were slower than the margin allows, a few
  three to five times slower than computed (Mistral Large 4, Hy4-flash, Qwen3.8-2.4T). The page says so where a model needs
  one. Ling 2.6 and Ring 2.6 (vLLM 0.25), DeepSeek-V4-Flash-0731 (0.26) and V4-Pro-0813 (0.27) were twice as slow on a
  release, too.
- One model split over several servers is not offered.

## 8. Prices

- **Card:** list price from `@huggingface/tasks`. For the newest workstation cards it is far below what shops ask
  (December 2026: RTX PRO 6000 about $16,000 against $8,600; RTX PRO 5000 $8,500 against $4,500). No open, licensed source
  of shop prices was found; the visitor can type a quote.
- **Server:** $8,000 for a machine plus RAM of twice the cards' memory at $50 a GB. Against eight complete offers of 2026
  with their cards at market price the rule is off by −14 to +16 %:
  [VRLA Tech workstations](https://vrlatech.com/how-much-does-a-custom-ai-workstation-cost/) and
  [servers](https://www.vrlatech.com/how-much-does-an-ai-server-cost/),
  [Servnet](https://www.servnetuk.com/research/ai-server-cost-index-2026),
  [AM Compute](https://www.amcompute.com/blog/ai-cluster-cost-breakdown-capex). 0 can be typed for a server one has.
- B200 and B300 are only sold in servers of 8: a purchase is rounded up to that, a rental is not.
- **Rent:** the middle provider's price for an hour without a contract in GetDeploying's dataset (113 providers). A month
  is 730 hours.
- Electricity is given in kilowatts, not in money.

## 9. One's own data

*Kendi verim* reads files in the browser; nothing is sent anywhere.

- **Usage records** (CSV, JSON, JSON lines): one row for each request, or sums by minute, hour or day with the number of
  requests. Known: [LiteLLM](https://docs.litellm.ai/docs/proxy/cost_tracking),
  [Langfuse](https://langfuse.com/docs/api-and-data-platform/features/blob-storage-export-fields),
  [OpenRouter](https://openrouter.ai/docs/cookbook/administration/activity-export),
  [Anthropic](https://platform.claude.com/docs/en/build-with-claude/usage-cost-api) and OpenAI exports. From daily sums the
  busiest hour is taken to be 17 % of the day. Sums without a number of requests are refused with a message.
- **A measured server:** the page gives a start command and a test command; the printed result (`vllm bench serve`) pasted
  back replaces the 30 % margin with how that machine really did, and 10 % for the rest.

## 10. Tried and left out

| Tried | Why not |
| --- | --- |
| Learning corrections from public measurements, in two ways | no better on models left out: 9.0 to 9.1 % became 9.7 to 12.0 % |
| The first version's speed formula with values fitted to Spheron's runs | 22 % typical error on the wide set, 10 % now |
| Showing the answers of NVIDIA's own simulators | Python programs that would have to run beside the page. [NVIDIA's comparison](https://ai-dynamo.org/aisim/e2e-accuracy/) of September 2026 gives them a mean error of 29 % (AISim) and 32 % (AIConfigurator) for the time of a word, on another choice of runs than the ones above: it does not say which calculation is better. Their tables of single operations are what is used here |
| Shop prices worked out from rents | 40 to 80 % too high for B200 and B300 |
| Card data and prices of GPU Poet, HardwareDealsCo, Artificial Analysis, dbgpu; SkyPilot's catalogue | terms that forbid copying, or no licence |
| NVIDIA's marketplace | refuses automated reading |

## 11. Projects it learned from

| Project | Licence | What was taken |
| --- | --- | --- |
| [NVIDIA AISim](https://github.com/ai-dynamo/aisimulate), before it [AIConfigurator](https://github.com/ai-dynamo/aiconfigurator) | Apache-2.0 | the measured times of single operations (section 4); no code |
| [vLLM](https://github.com/vllm-project/vllm) and its [recipes](https://recipes.vllm.ai) | Apache-2.0 | the rules of memory, blocks and formats, read from the code and written anew; recipes, live |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | Apache-2.0 | which attention formats run on which chip (reading its code) |
| [InferenceX](https://github.com/SemiAnalysisAI/InferenceX) | code Apache-2.0; its results have no licence | comparison only; nothing of its results is kept but our error |
| [AISimulate](https://ai-dynamo.org/aisim/e2e-accuracy/), [BLIS](https://inference-sim.github.io/inference-sim/latest/validation/inferencex-single-turn/), [ServeCast](https://arxiv.org/abs/2611.37708), [Vidur](https://www.microsoft.com/en-us/research/publication/vidur-a-large-scale-simulation-framework-for-llm-inference/) | read only | the way they state their errors, as a yardstick (7.5 to 18 % for the time of a word, on their own sets); no code |
| [llm-d planner](https://github.com/llm-d-incubation/llm-d-planner), [llmfit](https://github.com/AlexsJones/llmfit), [hf-mem](https://pypi.org/project/hf-mem/), [WeightRoom](https://dev.to/smelukov/weightroom-an-llm-resource-calculator-ff2) | read only | which questions to ask; none takes people in plain words, works out the queue and publishes its error |
| [hyparquet](https://github.com/hyparam/hyparquet) | MIT | reads NVIDIA's tables (a dependency) |
