Rows of NVIDIA's kernel measurements on the B200 (vLLM 0.24.0), taken at random from each table, to test `src/kernels`
without the network: the columns the fit reads, nothing else.

Source: [`aiconfigurator-core` 0.12.0](https://pypi.org/project/aiconfigurator-core/0.12.0/), `systems/data/b200_sxm`.
Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0 ([text](../../../licenses/apache-2.0.txt)).

`two-sizes.parquet` is a whole table: the exchange between L40S cards with vLLM 0.32.0, which has 4 and 8 cards only. Source: dataset
[`ai-dynamo/aisim-data`](https://huggingface.co/datasets/ai-dynamo/aisim-data), revision `314ce55a65a9a6ed4a2e08f6d902bd1d31a57b24`,
`data/op-latency/l40s`. Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.

`empty-cells.parquet` is made by hand: two rows, each with an empty cell.
