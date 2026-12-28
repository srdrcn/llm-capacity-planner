import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { chatTemplateOf, factsFromHfConfig, loadShapeFromHfConfig, quantFromHfConfig, safetensorsParamCount } from '../../src/model/hf-config';
import { writeSafetensors } from '../helpers/safetensors';
import { tempDir } from '../helpers/safetensors';

const qwen3 = {
  architectures: ['Qwen3ForCausalLM'],
  model_type: 'qwen3',
  hidden_size: 1024,
  num_hidden_layers: 28,
  num_attention_heads: 16,
  num_key_value_heads: 8,
  head_dim: 128,
  max_position_embeddings: 40960,
  intermediate_size: 3072,
  vocab_size: 151936,
  torch_dtype: 'bfloat16',
  use_sliding_window: false,
  sliding_window: null,
};

describe('factsFromHfConfig', () => {
  describe('experts, whatever the lab calls them', () => {
    const experts = (c: Record<string, unknown>) => {
      const f = factsFromHfConfig(c);
      return [f.expertCount, f.expertUsedCount, f.expertFeedForwardLength];
    };

    it('the names vLLM knows for them, and their like; one for all layers or one for each', () => {
      for (const key of ['num_experts', 'moe_num_experts', 'n_routed_experts', 'num_local_experts']) expect(experts({ [key]: 128 }), key).toEqual([128, undefined, undefined]);
      for (const key of ['num_experts_per_tok', 'num_experts_per_token', 'n_experts_per_tok', 'moe_top_k', 'moe_topk', 'top_k_experts', 'moe_k', 'top_k']) expect(experts({ num_experts: 128, [key]: 8 }), key).toEqual([128, 8, undefined]);
      expect(experts({ num_experts: [64, 64], moe_topk: [6, 6], moe_intermediate_size: [1536, 512] })).toEqual([64, 6, 1536]);
      expect(experts({ num_experts: 64, expert_intermediate_size: 256 })).toEqual([64, undefined, 256]);
      const kimi = JSON.parse(readFileSync(path.join('data', 'models', 'moonshotai__Kimi-K3', 'config.json'), 'utf8')) as Record<string, unknown>;
      expect(experts(kimi)).toEqual([896, 16, 3072]);
    });

    it('not the shared ones, the spare copies, a speculative head, or what sets the sampling', () => {
      expect(experts({ num_experts: 128, num_experts_per_tok: 8, top_k: 50, mtp_num_experts_per_tok: 2 })).toEqual([128, 8, undefined]);
      expect(experts({ n_shared_experts: 2, num_redundant_experts: 4, mtp_num_experts: 16, top_k: 50 })).toEqual([undefined, undefined, undefined]);
      expect(experts({ num_experts: 0, num_experts_per_tok: 0 })).toEqual([0, undefined, undefined]);
    });

    it('layers with experts of their own (Nemotron puzzle): their mean', () => {
      const block_configs = [{ block_type: 'mamba' }, { block_type: 'moe', n_routed_experts: 240, num_experts_per_tok: 9, moe_intermediate_size: 2048 }, { block_type: 'moe', n_routed_experts: 432, num_experts_per_tok: 9, moe_intermediate_size: 2560 }, null];
      expect(experts({ num_experts: 512, block_configs })).toEqual([336, 9, 2304]);
    });
  });

  it('maps a dense transformers config', () => {
    const f = factsFromHfConfig(qwen3, { name: 'Qwen/Qwen3-0.6B', parameterCount: 751632384, fileBytes: 1503300328 });
    expect(f).toMatchObject({
      architecture: 'Qwen3ForCausalLM',
      name: 'Qwen/Qwen3-0.6B',
      paramsB: 0.752,
      quant: 'BF16',
      bitsPerWeight: 16,
      blockCount: 28,
      headCount: 16,
      headCountKv: 8,
      keyLength: 128,
      valueLength: 128,
      contextLength: 40960,
      embeddingLength: 1024,
      vocabSize: 151936,
      feedForwardLength: 3072,
      fullAttentionLayers: 28,
    });
    expect(f.kv).toEqual({ groups: [{ layers: 28, kvHeads: 8, keyLength: 128, valueLength: 128 }], recurrentLayers: 0, recurrentBytesPerSeq: 0 });
  });

  it('a vision part of its own; the chat template of tokenizer_config.json or chat_template.jinja', () => {
    expect(factsFromHfConfig({ architectures: ['Qwen2_5_VLForConditionalGeneration'], vision_config: { depth: 32 } }).vision).toBe(true);
    expect(factsFromHfConfig({ vision_tower_config: {} }).vision).toBe(true);
    expect(factsFromHfConfig({ architectures: ['Qwen3ForCausalLM'] })).not.toHaveProperty('vision');
    expect(chatTemplateOf({ chat_template: '{% if enable_thinking %}' })).toBe('{% if enable_thinking %}');
    expect(chatTemplateOf({ chat_template: [{ name: 'default', template: 'a' }, { name: 'tool_use' }] })).toBe('a\n');
    expect(chatTemplateOf({}, '<think>')).toBe('<think>');
    expect(chatTemplateOf(undefined)).toBeUndefined();
  });

  it('reads text_config of multimodal checkpoints and layer_types for SWA', () => {
    const f = factsFromHfConfig({
      architectures: ['Gemma3ForConditionalGeneration'],
      text_config: {
        model_type: 'gemma3_text',
        hidden_size: 2560,
        num_hidden_layers: 6,
        num_attention_heads: 8,
        num_key_value_heads: 4,
        head_dim: 256,
        sliding_window: 1024,
        layer_types: ['sliding_attention', 'sliding_attention', 'full_attention', 'sliding_attention', 'chunked_attention', 'weird'],
        torch_dtype: 'float16',
      },
    });
    expect(f.architecture).toBe('Gemma3ForConditionalGeneration');
    expect(f.quant).toBe('F16');
    expect(f.slidingWindow).toBe(1024);
    expect(f.slidingWindowLayers).toBe(4);
    expect(f.fullAttentionLayers).toBe(2);
  });

  it('treats sliding layers without a window as full attention, and uses numeric SWA patterns', () => {
    const noWindow = factsFromHfConfig({ num_hidden_layers: 2, num_attention_heads: 4, hidden_size: 256, layer_types: ['sliding_attention', 'full_attention'] });
    expect(noWindow.fullAttentionLayers).toBe(2);
    expect(noWindow.headCountKv).toBe(4);
    expect(noWindow.keyLength).toBe(64);
    const pattern = factsFromHfConfig({ num_hidden_layers: 12, num_attention_heads: 4, sliding_window: 512, sliding_window_pattern: 6, model_type: 'gemma3' });
    expect(pattern.slidingWindowLayers).toBe(10);
    const disabled = factsFromHfConfig({ num_hidden_layers: 4, sliding_window: 4096, use_sliding_window: false, sliding_window_pattern: 2 });
    expect(disabled.slidingWindowLayers).toBeUndefined();
    // Chunked attention (Llama 4) uses attention_chunk_size as the window.
    const chunked = factsFromHfConfig({ num_hidden_layers: 2, attention_chunk_size: 8192, layer_types: ['chunked_attention', 'full_attention'] });
    expect(chunked.slidingWindow).toBe(8192);
  });

  it('handles hybrid linear-attention (Qwen3-Next) and Mamba stacks', () => {
    const next = factsFromHfConfig({
      hidden_size: 2048,
      num_hidden_layers: 8,
      num_attention_heads: 16,
      num_key_value_heads: 2,
      head_dim: 256,
      full_attention_interval: 4,
      linear_num_value_heads: 32,
      linear_num_key_heads: 16,
      linear_key_head_dim: 128,
      linear_value_head_dim: 128,
      linear_conv_kernel_dim: 4,
    });
    expect(next.fullAttentionLayers).toBe(2);
    expect(next.kv?.recurrentLayers).toBe(6);
    expect(next.kv?.recurrentBytesPerSeq).toBe(6 * 4 * (32 * 128 * 128 + 3 * (2 * 16 * 128 + 32 * 128)));

    const defaults = factsFromHfConfig({ num_hidden_layers: 2, full_attention_interval: 2, linear_num_value_heads: 4 });
    expect(defaults.kv?.recurrentBytesPerSeq).toBe(4 * (4 * 128 * 128 + 3 * (2 * 4 * 128 + 4 * 128)));

    const jamba = factsFromHfConfig({ hidden_size: 256, num_hidden_layers: 8, num_attention_heads: 4, attn_layer_period: 4, attn_layer_offset: 2, mamba_d_state: 16, mamba_d_conv: 4, mamba_expand: 2 });
    expect(jamba.fullAttentionLayers).toBe(2);
    const dInner = 512;
    expect(jamba.kv?.recurrentBytesPerSeq).toBe(6 * 4 * (dInner * 16 + 3 * (dInner + 2 * 16)));

    const nemotron = factsFromHfConfig({ hidden_size: 128, num_hidden_layers: 5, num_attention_heads: 4, hybrid_override_pattern: 'M-M*?', ssm_state_size: 8, conv_kernel: 2, expand: 1, n_groups: 2 });
    expect(nemotron.fullAttentionLayers).toBe(2);
    expect(nemotron.kv?.recurrentLayers).toBe(2);

    const shortPattern = factsFromHfConfig({ num_hidden_layers: 3, num_attention_heads: 2, hybrid_override_pattern: 'M' });
    expect(shortPattern.fullAttentionLayers).toBe(2);
    // Defaults when nothing describes the state: d_state 128, conv 4, expand 2 × hidden 4096.
    const bare = factsFromHfConfig({ num_hidden_layers: 2, attn_layer_period: 2 });
    expect(bare.kv?.recurrentBytesPerSeq).toBe(4 * (8192 * 128 + 3 * (8192 + 2 * 128)));
    const mambaInner = factsFromHfConfig({ num_hidden_layers: 2, attn_layer_period: 2, mamba_d_inner: 100, state_size: 10, mamba_n_groups: 1 });
    expect(mambaInner.kv?.recurrentBytesPerSeq).toBe(4 * (100 * 10 + 3 * (100 + 20)));
  });

  it('Kimi Delta Attention: which layers keep a state, and its size, however the lab writes them', () => {
    const kv = (repo: string) => factsFromHfConfig(JSON.parse(readFileSync(path.join('data', 'models', repo, 'config.json'), 'utf8'))).kv;
    /** What vLLM 0.36 lays out: three short convolutions of 3 values in the model's type, a square per head in FP32. */
    const state = (heads: number, dim: number) => ({ convElems: 3 * 3 * heads * dim, ssmElems: heads * dim * dim, convBytes: 2, ssmBytes: 4 });

    // Kimi K3 lists its full-attention layers, from 1: 24 of 93.
    const kimi = kv('moonshotai__Kimi-K3');
    expect(kimi).toMatchObject({ groups: [{ layers: 24, keyLength: 576 }], recurrentLayers: 69, recurrentState: state(96, 128), latent: true });
    expect(kimi?.recurrentBytesPerSeq).toBe(69 * 6_733_824);
    expect(kimi?.own).toBeUndefined();

    // Ling 3 ends every group of 6 layers with one.
    const ling = kv('inclusionAI__Ling-3.0-flash');
    expect(ling).toMatchObject({ groups: [{ layers: 7 }], recurrentLayers: 35, recurrentState: state(32, 128) });

    // GLM-5.3-Flash names every layer's kind; it searches among keys summed up four at a time, so a request keeps a ring of new ones.
    const glm = kv('zai-org__GLM-5.3-Flash');
    expect(glm).toMatchObject({ groups: [{ layers: 11 }], recurrentLayers: 34, recurrentState: state(64, 128), own: { rings: 1, states: 0 } });
    expect((glm?.recurrentBytesPerSeq as number) / 34).toBe(4_489_216);
    // Qwen3.8-Flash-Next: a ring too, and the state of its word table.
    expect(kv('Qwen__Qwen3.8-Flash-Next')?.own).toEqual({ rings: 1, states: 1 });
  });

  it('linear attention without a list: groups of layers, what is left over is attention; sizes that are not written', () => {
    const ling = { hidden_size: 1024, num_attention_heads: 8, num_hidden_layers: 11, kv_lora_rank: 512, layer_group_size: 4 };
    // Layers 4 and 8 end their groups, 9 to 11 are left over.
    const old = factsFromHfConfig(ling);
    expect(old.fullAttentionLayers).toBe(5);
    // Ling 2.5 has the state alone, in the model's type.
    expect(old.kv).toMatchObject({ recurrentLayers: 6, recurrentState: { convElems: 0, ssmElems: 8 * 128 * 128, convBytes: 2, ssmBytes: 2 } });
    expect(factsFromHfConfig({ ...ling, head_dim: 64, short_conv_kernel_size: 4 }).kv?.recurrentState).toEqual({ convElems: 9 * 8 * 64, ssmElems: 8 * 64 * 64, convBytes: 2, ssmBytes: 4 });
    // Kimi Linear without sizes of its own.
    const kimi = factsFromHfConfig({ hidden_size: 1024, num_hidden_layers: 4, num_attention_heads: 8, linear_attn_config: { full_attn_layers: [4], num_heads: 8 } });
    expect(kimi.kv).toMatchObject({ recurrentLayers: 3, recurrentState: { convElems: 0, ssmElems: 8 * 128 * 128 } });
    // A search key that is not summed up needs no ring.
    const plain = factsFromHfConfig({ num_hidden_layers: 2, num_attention_heads: 8, kv_lora_rank: 512, index_head_dim: 128, layer_types: ['linear_attention', 'full_attention'], linear_num_value_heads: 4 });
    expect(plain.kv?.own).toEqual({ rings: 0, states: 0 });
  });

  describe('caches that hold more or less than one entry a token', () => {
    const settings = (repo: string) => JSON.parse(readFileSync(path.join('data', 'models', repo, 'config.json'), 'utf8')) as Record<string, unknown>;
    const plain = { kvHeads: 1, keyLength: 512, valueLength: 0, fp8: 584 };

    it('DeepSeek V4 Pro: the last 128 tokens plain, everything before in entries of 4 or 128 tokens, and the sums being filled', () => {
      const { kv } = factsFromHfConfig(settings('deepseek-ai__DeepSeek-V4-Pro-0813'));
      expect(kv?.latent).toBe(true);
      expect(kv?.groups).toEqual([
        { layers: 61, ...plain, window: 128 },
        { layers: 31, ...plain, every: 128 },
        { layers: 31, kvHeads: 1, keyLength: 1024, valueLength: 0, window: 128, bytes: 1024 * 4 },
        // The finer half searches: a key of 128 values for 4 tokens, and two groups being filled at a time.
        { layers: 30, ...plain, every: 4, index: { heads: 1, size: 32, bytes: 33 } },
        { layers: 30, kvHeads: 1, keyLength: 2048, valueLength: 0, window: 8, bytes: 2048 * 4 },
      ]);
    });

    it('DeepSeek V4.1 Flash: a few layers keep the entries for all, some a search key alone', () => {
      expect(factsFromHfConfig(settings('deepseek-ai__DeepSeek-V4.1-Flash')).kv?.groups).toEqual([
        { layers: 40, ...plain, window: 128 },
        { layers: 3, ...plain, every: 2, index: { heads: 1, size: 64, bytes: 66 } },
        { layers: 1, ...plain, every: 1, index: { heads: 1, size: 128, bytes: 132 } },
        { layers: 4, kvHeads: 1, keyLength: 0, valueLength: 0, index: { heads: 1, size: 128, bytes: 132 } },
      ]);
    });

    it('compressed attention with sizes left out: a latent of 512, a window of 128', () => {
      const { kv } = factsFromHfConfig({ num_hidden_layers: 2, compress_ratios: [1, 16, 16] });
      expect(kv?.groups).toEqual([
        { layers: 2, ...plain, window: 128 },
        { layers: 1, ...plain, every: 1 },
        { layers: 1, ...plain, every: 16, index: { heads: 1, size: 0, bytes: 0 } },
        { layers: 1, kvHeads: 1, keyLength: 2048, valueLength: 0, window: 32, bytes: 8192 },
      ]);
    });

    it('search keys: GLM-5.3 in every fourth layer, MiniMax M3 where it searches, none where it is switched off', () => {
      const glm = factsFromHfConfig(settings('zai-org__GLM-5.3')).kv?.groups;
      expect(glm?.map((g) => [g.layers, g.keyLength, g.index])).toEqual([
        [21, 576, { heads: 1, size: 128, bytes: 132 }],
        [57, 576, undefined],
      ]);
      // Those that share a search read what it found and are packed alike.
      expect(glm?.map((g) => [g.sparse, g.fp8])).toEqual([[true, 656], [true, 656]]);
      const m3 = settings('MiniMaxAI__MiniMax-M3');
      const searched = (c: Record<string, unknown>) => factsFromHfConfig(c).kv?.groups.map((g) => [g.layers, g.index]);
      expect(searched(m3)).toEqual([
        [3, undefined],
        [57, { heads: 4, size: 128 }],
      ]);
      const small = { num_hidden_layers: 4, num_attention_heads: 8, head_dim: 64 };
      expect(searched({ ...small, sparse_attention_config: { use_sparse_attention: false, sparse_index_dim: 32 } })).toEqual([[4, undefined]]);
      expect(searched({ ...small, sparse_attention_config: { sparse_index_dim: 32 } })).toEqual([[4, { heads: 1, size: 32 }]]);
      // DeepSeek V3.2 searches in every layer; keys summed up or not, 128 values of FP8 and a scale; Qwen4's with one head unless it says more.
      expect(searched({ ...small, index_head_dim: 128 })).toEqual([[4, { heads: 1, size: 128, bytes: 132 }]]);
      expect(searched({ ...small, index_head_dim: 128, index_kpool_compress: true })).toEqual([[4, { heads: 1, size: 128, bytes: 132 }]]);
      expect(searched({ ...small, index_head_dim: 128, index_kpool_compress: true, index_kpool: 4 })).toEqual([[4, { heads: 1, size: 32, bytes: 33 }]]);
      expect(searched({ ...small, indexer_head_dim: 128 })).toEqual([[4, { heads: 1, size: 128 }]]);
    });
  });

  describe('Inkling: windows and short convolutions, layers a token passes through several times', () => {
    // The settings of Inkling 2 Mini that say what is kept, as published.
    const locals = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22];
    const mini = { model_max_length: 1_048_576, hidden_size: 2304, num_hidden_layers: 24, num_attention_heads: 24, num_key_value_heads: 8, head_dim: 128, local_layer_ids: locals, sconv_kernel_size: 4, swa_head_dim: 128, swa_num_key_value_heads: 8, sliding_window_size: 1024, n_layers_per_attn_res_block: 6 };
    const loop_config = { core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64, is_varloop: false };
    const layers = (c: Record<string, unknown>) => factsFromHfConfig({ text_config: c }).kv?.groups;

    it('Inkling 2 Mini: 48 passes through 24 layers, each with keys, values and a convolution of its own', () => {
      const facts = factsFromHfConfig({ text_config: { ...mini, loop_config } });
      expect(facts.kv?.groups).toEqual([
        { layers: 40, kvHeads: 8, keyLength: 128, valueLength: 128, window: 1024 },
        // Two of 128 and two of 288 for a head, in 1024 values of BF16; whole on every card.
        { layers: 48, kvHeads: 1, keyLength: 0, valueLength: 0, window: 4, block: 4, bytes: 8 * 1024 * 2 },
        { layers: 8, kvHeads: 8, keyLength: 128, valueLength: 128 },
      ]);
      // What it says of the model itself stays.
      expect(facts).toMatchObject({ blockCount: 24, contextLength: 1_048_576, slidingWindow: 1024, slidingWindowLayers: 20, fullAttentionLayers: 4 });
      expect(loadShapeFromHfConfig({ text_config: { ...mini, loop_config } }).loop).toEqual({ from: 6, to: 18, passes: 3 });
      expect(loadShapeFromHfConfig({ text_config: mini })).not.toHaveProperty('loop');
      expect(layers(mini)?.map((g) => g.layers)).toEqual([20, 24, 4]);
    });

    it('the first Inkling splits its convolutions over the cards, and gives layers with a window heads of their own', () => {
      const { n_layers_per_attn_res_block: _, ...first } = { ...mini, hidden_size: 6144, num_attention_heads: 64, swa_num_key_value_heads: 16, sliding_window_size: 512 };
      expect(layers(first)).toEqual([
        { layers: 20, kvHeads: 16, keyLength: 128, valueLength: 128, window: 512 },
        { layers: 24, kvHeads: 8, keyLength: 0, valueLength: 0, window: 4, block: 4, bytes: 2048 * 2 },
        { layers: 4, kvHeads: 8, keyLength: 128, valueLength: 128 },
      ]);
      expect(layers({ ...first, use_sconv: false })?.map((g) => g.layers)).toEqual([20, 4]);
      // Sizes left out: 4096 wide, 8 heads of 128.
      expect(layers({ num_hidden_layers: 1, sconv_kernel_size: 4 })?.[1]).toMatchObject({ kvHeads: 8, bytes: 2048 * 2 });
    });

    it('GLM-5.4: 26 layers, then 28 twice, then 24', () => {
      const glm = { num_hidden_layers: 78, num_attention_heads: 64, kv_lora_rank: 512, loop_prelude_layers: 26, loop_layers: 28, loop_coda_layers: 24, loop_cycles: 2 };
      expect(loadShapeFromHfConfig({ text_config: glm }).loop).toEqual({ from: 26, to: 54, passes: 2 });
      expect(layers(glm)).toEqual([{ layers: 106, kvHeads: 1, keyLength: 576, valueLength: 0 }]);
      expect(layers({ ...glm, loop_cycles: 1 })).toMatchObject([{ layers: 78 }]);
    });
  });

  it('uses MLA latent sizes (DeepSeek) and expert counts', () => {
    const f = factsFromHfConfig({ num_hidden_layers: 2, num_attention_heads: 128, kv_lora_rank: 512, qk_rope_head_dim: 64, n_routed_experts: 256, num_experts_per_tok: 8, n_positions: 4096 });
    expect(f).toMatchObject({ headCountKv: 1, keyLength: 576, valueLength: 0, expertCount: 256, expertUsedCount: 8, contextLength: 4096 });
    const noRope = factsFromHfConfig({ num_hidden_layers: 1, kv_lora_rank: 512 });
    expect(noRope.keyLength).toBe(576);
  });

  it('reads the vision encoder (vision_config, Qwen2-VL style embed_dim / depth) and the expert FFN size', () => {
    expect(factsFromHfConfig({ num_hidden_layers: 1, vision_config: { embed_dim: 1280, depth: 32 }, expert_intermediate_size: 704 })).toMatchObject({
      visionEncoder: { hiddenSize: 1280, layers: 32 },
      expertFeedForwardLength: 704,
    });
    expect(factsFromHfConfig({ num_hidden_layers: 1, vision_config: { hidden_size: 1280 } }).visionEncoder).toBeUndefined();
  });

  it('key and value heads by every name vLLM knows', () => {
    for (const key of ['num_key_value_heads', 'num_attention_groups', 'multi_query_group_num', 'num_kv_heads', 'n_head_kv']) expect(factsFromHfConfig({ num_attention_heads: 32, [key]: 4 }).headCountKv, key).toBe(4);
    expect(factsFromHfConfig({ num_attention_heads: 32 }).headCountKv).toBe(32);
  });

  it('survives junk and alternative key names', () => {
    expect(factsFromHfConfig(null)).toEqual({});
    expect(factsFromHfConfig('x')).toEqual({});
    const gpt2 = factsFromHfConfig({ model_type: 'gpt2', n_embd: 768, n_layer: 12, n_head: 12, seq_length: 1024, num_local_experts: 8 });
    expect(gpt2).toMatchObject({ architecture: 'gpt2', embeddingLength: 768, blockCount: 12, headCount: 12, keyLength: 64, contextLength: 1024, expertCount: 8 });
    const bare = factsFromHfConfig({ d_model: 512, num_layers: 2 });
    expect(bare.kv?.groups).toEqual([{ layers: 2, kvHeads: 8, keyLength: 128, valueLength: 128 }]);
  });
});

describe('quantFromHfConfig', () => {
  it('names quantization methods and dtypes', () => {
    expect(quantFromHfConfig({ quantization_config: { quant_method: 'awq', bits: 4 } })).toBe('AWQ-4bit');
    expect(quantFromHfConfig({ quantization_config: { quant_method: 'GPTQ', w_bit: 8 } })).toBe('GPTQ-8bit');
    expect(quantFromHfConfig({ quantization_config: { quant_method: 'gptq' } })).toBe('GPTQ-4bit');
    expect(quantFromHfConfig({ quantization_config: { quant_method: 'bitsandbytes', load_in_4bit: true } })).toBe('BNB-4bit');
    expect(quantFromHfConfig({ quantization_config: { quant_method: 'bitsandbytes' } })).toBe('BNB-8bit');
    expect(quantFromHfConfig({ quantization_config: { quant_method: 'fp8' } })).toBe('FP8');
    expect(quantFromHfConfig({ quantization_config: {}, dtype: 'float32' })).toBe('F32');
    expect(quantFromHfConfig({ torch_dtype: 'int3' })).toBeUndefined();
    expect(quantFromHfConfig({})).toBeUndefined();
  });
});

describe('safetensorsParamCount', () => {
  let t: ReturnType<typeof tempDir>;
  beforeEach(() => {
    t = tempDir('gb-st-');
  });
  afterEach(() => t.cleanup());

  it('sums tensor shapes over shards, ignoring __metadata__', async () => {
    const a = writeSafetensors(path.join(t.dir, 'model-00001-of-00002.safetensors'), { tensors: { a: { dtype: 'BF16', shape: [4, 8] }, s: { dtype: 'F32', shape: [] } }, metadata: { format: 'pt' } });
    const b = writeSafetensors(path.join(t.dir, 'model-00002-of-00002.safetensors'), { tensors: { b: { dtype: 'F16', shape: [10] } } });
    expect(await safetensorsParamCount([a, b])).toBe(32 + 1 + 10);
  });

  it('rejects broken headers', async () => {
    const bad = path.join(t.dir, 'bad.safetensors');
    writeFileSync(bad, Buffer.alloc(16));
    await expect(safetensorsParamCount([bad])).rejects.toMatchObject({ code: 'MODEL_INVALID' });
    const notJson = path.join(t.dir, 'nj.safetensors');
    const buf = Buffer.alloc(8 + 4);
    buf.writeBigUInt64LE(4n, 0);
    buf.write('{{{{', 8);
    writeFileSync(notJson, buf);
    await expect(safetensorsParamCount([notJson])).rejects.toThrow();
    // A tensor entry without a shape counts as a scalar.
    const json = '{"x":{"dtype":"F32","data_offsets":[0,4]}}';
    const noShape = path.join(t.dir, 'ns.safetensors');
    const b2 = Buffer.alloc(8 + json.length + 4);
    b2.writeBigUInt64LE(BigInt(json.length), 0);
    b2.write(json, 8);
    writeFileSync(noShape, b2);
    expect(await safetensorsParamCount([noShape])).toBe(1);
  });
});
