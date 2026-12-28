import { describe, expect, it } from 'vitest';
import { factsFromHfConfig } from '../../src/model/hf-config';
import type { LoadShape, TensorInfo } from '../../src/model/weights-exact';
import { matricesOf, type MatrixModel } from '../../src/planner/matrices';
import { plannerModel, speedShapeOf } from '../../src/planner/model';
import { catalogModel } from '../helpers/catalog';

const t = (name: string, dtype: string, shape: number[]): TensorInfo => ({ name, dtype, shape });
const shape: LoadShape = { layers: 2, mtpLayers: 0, tiedEmbeddings: false, rope: [] };
const plain: MatrixModel = { hidden: 8, vocab: 100, experts: 0, perToken: 0 };
const of = (tensors: TensorInfo[], model: Partial<MatrixModel> = {}, s: Partial<LoadShape> = {}) => matricesOf(tensors, { ...shape, ...s }, { ...plain, ...model });
/** Both layers of a model, each with these tensors. */
const layers = (...each: [string, string, number[]][]) => [0, 1].flatMap((i) => each.map(([name, dtype, size]) => t(`model.layers.${i}.${name}.weight`, dtype, size)));

describe('matricesOf', () => {
  it('Q, K and V in one call, the gate and up projections in one, each split the way vLLM splits it', () => {
    const m = of([
      t('model.embed_tokens.weight', 'BF16', [100, 8]),
      ...layers(['self_attn.q_proj', 'BF16', [8, 8]], ['self_attn.k_proj', 'BF16', [4, 8]], ['self_attn.v_proj', 'BF16', [4, 8]], ['self_attn.o_proj', 'BF16', [8, 8]], ['mlp.gate_proj', 'BF16', [32, 8]], ['mlp.up_proj', 'BF16', [32, 8]], ['mlp.down_proj', 'BF16', [8, 32]]),
      t('model.layers.0.input_layernorm.weight', 'BF16', [8]),
      t('lm_head.weight', 'BF16', [100, 8]),
    ]);
    expect(m).toEqual({
      layers: [
        { split: 'out', out: 16, in: 8, format: 'bf16', attention: true, count: 2 },
        { split: 'in', out: 8, in: 8, format: 'bf16', attention: true, count: 2 },
        { split: 'out', out: 64, in: 8, format: 'bf16', attention: false, count: 2 },
        { split: 'in', out: 8, in: 32, format: 'bf16', attention: false, count: 2 },
      ],
      head: { out: 100, in: 8 },
    });
  });

  it('a tied head is the embedding; without either there is none', () => {
    const embedding = t('model.embed_tokens.weight', 'BF16', [100, 8]);
    expect(of([embedding], {}, { tiedEmbeddings: true }).head).toEqual({ out: 100, in: 8 });
    expect(of([embedding]).head).toBeUndefined();
    // Some checkpoints name the head differently: it has a row for every word and stands in no layer.
    expect(of([t('output.weight', 'BF16', [100, 8]), t('model.layers.0.mlp.fc.weight', 'BF16', [100, 8])]).head).toEqual({ out: 100, in: 8 });
  });

  it('formats: FP8, NVFP4, MXFP4 and INT4 hold 1, 2, 2 and 8 values an element', () => {
    const only = (...tensors: TensorInfo[]) => of(tensors).layers.map((x) => [x.format, x.out, x.in]);
    const down = 'model.layers.0.mlp.down_proj';
    expect(only(t(`${down}.weight`, 'F8_E4M3', [8, 32]))).toEqual([['fp8', 8, 32]]);
    expect(only(t(`${down}.weight`, 'F8_E5M2', [8, 32]))).toEqual([['fp8', 8, 32]]);
    expect(only(t(`${down}.weight`, 'I8', [8, 32]))).toEqual([['fp8', 8, 32]]);
    expect(only(t(`${down}.weight`, 'U8', [8, 16]), t(`${down}.weight_scale`, 'F32', [8, 1]))).toEqual([['nvfp4', 8, 32]]);
    expect(only(t(`${down}.weight`, 'U8', [8, 16]), t(`${down}.weight_scale`, 'F8_E8M0', [8, 1]))).toEqual([['mxfp4', 8, 32]]);
    expect(only(t(`${down}.weight`, 'I8', [8, 16]), t(`${down}.scale`, 'F8_E8M0', [8, 1]))).toEqual([['mxfp4', 8, 32]]);
    expect(only(t(`${down}.weight_packed`, 'I32', [8, 4]), t(`${down}.weight_shape`, 'I64', [2]))).toEqual([['int4', 8, 32]]);
    expect(only(t(`${down}.qweight`, 'I32', [8, 4]), t(`${down}.qzeros`, 'I32', [8, 1]))).toEqual([['int4', 8, 32]]);
  });

  it('what is only looked up or added, vision parts and the speculative head are no matrices of a step', () => {
    const none = of(
      [
        t('model.engram.0.weight', 'BF16', [1000, 8]),
        t('model.layers.0.mlp.down_proj.bias', 'BF16', [8, 1]),
        t('model.visual.blocks.0.attn.qkv.weight', 'BF16', [24, 8]),
        t('model.layers.2.mlp.down_proj.weight', 'BF16', [8, 32]),
      ],
      {},
      { mtpLayers: 1 },
    );
    expect(none).toEqual({ layers: [] });
  });

  it('routers and the first half of a low-rank pair stay whole on every card', () => {
    const m = of(layers(['mlp.gate', 'BF16', [16, 8]], ['self_attn.kv_a_proj_with_mqa', 'BF16', [6, 8]], ['self_attn.q_a_proj', 'BF16', [4, 8]], ['self_attn.q_b_proj', 'BF16', [32, 4]]));
    expect(m.layers.map((x) => [x.split, x.out])).toEqual([
      ['none', 16],
      ['none', 6],
      ['none', 4],
      ['out', 32],
    ]);
  });

  describe('experts', () => {
    const moe = { experts: 4, perToken: 2 };

    it('one matrix each, or all of a layer in one tensor: the same model', () => {
      const each = [0, 1].flatMap((l) => [0, 1, 2, 3].flatMap((e) => [t(`model.layers.${l}.mlp.experts.${e}.gate_proj.weight`, 'BF16', [16, 8]), t(`model.layers.${l}.mlp.experts.${e}.up_proj.weight`, 'BF16', [16, 8]), t(`model.layers.${l}.mlp.experts.${e}.down_proj.weight`, 'BF16', [8, 16])]));
      const fused = layers(['mlp.switch.gate_up_proj', 'BF16', [4, 32, 8]], ['mlp.switch.down_proj', 'BF16', [4, 8, 16]]);
      const experts = { layers: 2, count: 4, perToken: 2, hidden: 8, inner: 16, format: 'bf16' };
      expect(of(each, moe)).toEqual({ layers: [], experts });
      expect(of(fused, moe)).toEqual({ layers: [], experts });
    });

    it('in their own format, whatever the rest is in; shared experts are ordinary matrices', () => {
      const m = of([...layers(['mlp.experts.0.down_proj', 'F8_E4M3', [8, 48]], ['mlp.shared_experts.down_proj', 'BF16', [8, 16]]), t('model.layers.0.mlp.experts.0.down_proj.weight_scale', 'F32', [1]), t('model.layers.0.mlp.experts.0.norm.weight', 'BF16', [48])], { experts: 1, perToken: 1 });
      expect(m.experts).toMatchObject({ format: 'fp8', inner: 16 });
      expect(m.layers).toEqual([{ split: 'in', out: 8, in: 16, format: 'bf16', attention: false, count: 2 }]);
    });

    it('none where the settings do not say how many a token uses, or the names carry no layer', () => {
      expect(of(layers(['mlp.experts.0.down_proj', 'BF16', [8, 16]]), { experts: 1, perToken: 0 }).experts).toBeUndefined();
      expect(of([t('experts.down_proj', 'BF16', [4, 8, 16])], moe).experts).toMatchObject({ layers: 1 });
    });
  });
});

describe('layers a token passes through several times', () => {
  const loop = { from: 1, to: 2, passes: 3 };

  it('count as often as it does, experts too', () => {
    const tensors = layers(['self_attn.q_proj', 'BF16', [8, 8]], ['mlp.experts.0.down_proj', 'BF16', [8, 16]]);
    const m = of(tensors, { experts: 1, perToken: 1 }, { loop });
    expect(m.layers).toMatchObject([{ out: 8, count: 4 }]);
    // The inner size is of one expert, however often it runs.
    expect(m.experts).toEqual({ ...of(tensors, { experts: 1, perToken: 1 }).experts, layers: 4 });
  });

  it('in the number of layers of the speed too', () => {
    const [facts, tensors] = [factsFromHfConfig({ hidden_size: 8, num_hidden_layers: 2 }), layers(['mlp.up_proj', 'BF16', [32, 8]])];
    const speed = (s: Partial<LoadShape>) => speedShapeOf({}, plannerModel({}, facts, { ...shape, ...s }, tensors)).layers;
    expect([speed({}), speed({ loop })]).toEqual([2, 4]);
  });
});

describe('speedShapeOf on real checkpoints', () => {
  const read = async (repo: string) => {
    const { remote, model } = await catalogModel(repo);
    return speedShapeOf(remote.config, model);
  };

  it('gpt-oss-20b: experts in MXFP4, a router and the attention in BF16', async () => {
    const s = await read('openai/gpt-oss-20b');
    expect(s).toMatchObject({ layers: 24, hidden: 2880, heads: 64, architectures: ['GptOssForCausalLM'] });
    expect(s.matrices).toEqual({
      layers: [
        { split: 'none', out: 32, in: 2880, format: 'bf16', attention: false, count: 24 },
        // 64 query heads and 2 × 8 for keys and values, of 64 each.
        { split: 'out', out: 80 * 64, in: 2880, format: 'bf16', attention: true, count: 24 },
        { split: 'in', out: 2880, in: 64 * 64, format: 'bf16', attention: true, count: 24 },
      ],
      head: { out: 201_088, in: 2880 },
      experts: { layers: 24, count: 32, perToken: 4, hidden: 2880, inner: 2880, format: 'mxfp4' },
    });
    expect([s.ratios, s.topk, s.linearHeads, s.fp8]).toEqual([undefined, undefined, undefined, undefined]);
  });

  it('Kimi K3: 896 experts of which a token uses 16, in a hidden size of half the model’s', async () => {
    const s = await read('moonshotai/Kimi-K3');
    // Three matrices of 3 072 × 3 584, as if they were as wide as the model's 7 168.
    expect(s.matrices.experts).toEqual({ layers: 92, count: 896, perToken: 16, hidden: 7168, inner: 1536, format: 'mxfp4' });
    expect(s.architectures).toEqual(['KimiK3ForConditionalGeneration', 'KimiLinearForCausalLM']);
    expect(s.kv.recurrentLayers).toBe(69);
  });

  it('DeepSeek V4 Pro: how many tokens an entry of each layer stands for, its sparse attention, FP8 in blocks', async () => {
    const s = await read('deepseek-ai/DeepSeek-V4-Pro-0813');
    expect(s).toMatchObject({ ratios: { 4: 30, 128: 31 }, topk: 1024, fp8: 'block' });
    expect(s.matrices.experts).toEqual({ layers: 61, count: 384, perToken: 6, hidden: 7168, inner: 3072, format: 'mxfp4' });
  });

  it('Qwen3.5-9B: heads of its linear attention, and a head tied to nothing', async () => {
    const s = await read('Qwen/Qwen3.5-9B');
    expect(s).toMatchObject({ linearHeads: 32, inner: 12_288 });
    expect(s.matrices.experts).toBeUndefined();
    // Every matrix of a layer: 24 linear-attention layers and 8 ordinary ones.
    expect(s.matrices.layers.filter((m) => m.attention).map((m) => m.count)).toEqual([24, 8, 48, 24, 32]);
  });
});
