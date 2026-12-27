/** @type {import('@docusaurus/plugin-content-docs').SidebarsConfig} */
// Each channel opens with its overview (what it covers and how it flows), then goes down to one page per recipe.
const family = (label, overview, items) => ({type: 'category', label, link: {type: 'doc', id: overview}, items});
const group = (label, items) => ({type: 'category', label, items});

module.exports = {
  docs: [
    {type: 'category', label: 'Getting started', collapsed: false, items: ['index', 'quick-start', 'project-structure']},
    {type: 'category', label: 'Concepts', items: ['concepts/how-a-run-works', 'concepts/stages', 'concepts/idempotency']},
    {
      type: 'category',
      label: 'Modeling',
      items: [
        'modeling/overview',
        family('LLM recipes', 'modeling/llm/overview', [
          group('Examples and text', ['modeling/llm/sft', 'modeling/llm/instruction', 'modeling/llm/pretrain', 'modeling/llm/tokenizer']),
          group('Preferences', ['modeling/llm/dpo', 'modeling/llm/orpo', 'modeling/llm/simpo', 'modeling/llm/kto']),
          group('Rewards', ['modeling/llm/grpo', 'modeling/llm/agent-rl', 'modeling/llm/reward']),
          group('Distillation', ['modeling/llm/on-policy-distillation', 'modeling/llm/multi-teacher-on-policy-distillation']),
          group('Merge and quantize', ['modeling/llm/merge', 'modeling/llm/quantize']),
        ]),
        family('Decision recipes', 'modeling/decision/overview', ['modeling/decision/sft', 'modeling/decision/cispo', 'modeling/decision/export']),
        'modeling/embedding/contrastive',
        family('Speech recipes', 'modeling/speech/overview', ['modeling/speech/asr-cohere', 'modeling/speech/tts-piper', 'modeling/speech/tts-qwen', 'modeling/speech/wakeword']),
        'modeling/extending',
      ],
    },
    {
      type: 'category',
      label: 'Evaluation',
      items: [
        'evaluation/overview', 'evaluation/model-performance', 'evaluation/llm-performance', 'evaluation/benchmark', 'evaluation/custom', 'evaluation/compare', 'evaluation/decision',
        'evaluation/embedding', 'evaluation/wakeword', 'evaluation/contamination', 'evaluation/design', 'evaluation/survey',
      ],
    },
    {
      type: 'category',
      label: 'Data',
      items: ['data/overview', 'data/synthetic', 'data/speech', 'data/practices', 'data/lineages', 'data/design', 'data/survey'],
    },
    {
      type: 'category',
      label: 'Reference',
      items: ['reference/recipes', 'reference/config', 'reference/api', 'reference/cli', 'reference/settings', 'reference/references'],
    },
    {
      type: 'category',
      label: 'Experiments',
      items: [
        'experiments/overview',
        family('Decoder LLM', 'experiments/decoder-llm/overview', ['experiments/decoder-llm/jarvis-router']),
        family('Hybrid LLM (Gated DeltaNet)', 'experiments/hybrid-llm/overview', ['experiments/hybrid-llm/gateway-router']),
        family('Speech models', 'experiments/speech/overview', ['experiments/speech/jarvis-agent']),
      ],
    },
    {type: 'category', label: 'Operations', items: ['operations/jobs', 'operations/security']},
    {type: 'category', label: 'Contributing', items: ['contributing/development']},
  ],
};
