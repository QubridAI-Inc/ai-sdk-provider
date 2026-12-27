// Calls the live API: QUBRID_API_KEY=qb_... npm run test:live
// QUBRID_TEST_MODELS and QUBRID_TEST_EMBEDDING_MODEL pick other models.
import { embedMany, generateText, isStepCount, Output, streamText, tool } from 'ai';
import { describe, expect, it } from 'vitest';
import { z } from 'zod';
import { qubrid } from '../src/index.js';

const models = (process.env.QUBRID_TEST_MODELS ?? 'openai/gpt-oss-120b').split(',');
const embeddingModel = process.env.QUBRID_TEST_EMBEDDING_MODEL;
const weather = tool({
  description: 'Get the weather in a city',
  inputSchema: z.object({ city: z.string() }),
  execute: async ({ city }) => ({ city, sky: 'sunny', celsius: 31 }),
});

describe.concurrent.each(models)('%s', { timeout: 90_000 }, (id) => {
  const model = qubrid(id);
  const maxOutputTokens = 4000;

  it('answers and says what it cost', async () => {
    const result = await generateText({ model, maxOutputTokens, prompt: 'Answer with one word: what is the capital of France?' });
    expect(result.text).toContain('Paris');
    expect(result.usage.outputTokens).toBeGreaterThan(0);
    expect(result.providerMetadata?.qubrid?.costUsd).toBeGreaterThanOrEqual(0);
  });

  it('streams', async () => {
    const result = streamText({ model, maxOutputTokens, prompt: 'Count from 1 to 10, separated by commas.' });
    let parts = 0;
    let text = '';
    for await (const part of result.textStream) {
      parts += 1;
      text += part;
    }
    expect(text.replaceAll(' ', '')).toContain('8,9,10');
    expect(parts).toBeGreaterThan(1);
    expect((await result.usage).outputTokens).toBeGreaterThan(0);
  });

  for (const streamed of [false, true]) {
    it(`runs a tool and answers${streamed ? ', streaming' : ''}`, async () => {
      const options = { model, maxOutputTokens, tools: { weather }, stopWhen: isStepCount(4), prompt: 'What is the weather in Austin? Use the tool.' };
      const result = streamed ? streamText(options) : await generateText(options);
      const steps = await result.steps;
      expect(steps[0]!.toolCalls[0]).toMatchObject({ toolName: 'weather', input: { city: expect.stringContaining('Austin') } });
      expect(await result.text).toMatch(/sunny|31/i);
    });
  }

  it('makes one forced tool call', async () => {
    const result = await generateText({ model, maxOutputTokens, tools: { weather }, toolChoice: 'required', prompt: 'What is the weather in Austin?' });
    expect(result.toolCalls).toHaveLength(1);
  });

  it('returns structured output', async () => {
    const { output } = await generateText({
      model, maxOutputTokens, prompt: 'Which city has the Eiffel Tower? Answer as JSON with name and country.',
      output: Output.object({ schema: z.object({ name: z.string(), country: z.string() }) }),
    });
    expect(output).toEqual({ name: 'Paris', country: 'France' });
  });
});

it.runIf(embeddingModel)('makes embeddings', { timeout: 30_000 }, async () => {
  const { embeddings } = await embedMany({ model: qubrid.embeddingModel(embeddingModel!), values: ['GPUs by the hour.', 'A cat.'] });
  expect(embeddings).toHaveLength(2);
  expect(embeddings[0]!.length).toBeGreaterThan(100);
});
