import { NoSuchModelError } from '@ai-sdk/provider';
import { embed, generateText, isStepCount, Output, streamText, tool } from 'ai';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { z } from 'zod';
import { createQubrid, qubrid } from '../src/index.js';

type Sent = { url: string; headers: Headers; body: Record<string, any> };

/** A provider whose requests are recorded and answered with the given replies, in order. */
function fake(...replies: Array<object | object[]>) {
  const sent: Sent[] = [];
  const provider = createQubrid({
    apiKey: 'test-key',
    fetch: async (url, init) => {
      const reply = replies[sent.length] ?? {};
      sent.push({ url: String(url), headers: new Headers(init?.headers), body: JSON.parse(String(init?.body)) });
      if (Array.isArray(reply)) {
        const text = [...reply.map((c) => `data: ${JSON.stringify(c)}\n\n`), 'data: [DONE]\n\n'].join('');
        return new Response(text, { headers: { 'content-type': 'text/event-stream' } });
      }
      const status = 'error' in reply ? 401 : 200;
      return new Response(JSON.stringify(reply), { status, headers: { 'content-type': 'application/json' } });
    },
  });
  return { provider, sent };
}

const usage = { prompt_tokens: 12, completion_tokens: 7, total_tokens: 19, completion_tokens_details: { reasoning_tokens: 3 } };
const answer = (message: object, finish_reason = 'stop', more: object = {}) => ({
  id: 'chatcmpl-1', object: 'chat.completion', created: 1, model: 'openai/gpt-oss-120b',
  choices: [{ index: 0, message: { role: 'assistant', ...message }, finish_reason }], usage, ...more,
});
const weather = tool({
  description: 'Get the weather in a city',
  inputSchema: z.object({ city: z.string() }),
  execute: async ({ city }) => `It is sunny in ${city}.`,
});

beforeEach(() => {
  vi.stubEnv('QUBRID_API_KEY', undefined);
  vi.stubEnv('QUBRID_API_BASE', undefined);
});
afterEach(() => vi.unstubAllEnvs());

describe('settings', () => {
  it('calls the Qubrid API with the key', async () => {
    const { provider, sent } = fake(answer({ content: 'Hello!' }));
    const { text } = await generateText({ model: provider('openai/gpt-oss-120b'), prompt: 'Hi' });
    expect(text).toBe('Hello!');
    expect(sent[0]!.url).toBe('https://api.qubrid.com/v1/chat/completions');
    expect(sent[0]!.headers.get('authorization')).toBe('Bearer test-key');
    expect(sent[0]!.body.model).toBe('openai/gpt-oss-120b');
  });

  it('reads the key and the address from the environment', async () => {
    vi.stubEnv('QUBRID_API_KEY', 'env-key');
    vi.stubEnv('QUBRID_API_BASE', 'https://example.test/v1/');
    let seen: [string, string | null] | undefined;
    const provider = createQubrid({
      headers: { 'X-Test': 'yes' },
      fetch: async (url, init) => {
        seen = [String(url), new Headers(init?.headers).get('authorization')];
        expect(new Headers(init?.headers).get('x-test')).toBe('yes');
        return Response.json(answer({ content: 'ok' }));
      },
    });
    await generateText({ model: provider('m'), prompt: 'Hi' });
    expect(seen).toEqual(['https://example.test/v1/chat/completions', 'Bearer env-key']);
  });

  it('says which key is missing, only when a model is called', async () => {
    const model = qubrid('openai/gpt-oss-120b');
    await expect(generateText({ model, prompt: 'Hi', maxRetries: 0 })).rejects.toThrow(/QUBRID_API_KEY/);
  });

  it('makes the same chat model in three ways, and no image models', () => {
    for (const model of [qubrid('m'), qubrid.languageModel('m'), qubrid.chatModel('m')]) {
      expect(model).toMatchObject({ modelId: 'm', provider: 'qubrid.chat', specificationVersion: 'v4' });
    }
    expect(() => qubrid.imageModel('m')).toThrow(NoSuchModelError);
  });
});

describe('replies', () => {
  it('returns thinking, usage and what the call cost', async () => {
    const { provider } = fake(answer({ content: '4', reasoning_content: 'Two and two.' }, 'stop', {
      qubrid_billing: { cost_usd: '0.0000125', model: 'openai/gpt-oss-120b', region: 'us-east-1', remaining_credits_usd: '9.5' },
    }));
    const result = await generateText({ model: provider('m'), prompt: '2 + 2?' });
    expect(result.reasoningText).toBe('Two and two.');
    expect(result.usage).toMatchObject({ inputTokens: 12, outputTokens: 7 });
    expect(result.providerMetadata?.qubrid).toEqual({ costUsd: 0.0000125, model: 'openai/gpt-oss-120b', region: 'us-east-1' });
  });

  it('streams text and thinking, and asks for usage', async () => {
    const chunk = (delta: object, finish_reason: string | null = null) => ({
      id: 'c', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [{ index: 0, delta, finish_reason }],
    });
    const { provider, sent } = fake([
      chunk({ role: 'assistant', reasoning_content: 'Hmm.' }), chunk({ content: 'Hel' }), chunk({ content: 'lo' }), chunk({}, 'stop'),
      { id: 'c', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [], usage },
    ]);
    const result = streamText({ model: provider('m'), prompt: 'Hi' });
    let text = '';
    for await (const part of result.textStream) text += part;
    expect(text).toBe('Hello');
    expect(await result.reasoningText).toBe('Hmm.');
    expect((await result.usage).outputTokens).toBe(7);
    expect(sent[0]!.body.stream_options).toEqual({ include_usage: true });
  });

  it('runs a tool and sends its result back with the thinking', async () => {
    const call = { id: 'call_1', type: 'function', function: { name: 'weather', arguments: '{"city":"Austin"}' } };
    const { provider, sent } = fake(
      answer({ content: null, reasoning_content: 'I need the weather.', tool_calls: [call] }, 'tool_calls'),
      answer({ content: 'It is sunny in Austin.' }),
    );
    const { text, steps } = await generateText({
      model: provider('m'), prompt: 'Weather in Austin?', tools: { weather }, stopWhen: isStepCount(3),
    });
    expect(text).toBe('It is sunny in Austin.');
    expect(steps).toHaveLength(2);
    expect(sent[1]!.body.messages.slice(1)).toMatchObject([
      { role: 'assistant', reasoning_content: 'I need the weather.', tool_calls: [{ id: 'call_1', function: { name: 'weather' } }] },
      { role: 'tool', tool_call_id: 'call_1', content: 'It is sunny in Austin.' },
    ]);
  });

  it('asks for a JSON schema for structured output', async () => {
    const { provider, sent } = fake(answer({ content: '{"name":"Paris","country":"France"}' }));
    const { output } = await generateText({
      model: provider('m'), prompt: 'Which city has the Eiffel Tower?',
      output: Output.object({ schema: z.object({ name: z.string(), country: z.string() }) }),
    });
    expect(output).toEqual({ name: 'Paris', country: 'France' });
    expect(sent[0]!.body.response_format).toMatchObject({ type: 'json_schema', json_schema: { schema: { type: 'object' } } });
  });

  it('sends reasoning effort and its own options', async () => {
    const { provider, sent } = fake(answer({ content: 'ok' }), answer({ content: 'ok' }));
    await generateText({ model: provider('m'), prompt: 'Hi', reasoning: 'low' });
    await generateText({ model: provider('preset/bot'), prompt: 'Hi', providerOptions: { qubrid: { reasoningEffort: 'max', variables: { name: 'Ada' } } } });
    expect(sent[0]!.body.reasoning_effort).toBe('low');
    expect(sent[1]!.body).toMatchObject({ model: 'preset/bot', reasoning_effort: 'max', variables: { name: 'Ada' } });
  });

  it("shows the API's own error message", async () => {
    const { provider } = fake({ error: { message: 'Invalid or missing API key', type: 'authentication_error', param: null, code: 'invalid_api_key' } });
    await expect(generateText({ model: provider('m'), prompt: 'Hi', maxRetries: 0 })).rejects.toThrow('Invalid or missing API key');
  });

  it('makes embeddings', async () => {
    const { provider, sent } = fake({ object: 'list', data: [{ index: 0, embedding: [0.1, 0.2] }], usage: { prompt_tokens: 3 } });
    const { embedding } = await embed({ model: provider.embeddingModel('text-embedding-v4'), value: 'Hello' });
    expect(embedding).toEqual([0.1, 0.2]);
    expect(sent[0]!.url).toBe('https://api.qubrid.com/v1/embeddings');
  });
});
