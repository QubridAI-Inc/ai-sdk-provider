# Qubrid provider for the AI SDK

Use [Qubrid AI](https://www.qubrid.com) models in the [Vercel AI SDK](https://ai-sdk.dev): GPT-OSS, Nemotron, Qwen, DeepSeek, GLM, Kimi, MiniMax, and more, with one API key.

## Install

```bash
npm install @qubrid/ai-sdk-provider ai zod
```

It needs AI SDK 7 and Node.js 22 or newer. Create an API key in the [Qubrid console](https://app.qubrid.com) and export it:

```bash
export QUBRID_API_KEY="your-qubrid-api-key"
```

## Generate text

```ts
import { qubrid } from '@qubrid/ai-sdk-provider';
import { generateText } from 'ai';

const { text, providerMetadata } = await generateText({
  model: qubrid('openai/gpt-oss-120b'),
  prompt: 'Say hello in five words',
});

console.log(text);
console.log(providerMetadata?.qubrid?.costUsd); // what the call cost, in US dollars
```

Use any chat model ID from the [model list](https://www.qubrid.com/models). [Routes](https://www.qubrid.com/docs/named-routes) (`route/...`) and [presets](https://www.qubrid.com/docs/presets) (`preset/...`) work too.

## Stream

```ts
import { qubrid } from '@qubrid/ai-sdk-provider';
import { streamText } from 'ai';

const { textStream } = streamText({
  model: qubrid('openai/gpt-oss-120b'),
  prompt: 'Name three uses for a paper clip',
});

for await (const text of textStream) process.stdout.write(text);
```

Streamed replies don't include the cost. It is in **Inference logs** in the console.

## Call tools

```ts
import { qubrid } from '@qubrid/ai-sdk-provider';
import { generateText, isStepCount, tool } from 'ai';
import { z } from 'zod';

const { text } = await generateText({
  model: qubrid('openai/gpt-oss-120b'),
  prompt: 'What is the weather in Austin?',
  tools: {
    weather: tool({
      description: 'Get the weather in a city',
      inputSchema: z.object({ city: z.string() }),
      execute: async ({ city }) => `It is sunny in ${city}.`,
    }),
  },
  stopWhen: isStepCount(5),
});

console.log(text);
```

## Structured output

```ts
import { qubrid } from '@qubrid/ai-sdk-provider';
import { generateText, Output } from 'ai';
import { z } from 'zod';

const { output } = await generateText({
  model: qubrid('openai/gpt-oss-120b'),
  prompt: 'Which city has the Eiffel Tower?',
  output: Output.object({ schema: z.object({ name: z.string(), country: z.string() }) }),
});

console.log(output);
```

## Thinking

Many of these models think before they answer. The thinking is in `reasoningText`, and it counts toward `maxOutputTokens`. Set how much a model thinks with `reasoning`:

```ts
import { qubrid } from '@qubrid/ai-sdk-provider';
import { generateText } from 'ai';

const { text, reasoningText } = await generateText({
  model: qubrid('openai/gpt-oss-120b'),
  prompt: 'How many minutes are there from 9:47 to 13:15?',
  reasoning: 'low',
});
```

Models differ in [the levels they take](https://www.qubrid.com/docs/chat-completions).

## Embeddings

```ts
import { qubrid } from '@qubrid/ai-sdk-provider';
import { embed } from 'ai';

const { embedding } = await embed({
  model: qubrid.embeddingModel('BAAI/bge-large-en-v1.5'),
  value: 'GPUs by the hour',
});
```

## Settings

`qubrid` reads its settings from the environment. To set them in code, use `createQubrid`:

```ts
import { createQubrid } from '@qubrid/ai-sdk-provider';

const qubrid = createQubrid({ apiKey: process.env.MY_KEY });
```

| Setting | Environment variable | Default |
|---|---|---|
| `apiKey` | `QUBRID_API_KEY` | none, required |
| `baseURL` | `QUBRID_API_BASE` | `https://api.qubrid.com/v1` |
| `headers` | | none |
| `fetch` | | the built-in `fetch` |

Keep your key on the server. Never put it in code that runs in the browser.

## Help

Read the [Qubrid docs](https://www.qubrid.com/docs) or open an issue in this repository.
