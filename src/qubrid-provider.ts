import {
  createOpenAICompatible,
  type MetadataExtractor,
  type OpenAICompatibleEmbeddingModelOptions,
  type OpenAICompatibleLanguageModelChatOptions,
} from '@ai-sdk/openai-compatible';
import { type EmbeddingModelV4, type JSONObject, type LanguageModelV4, NoSuchModelError, type ProviderV4 } from '@ai-sdk/provider';
import { type FetchFunction, isRecord, loadApiKey, loadOptionalSetting, withoutTrailingSlash } from '@ai-sdk/provider-utils';

/** Options for chat models, under `providerOptions.qubrid`. */
export type QubridChatOptions = OpenAICompatibleLanguageModelChatOptions;

/** Options for embedding models, under `providerOptions.qubrid`. */
export type QubridEmbeddingOptions = OpenAICompatibleEmbeddingModelOptions;

/** What a reply says about its call, under `providerMetadata.qubrid`. Streamed replies don't have it. */
export type QubridMetadata = {
  /** What the call cost, in US dollars. */
  costUsd?: number;
  /** The model that answered. */
  model?: string;
  /** Where it ran, as a region code. */
  region?: string;
};

export interface QubridProviderSettings {
  /** Your Qubrid API key. Defaults to the `QUBRID_API_KEY` environment variable, read when a model is called. */
  apiKey?: string;
  /** The API's address. Defaults to `QUBRID_API_BASE`, or `https://api.qubrid.com/v1`. */
  baseURL?: string;
  /** Extra headers for every request. */
  headers?: Record<string, string>;
  /** A `fetch` of your own, for example for tests or a proxy. */
  fetch?: FetchFunction;
}

export interface QubridProvider extends ProviderV4 {
  /** A chat model, such as `qubrid('openai/gpt-oss-120b')`. Routes (`route/...`) and presets (`preset/...`) work too. */
  (modelId: string): LanguageModelV4;
  /** The same as calling the provider. */
  languageModel(modelId: string): LanguageModelV4;
  /** The same as calling the provider. */
  chatModel(modelId: string): LanguageModelV4;
  /** An embedding model. */
  embeddingModel(modelId: string): EmbeddingModelV4;
}

function billing(body: unknown): { qubrid: JSONObject } | undefined {
  const bill = isRecord(body) ? body.qubrid_billing : undefined;
  if (!isRecord(bill)) return undefined;
  const cost = Number(bill.cost_usd ?? Number.NaN);
  const found: JSONObject = {};
  if (Number.isFinite(cost)) found.costUsd = cost;
  if (typeof bill.model === 'string') found.model = bill.model;
  if (typeof bill.region === 'string') found.region = bill.region;
  return { qubrid: found };
}

const metadataExtractor: MetadataExtractor = {
  extractMetadata: async ({ parsedBody }) => billing(parsedBody),
  createStreamExtractor: () => {
    let found: { qubrid: JSONObject } | undefined;
    return {
      processChunk: (chunk) => {
        found = billing(chunk) ?? found;
      },
      buildMetadata: () => found,
    };
  },
};

/** Creates a Qubrid provider with your own settings. */
export function createQubrid(settings: QubridProviderSettings = {}): QubridProvider {
  const baseURL =
    withoutTrailingSlash(
      loadOptionalSetting({ settingValue: settings.baseURL, environmentVariableName: 'QUBRID_API_BASE' }),
    ) ?? 'https://api.qubrid.com/v1';

  const base = createOpenAICompatible({
    name: 'qubrid',
    baseURL,
    apiKey: () =>
      loadApiKey({ apiKey: settings.apiKey, environmentVariableName: 'QUBRID_API_KEY', description: 'Qubrid' }),
    headers: settings.headers,
    fetch: settings.fetch,
    includeUsage: true,
    supportsStructuredOutputs: true,
    metadataExtractor,
  });

  const chatModel = (modelId: string): LanguageModelV4 => base.chatModel(modelId);

  return Object.assign((modelId: string) => chatModel(modelId), {
    specificationVersion: 'v4' as const,
    languageModel: chatModel,
    chatModel,
    embeddingModel: (modelId: string): EmbeddingModelV4 => base.embeddingModel(modelId),
    imageModel: (modelId: string): never => {
      throw new NoSuchModelError({ modelId, modelType: 'imageModel' });
    },
  });
}

/** The default Qubrid provider. It reads your key from `QUBRID_API_KEY`. */
export const qubrid: QubridProvider = createQubrid();
