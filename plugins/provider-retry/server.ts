import {
  readRetryDiagnostic,
  retryDiagnosticContract,
} from "./src/diagnostics.js";
import {
  retryAvailabilityMethod,
  retryAvailabilitySchema,
  type RetryAvailability,
} from "./src/retry-contract.js";
import type { BbPluginApi, PluginTurnFailedEvent } from "@get-bb/plugin-sdk";
import { registerProviderRetryCli } from "./src/cli.js";
import {
  DEFAULT_MAXIMUM_WAIT_MS,
  decideRetry,
  isRateLimitFailure,
  type RetryDecision,
} from "./src/retry-policy.js";

const FALLBACK_CONTEXT_MAX_CHARS = 46_000;
const FALLBACK_PROGRESS_PREFIX = "provider-fallback:";

interface ProviderFallbackProgress {
  lastAttemptNumber: number;
  lastRequestId: string;
  visitedProviderIds: string[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseFallbackGroups(value: string): string[][] {
  let parsed: unknown;
  try {
    parsed = JSON.parse(value);
  } catch {
    return [];
  }
  if (!Array.isArray(parsed) || parsed.length < 1 || parsed.length > 12) {
    return [];
  }
  const allProviderIds = new Set<string>();
  const groups: string[][] = [];
  for (const value of parsed) {
    if (!Array.isArray(value) || value.length < 2 || value.length > 12) {
      return [];
    }
    const providerIds = value.filter(
      (entry): entry is string =>
        typeof entry === "string" && entry.trim().length > 0,
    );
    if (
      providerIds.length !== value.length ||
      new Set(providerIds).size !== providerIds.length ||
      providerIds.some((providerId) => allProviderIds.has(providerId))
    ) {
      return [];
    }
    for (const providerId of providerIds) allProviderIds.add(providerId);
    groups.push(providerIds);
  }
  return groups;
}

function fallbackGroupFor(
  groups: readonly (readonly string[])[],
  providerId: string,
): readonly string[] | null {
  return groups.find((group) => group.includes(providerId)) ?? null;
}

function parseFallbackProgress(value: unknown): ProviderFallbackProgress {
  if (!isRecord(value) || !Array.isArray(value.visitedProviderIds)) {
    return {
      lastAttemptNumber: 0,
      lastRequestId: "",
      visitedProviderIds: [],
    };
  }
  const visitedProviderIds = value.visitedProviderIds.filter(
    (providerId): providerId is string =>
      typeof providerId === "string" && providerId.length > 0,
  );
  return {
    lastAttemptNumber:
      typeof value.lastAttemptNumber === "number" ? value.lastAttemptNumber : 0,
    lastRequestId:
      typeof value.lastRequestId === "string" ? value.lastRequestId : "",
    visitedProviderIds,
  };
}

function conversationLines(rows: readonly unknown[]): string[] {
  const lines: string[] = [];
  for (const value of rows) {
    if (!isRecord(value)) continue;
    if (
      value.kind === "conversation" &&
      (value.role === "user" || value.role === "assistant") &&
      typeof value.text === "string"
    ) {
      lines.push(`${value.role.toUpperCase()}: ${value.text}`);
      if (isRecord(value.attachments)) {
        const counts = [
          ["webImages", value.attachments.webImages],
          ["localImages", value.attachments.localImages],
          ["localFiles", value.attachments.localFiles],
        ].filter((entry) => typeof entry[1] === "number" && entry[1] > 0);
        if (counts.length > 0) {
          lines.push(
            `ATTACHMENTS OMITTED FROM TRANSFER: ${counts.map(([name, count]) => `${String(name)}=${String(count)}`).join(", ")}`,
          );
        }
      }
    }
    if (Array.isArray(value.children)) {
      lines.push(...conversationLines(value.children));
    }
  }
  return lines;
}

function truncateContext(text: string): string {
  if (text.length <= FALLBACK_CONTEXT_MAX_CHARS) return text;
  let start = text.length - FALLBACK_CONTEXT_MAX_CHARS;
  const codeUnit = text.charCodeAt(start);
  if (codeUnit >= 0xdc00 && codeUnit <= 0xdfff) start += 1;
  return `[Earlier conversation omitted.\n${text.slice(start)}`;
}

function nextProvider(
  chain: readonly string[],
  currentProviderId: string,
  visitedProviderIds: ReadonlySet<string>,
): string | null {
  const currentIndex = chain.indexOf(currentProviderId);
  if (currentIndex < 0) return null;
  for (let offset = 1; offset <= chain.length; offset += 1) {
    const candidate = chain[(currentIndex + offset) % chain.length];
    if (candidate !== undefined && !visitedProviderIds.has(candidate)) {
      return candidate;
    }
  }
  return null;
}

async function continueWithNextProvider(
  bb: BbPluginApi,
  event: PluginTurnFailedEvent,
  chain: readonly string[],
): Promise<
  | { kind: "exhausted" }
  | { kind: "retried"; providerId: string }
  | { kind: "not-applicable" }
> {
  const thread = await bb.sdk.threads.get({ threadId: event.threadId });
  if (thread.environmentId === null) return { kind: "not-applicable" };
  const progressKey = `${FALLBACK_PROGRESS_PREFIX}${event.threadId}`;
  const saved = parseFallbackProgress(
    await bb.storage.kv.get<unknown>(progressKey),
  );
  if (
    saved.lastRequestId === event.requestId &&
    saved.lastAttemptNumber === event.attemptNumber
  ) {
    return { kind: "exhausted" };
  }
  const isNewTurn =
    event.attemptNumber === 1 && saved.lastRequestId !== event.requestId;
  const visited = new Set(isNewTurn ? [] : saved.visitedProviderIds);
  const currentProviderId = thread.providerId;
  visited.add(currentProviderId);
  const persistProgress = () =>
    bb.storage.kv.set(progressKey, {
      lastAttemptNumber: event.attemptNumber,
      lastRequestId: event.requestId,
      visitedProviderIds: [...visited],
    });

  while (true) {
    const targetProviderId = nextProvider(chain, currentProviderId, visited);
    if (targetProviderId === null) {
      await persistProgress();
      return { kind: "exhausted" };
    }
    visited.add(targetProviderId);
    await persistProgress();
    try {
      const [options, timeline] = await Promise.all([
        bb.sdk.providers.models({
          environmentId: thread.environmentId,
          providerId: targetProviderId,
          signal: AbortSignal.timeout(15_000),
        }),
        bb.sdk.threads.timeline({
          threadId: thread.id,
          segmentLimit: "200",
          deferContent: "false",
          includeNestedRows: "true",
          signal: AbortSignal.timeout(15_000),
        }),
      ]);
      const model =
        options.models.find((candidate) => candidate.isDefault) ??
        options.models[0];
      const transcript = conversationLines(timeline.rows).join("\n\n");
      if (!model || transcript.length === 0) {
        visited.delete(targetProviderId);
        await persistProgress();
        return { kind: "not-applicable" };
      }
      await bb.sdk.threads.experimental_retryWithProvider({
        threadId: thread.id,
        turnRequestId: event.requestId,
        providerId: targetProviderId,
        model: model.id,
        reasoningLevel: model.defaultReasoningEffort,
        handoffContext: truncateContext(transcript),
        reason: `Fallback to ${targetProviderId}`,
      });
      return { kind: "retried", providerId: targetProviderId };
    } catch (error) {
      bb.log.warn(
        `Provider fallback ${currentProviderId} -> ${targetProviderId} failed for ${thread.id}: ${String(error)}`,
      );
      try {
        const refreshed = await bb.sdk.threads.get({ threadId: thread.id });
        if (refreshed.providerId === targetProviderId) {
          return { kind: "retried", providerId: targetProviderId };
        }
      } catch {
        return { kind: "not-applicable" };
      }
      visited.delete(targetProviderId);
      await persistProgress();
      return { kind: "not-applicable" };
    }
  }
}

const MAXIMUM_WAIT_OPTIONS = ["6 hours", "24 hours", "No limit"] as const;

function maximumWaitMs(value: string): number | null {
  switch (value) {
    case "6 hours":
      return DEFAULT_MAXIMUM_WAIT_MS;
    case "24 hours":
      return 24 * 60 * 60 * 1_000;
    case "No limit":
      return null;
    default:
      throw new Error(
        `Unsupported maximum provider retry wait: ${String(value)}`,
      );
  }
}

export default async function plugin(bb: BbPluginApi) {
  const settings = bb.settings.define({
    maximumWait: {
      type: "select",
      label: "Maximum automatic wait",
      description:
        "Do not schedule a subscription-limit retry when its reset is farther away than this.",
      options: [...MAXIMUM_WAIT_OPTIONS],
      default: "6 hours",
    },
    fallbackEnabled: {
      type: "boolean",
      label: "Fallback across providers",
      description:
        "Continue rate-limited turns through the configured provider cycle in the same thread.",
      default: false,
    },
    fallbackProviderGroups: {
      type: "string",
      label: "Provider fallback groups",
      description:
        'JSON array of independent ordered provider groups, for example [["codex","acp-codex-jarvis"],["acp-antigravity-2","acp-antigravity-3"]]. A group is used only when its target is available in the thread environment.',
      experimental_multiline: true,
      default: "[]",
    },
  });
  const initialSettings = await settings.get();
  let maximumWait = maximumWaitMs(initialSettings.maximumWait);
  let fallbackEnabled = initialSettings.fallbackEnabled;
  let fallbackGroups = parseFallbackGroups(
    initialSettings.fallbackProviderGroups,
  );
  settings.onChange((next) => {
    maximumWait = maximumWaitMs(next.maximumWait);
    fallbackEnabled = next.fallbackEnabled;
    fallbackGroups = parseFallbackGroups(next.fallbackProviderGroups);
  });

  bb.events.on("thread.idle", async ({ thread }) => {
    await bb.storage.kv.delete(`${FALLBACK_PROGRESS_PREFIX}${thread.id}`);
  });

  bb.rpc.register(
    retryDiagnosticContract,
    {
      "decision.get": ({ threadId }) => readRetryDiagnostic(bb, threadId),
    },
    {
      experimental_discoverable: true,
      experimental_description:
        "The last automatic retry decision for a thread, recorded after a scheduled retry is queued. A plugin that re-runs failed work waits for the decision on its failed request before re-running it.",
    },
  );
  bb.events.on("turn.failed", async (event) => {
    if (fallbackEnabled && isRateLimitFailure(event)) {
      const thread = await bb.sdk.threads.get({ threadId: event.threadId });
      const fallbackGroup = fallbackGroupFor(fallbackGroups, thread.providerId);
      if (fallbackGroup !== null) {
        const fallback = await continueWithNextProvider(
          bb,
          event,
          fallbackGroup,
        );
        if (fallback.kind === "retried") {
          await bb.storage.kv.set(`decision:${event.threadId}`, {
            requestId: event.requestId,
            observedAt: Date.now(),
            availability: { kind: "not-routed" },
            decision: {
              kind: "retry",
              sendAt: Date.now(),
              reason: "Rate limited",
            },
          });
          return;
        }
        if (fallback.kind === "exhausted") {
          await bb.storage.kv.set(`decision:${event.threadId}`, {
            requestId: event.requestId,
            observedAt: Date.now(),
            availability: { kind: "not-routed" },
            decision: { kind: "decline", reason: "provider-cycle-exhausted" },
          });
          return;
        }
      }
    }
    let availability: RetryAvailability = { kind: "not-routed" };
    if (isRateLimitFailure(event)) {
      const sources = await bb.sdk.plugins.experimental_discoverRpc({
        method: retryAvailabilityMethod,
      });
      for (const source of sources) {
        try {
          const result = await bb.sdk.plugins.callRpc({
            pluginId: source.pluginId,
            method: retryAvailabilityMethod,
            input: { threadId: event.threadId, requestId: event.requestId },
            outputSchema: retryAvailabilitySchema,
            signal: AbortSignal.timeout(5_000),
          });
          if (result.kind !== "not-routed") {
            availability = result;
            break;
          }
        } catch (error) {
          bb.log.warn(
            `Retry availability failed for ${event.threadId}: ${String(error)}`,
          );
          availability = { kind: "unavailable", reason: "source-unavailable" };
        }
      }
    }
    const decision = decideRetry({
      availability,
      failure: event,
      maximumWaitMs: maximumWait,
      now: Date.now(),
      random: Math.random(),
    });
    const recordDecision = () =>
      bb.storage.kv.set(`decision:${event.threadId}`, {
        requestId: event.requestId,
        observedAt: Date.now(),
        availability,
        decision,
      });
    if (decision.kind === "decline") {
      await recordDecision();
      bb.log.info(
        `Automatic retry skipped for ${event.threadId}: ${decision.reason}${availability.kind === "unavailable" ? ` (${availability.reason})` : ""}.`,
      );
      return;
    }
    await bb.sdk.threads.retry({
      threadId: event.threadId,
      turnRequestId: event.requestId,
      sendAt: decision.sendAt,
      reason: decision.reason,
    });
    await recordDecision();
  });

  registerProviderRetryCli(bb);
}
