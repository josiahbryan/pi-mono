/**
 * Message Middleware Example
 *
 * Demonstrates a practical "middleware-style" extension that can:
 * 1) Pre-process user input before agent handling (`input` event)
 * 2) Post-process tool outputs before they are returned to the model (`tool_result` event)
 * 3) Observe agent/message/tool lifecycle events for telemetry
 * 4) Make its own direct LLM inference calls using the currently selected pi model + auth
 *
 * Usage:
 *   pi -e ./packages/coding-agent/examples/extensions/message-middleware.ts
 *
 * Optional flag:
 *   --middleware-auto-infer   Run a short inference after each completed assistant response
 *
 * Commands:
 *   /middleware-status        Show counters + last inference output
 *   /middleware-infer-last    Run one-off inference on the latest assistant reply
 *
 * Input pre-processing:
 *   ?mw <prompt>              Rewrites your prompt before it reaches the agent
 */

import { complete } from "@mariozechner/pi-ai";
import type { ExtensionAPI, ExtensionContext, ToolResultEvent } from "@mariozechner/pi-coding-agent";

type EventCounters = {
	input: number;
	agentStart: number;
	agentEnd: number;
	messageStart: number;
	messageUpdate: number;
	messageEnd: number;
	toolCall: number;
	toolResult: number;
};

const MAX_TOOL_TEXT_LENGTH = 6000;

const INFERENCE_SYSTEM_PROMPT = `You are a middleware analyzer.
Given one assistant response, produce a compact report with exactly 3 lines:
1) intent: <short phrase>
2) risk: <low|medium|high> - <one reason>
3) follow_up: <one suggested next question>`;

function redactSecrets({ text }: { text: string }): string {
	let result = text;

	// Basic API key/token redaction patterns for demo purposes.
	result = result.replace(/\bsk-[A-Za-z0-9_-]{16,}\b/g, "[REDACTED_OPENAI_KEY]");
	result = result.replace(/\bghp_[A-Za-z0-9]{20,}\b/g, "[REDACTED_GITHUB_TOKEN]");
	result = result.replace(/\bAKIA[0-9A-Z]{16}\b/g, "[REDACTED_AWS_KEY]");

	return result;
}

function truncateToolText({ text }: { text: string }): { text: string; truncated: boolean } {
	if (text.length <= MAX_TOOL_TEXT_LENGTH) {
		return { text, truncated: false };
	}

	const keep = Math.floor(MAX_TOOL_TEXT_LENGTH / 2);
	const head = text.slice(0, keep);
	const tail = text.slice(-keep);
	const truncatedText =
		`${head}\n\n[... middleware truncated large tool output (${text.length} chars) ...]\n\n` + `${tail}`;
	return { text: truncatedText, truncated: true };
}

function processToolResultContent({
	event,
}: {
	event: ToolResultEvent;
}): { content: ToolResultEvent["content"]; changed: boolean; hadTruncation: boolean } {
	let changed = false;
	let hadTruncation = false;

	const nextContent = event.content.map((part) => {
		if (part.type !== "text") {
			return part;
		}

		const redacted = redactSecrets({ text: part.text });
		const { text: truncated, truncated: wasTruncated } = truncateToolText({ text: redacted });

		if (redacted !== part.text || wasTruncated) {
			changed = true;
		}
		if (wasTruncated) {
			hadTruncation = true;
		}

		return {
			...part,
			text: truncated,
		};
	});

	return { content: nextContent, changed, hadTruncation };
}

function extractTextBlocks({
	content,
}: {
	content: unknown;
}): string {
	if (!Array.isArray(content)) {
		return "";
	}

	const parts: string[] = [];
	for (const block of content) {
		if (!block || typeof block !== "object") {
			continue;
		}
		const maybeText = block as { type?: string; text?: string };
		if (maybeText.type === "text" && typeof maybeText.text === "string") {
			parts.push(maybeText.text);
		}
	}
	return parts.join("\n").trim();
}

type SessionMessageEntry = {
	type: "message";
	message?: {
		role?: string;
		content?: unknown;
		stopReason?: string;
	};
};

function findLastAssistantText({ branch }: { branch: unknown[] }): string | undefined {
	for (let i = branch.length - 1; i >= 0; i--) {
		const entry = branch[i];
		if (!entry || typeof entry !== "object") {
			continue;
		}
		const messageEntry = entry as SessionMessageEntry;
		if (messageEntry.type !== "message") {
			continue;
		}
		const msg = messageEntry.message;
		if (!msg || msg.role !== "assistant") {
			continue;
		}
		// Include messages without stopReason; skip only explicitly incomplete terminal states.
		const stopReason = msg.stopReason;
		if (stopReason && stopReason !== "stop" && stopReason !== "length") {
			continue;
		}
		const text = extractTextBlocks({ content: msg.content });
		if (text.length > 0) {
			return text;
		}
	}
	return undefined;
}

async function runInferenceOnText({
	text,
	ctx,
}: {
	text: string;
	ctx: ExtensionContext;
}): Promise<string> {
	if (!ctx.model) {
		throw new Error("No model selected");
	}

	const apiKey = await ctx.modelRegistry.getApiKey(ctx.model);
	if (!apiKey) {
		throw new Error(`No API key configured for ${ctx.model.provider}/${ctx.model.id}`);
	}

	const response = await complete(
		ctx.model,
		{
			systemPrompt: INFERENCE_SYSTEM_PROMPT,
			messages: [
				{
					role: "user",
					content: [{ type: "text", text }],
					timestamp: Date.now(),
				},
			],
		},
		{ apiKey },
	);

	const result = response.content
		.filter((block): block is { type: "text"; text: string } => block.type === "text")
		.map((block) => block.text)
		.join("\n")
		.trim();

	return result || "No inference output";
}

export default function (pi: ExtensionAPI) {
	const counters: EventCounters = {
		input: 0,
		agentStart: 0,
		agentEnd: 0,
		messageStart: 0,
		messageUpdate: 0,
		messageEnd: 0,
		toolCall: 0,
		toolResult: 0,
	};

	let lastInference: string | undefined;

	pi.registerFlag("middleware-auto-infer", {
		description: "Run post-response inference after each assistant completion",
		type: "boolean",
		default: false,
	});

	// PRE-PROCESS: transform incoming user text before normal processing.
	pi.on("input", (event) => {
		counters.input += 1;

		if (event.source === "extension") {
			return { action: "continue" };
		}

		if (event.text.startsWith("?mw ")) {
			const rewritten = event.text.slice(4).trim();
			if (!rewritten) {
				return { action: "handled" };
			}
			return {
				action: "transform",
				text: `Please answer concisely and structure output as bullets.\n\n${rewritten}`,
				images: event.images,
			};
		}

		return { action: "continue" };
	});

	// Event taps (read/observe runtime behavior).
	pi.on("agent_start", () => {
		counters.agentStart += 1;
	});
	pi.on("agent_end", async (_event, ctx) => {
		counters.agentEnd += 1;

		const autoInfer = pi.getFlag("middleware-auto-infer") === true;
		if (!autoInfer) {
			return;
		}

		const latest = findLastAssistantText({ branch: ctx.sessionManager.getBranch() });
		if (!latest) {
			return;
		}

		try {
			const inference = await runInferenceOnText({ text: latest, ctx });
			lastInference = inference;
			if (ctx.hasUI) {
				ctx.ui.setStatus("middleware", "middleware inference updated");
			}
		} catch (error) {
			if (ctx.hasUI) {
				const message = error instanceof Error ? error.message : String(error);
				ctx.ui.notify(`middleware inference failed: ${message}`, "warning");
			}
		}
	});
	pi.on("message_start", () => {
		counters.messageStart += 1;
	});
	pi.on("message_update", () => {
		counters.messageUpdate += 1;
	});
	pi.on("message_end", () => {
		counters.messageEnd += 1;
	});
	pi.on("tool_call", () => {
		counters.toolCall += 1;
	});

	// POST-PROCESS: modify tool outputs before they feed back into agent context.
	pi.on("tool_result", (event, ctx) => {
		counters.toolResult += 1;

		const processed = processToolResultContent({ event });
		if (!processed.changed) {
			return;
		}

		if (processed.hadTruncation && ctx.hasUI) {
			ctx.ui.notify(`middleware truncated large ${event.toolName} result`, "info");
		}

		return { content: processed.content };
	});

	pi.registerCommand("middleware-status", {
		description: "Show middleware counters and latest inference output",
		handler: async (_args, ctx) => {
			const lines = [
				"Middleware Event Counters:",
				`  input: ${counters.input}`,
				`  agent_start: ${counters.agentStart}`,
				`  agent_end: ${counters.agentEnd}`,
				`  message_start: ${counters.messageStart}`,
				`  message_update: ${counters.messageUpdate}`,
				`  message_end: ${counters.messageEnd}`,
				`  tool_call: ${counters.toolCall}`,
				`  tool_result: ${counters.toolResult}`,
				"",
				"Latest middleware inference:",
				lastInference ?? "(none yet)",
			];
			ctx.ui.notify(lines.join("\n"), "info");
		},
	});

	pi.registerCommand("middleware-infer-last", {
		description: "Run direct inference on the latest assistant reply",
		handler: async (_args, ctx) => {
			const latest = findLastAssistantText({ branch: ctx.sessionManager.getBranch() });
			if (!latest) {
				ctx.ui.notify("No completed assistant message found", "warning");
				return;
			}

			try {
				const inference = await runInferenceOnText({ text: latest, ctx });
				lastInference = inference;
				ctx.ui.notify(`middleware inference:\n${inference}`, "info");
			} catch (error) {
				const message = error instanceof Error ? error.message : String(error);
				ctx.ui.notify(`middleware inference failed: ${message}`, "error");
			}
		},
	});
}
