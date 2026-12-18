import { afterEach, describe, expect, test, vi } from "bun:test";
import type { AgentMessage } from "@oh-my-pi/pi-agent-core";
import type { AssistantMessage, Message } from "@oh-my-pi/pi-ai";
import { Settings } from "@oh-my-pi/pi-coding-agent/config/settings";
import {
	LiveSessionController,
	type LiveSessionControllerOptions,
	type LiveTranscript,
} from "@oh-my-pi/pi-coding-agent/live/controller";
import type { LiveServerEvent } from "@oh-my-pi/pi-coding-agent/live/protocol";
import * as liveTransport from "@oh-my-pi/pi-coding-agent/live/transport";
import type { LiveTransportOptions } from "@oh-my-pi/pi-coding-agent/live/transport";
import type { AgentSessionEvent } from "@oh-my-pi/pi-coding-agent/session/agent-session-events";
import { convertToLlm } from "@oh-my-pi/pi-coding-agent/session/messages";

afterEach(() => {
	vi.restoreAllMocks();
});

let clock = 0;

function assistant(text: string, stopReason: AssistantMessage["stopReason"] = "stop"): AssistantMessage {
	return {
		role: "assistant",
		content: [{ type: "text", text }],
		api: "openai-codex-responses",
		provider: "openai-codex",
		model: "gpt-5.5",
		usage: {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason,
		timestamp: ++clock,
	};
}

function textOf(message: Message): string {
	if (typeof message.content === "string") return message.content;
	let text = "";
	for (const part of message.content) if (part.type === "text") text += part.text;
	return text;
}

interface SentMessage {
	type: string;
	delegation_item_id?: string;
	channel?: string;
	content?: { text: string }[];
	state?: string;
	call_id?: string;
	output?: string;
	text?: string;
}

/** A started call over a stubbed transport and session; `server` and `emit` feed realtime and session events. */
async function startCall(history: AgentMessage[] = [], options?: { endpoint?: string }) {
	let onEvent: ((event: LiveServerEvent) => void) | undefined;
	let emit: ((event: AgentSessionEvent) => void) | undefined;
	const sent: SentMessage[] = [];
	const delegated: AgentMessage[] = [];
	const controlCalls: string[] = [];
	const transcripts: (LiveTranscript | undefined)[] = [];
	let busy = false;
	const awaitedSends: { count: number; resolve: () => void }[] = [];
	const transportSpy = vi.spyOn(liveTransport, "LiveTransport") as unknown as {
		mockImplementation(implementation: (options: LiveTransportOptions) => object): void;
	};
	let transportOptions: LiveTransportOptions | undefined;
	transportSpy.mockImplementation(function (options: LiveTransportOptions) {
		transportOptions = options;
		onEvent = options.callbacks.onEvent;
		return {
			connect: async () => {},
			setMuted: async () => {},
			send: async (message: SentMessage) => {
				sent.push(message);
				for (const waiter of awaitedSends) if (sent.length >= waiter.count) waiter.resolve();
			},
			close: async () => {},
			sdpAnswer: "v=0 answer",
		};
	});
	const session = {
		modelRegistry: { authStorage: { credentials: { hasOAuth: () => true } } },
		model: { provider: "openai-codex" },
		settings: Settings.isolated(options?.endpoint ? { "live.endpoint": options.endpoint } : {}),
		sessionId: "s1",
		messages: history,
		get isStreaming() {
			return busy;
		},
		sessionManager: { appendCustomEntry: () => "" },
		subscribe: (listener: (event: AgentSessionEvent) => void) => {
			emit = listener;
			return () => {};
		},
		sendCustomMessage: async (message: { customType: string; content: string; details?: unknown }) => {
			delegated.push({
				role: "custom",
				customType: message.customType,
				content: message.content,
				details: message.details,
				display: true,
				attribution: "agent",
				timestamp: ++clock,
			});
		},
		abort: async () => {
			controlCalls.push("abort");
			busy = false;
		},
		steer: async (text: string) => {
			controlCalls.push(`steer:${text}`);
		},
		followUp: async (text: string) => {
			controlCalls.push(`follow_up:${text}`);
		},
	} as unknown as LiveSessionControllerOptions["session"];
	const controller = new LiveSessionController({
		session,
		extractAssistantText: message => textOf(message),
		sdpOffer: "v=0 offer",
		callbacks: {
			onPhase: () => {},
			onLevels: () => {},
			onTranscript: transcript => transcripts.push(transcript),
			onTerminal: () => {},
		},
	});
	await controller.start();
	const server = (event: LiveServerEvent) => onEvent!(event);
	return {
		controller,
		/** Every transcript update the call reported, in order. */
		transcripts,
		sent,
		controlCalls,
		server,
		/** What the coding agent's model reads for each delegated request, in order. */
		backendSees: () => convertToLlm(delegated).map(textOf),
		/** Resolves once `count` messages went out; `stop` drops sends still queued when it begins. */
		sends: (count: number) => {
			const { promise, resolve } = Promise.withResolvers<void>();
			if (sent.length >= count) resolve();
			else awaitedSends.push({ count, resolve });
			return promise;
		},
		emit: (event: AgentSessionEvent) => emit!(event),
		/** Options the call opened its transport with. */
		transportOptions: () => transportOptions,
		/** Whether the coding agent is mid-run when the next request arrives. */
		setBusy: (value: boolean) => {
			busy = value;
		},
		/** Streams one complete assistant message. */
		answer: (message: AssistantMessage) => {
			emit!({ type: "message_start", message });
			emit!({ type: "message_end", message });
		},
		turn: (role: "user" | "assistant", transcript: string, id?: string) =>
			server({ type: "turn.done", turn: { ...(id ? { id } : {}), role, transcript } }),
		created: (id: string, role: "user" | "assistant", transcript: string) =>
			server({ type: "turn.created", turn: { id, role, transcript } }),
		delta: (turnId: string, delta: string) => server({ type: "turn.delta", turnId, delta }),
		delegate: (id: string, text: string) =>
			server({
				type: "delegation.created",
				item: { type: "delegation", target: "client", id, content: [{ type: "input_text", text }] },
			}),
	};
}

describe("live partial transcripts", () => {
	const last = (call: { transcripts: (LiveTranscript | undefined)[] }) => call.transcripts.at(-1);

	test("a caller's words show while they speak and the turn end makes them final", async () => {
		const call = await startCall();
		call.created("u1", "user", " Hey");
		expect(last(call)).toEqual({ role: "user", turn: 1, text: "Hey", final: false });
		call.delta("u1", " there");
		call.delta("u1", ",");
		expect(last(call)).toEqual({ role: "user", turn: 1, text: "Hey there,", final: false });
		call.turn("user", "Hey there, how are you?", "u1");
		expect(last(call)).toEqual({ role: "user", turn: 1, text: "Hey there, how are you?", final: true });
		await call.controller.stop();
	});

	test("a one-letter fragment that is a suffix of the text so far is kept", async () => {
		const call = await startCall();
		call.created("a1", "assistant", "Hallo");
		call.delta("a1", " Sv");
		call.delta("a1", "e");
		call.delta("a1", "n");
		call.delta("a1", "e");
		expect(last(call)?.text).toBe("Hallo Svene");
		await call.controller.stop();
	});

	test("both roles stream at once and a delta follows the role of its turn", async () => {
		const call = await startCall();
		call.created("a1", "assistant", "Sure,");
		call.created("u1", "user", "Wait");
		call.delta("a1", " one moment");
		call.delta("u1", " please");
		const latest = (role: string) => call.transcripts.filter(t => t?.role === role).at(-1);
		expect(latest("assistant")).toEqual({ role: "assistant", turn: 1, text: "Sure, one moment", final: false });
		expect(latest("user")).toEqual({ role: "user", turn: 1, text: "Wait please", final: false });
		call.turn("assistant", "Sure, one moment.", "a1");
		call.turn("user", "Wait please.", "u1");
		expect(latest("assistant")).toMatchObject({ text: "Sure, one moment.", final: true });
		expect(latest("user")).toMatchObject({ text: "Wait please.", final: true });
		await call.controller.stop();
	});

	test("a delta for a turn nobody announced is ignored", async () => {
		const call = await startCall();
		call.delta("ghost", "boo");
		expect(call.transcripts.filter(Boolean)).toEqual([]);
		await call.controller.stop();
	});

	test("a delta after the turn ended is ignored", async () => {
		const call = await startCall();
		call.created("u1", "user", "Hi");
		call.turn("user", "Hi.", "u1");
		call.delta("u1", " late");
		expect(last(call)).toEqual({ role: "user", turn: 1, text: "Hi.", final: true });
		await call.controller.stop();
	});

	test("an unended turn is abandoned by the next one, and its late end leaves the open turn alone", async () => {
		const call = await startCall();
		call.created("u1", "user", "First");
		call.delta("u1", " one");
		call.created("u2", "user", "Second");
		expect(call.transcripts.filter(t => t?.final)).toEqual([]);
		expect(last(call)).toEqual({ role: "user", turn: 2, text: "Second", final: false });
		call.turn("user", "First one.", "u1");
		call.delta("u2", " two");
		expect(last(call)).toEqual({ role: "user", turn: 2, text: "Second two", final: false });
		call.turn("user", "Second two.", "u2");
		expect(last(call)).toEqual({ role: "user", turn: 2, text: "Second two.", final: true });
		await call.controller.stop();
	});

	test("an end without an id finishes the open turn, and no later turn repeats it", async () => {
		const call = await startCall();
		call.created("u1", "user", "First");
		call.created("u2", "user", "Second");
		call.turn("user", "Second.");
		expect(last(call)).toEqual({ role: "user", turn: 2, text: "Second.", final: true });
		call.created("u3", "user", "Third");
		expect(last(call)).toEqual({ role: "user", turn: 3, text: "Third", final: false });
		await call.controller.stop();
	});

	test("a repeated end of a finished turn does not end the next one", async () => {
		const call = await startCall();
		call.created("u1", "user", "One");
		call.turn("user", "One.", "u1");
		call.created("u2", "user", "Two");
		call.turn("user", "One.", "u1");
		call.delta("u2", " more");
		expect(last(call)).toEqual({ role: "user", turn: 2, text: "Two more", final: false });
		await call.controller.stop();
	});

	test("the end's text wins over what was heard, and an empty end keeps the heard text", async () => {
		const call = await startCall();
		call.created("u1", "user", "Deploy now");
		call.turn("user", "Deploy", "u1");
		expect(last(call)).toEqual({ role: "user", turn: 1, text: "Deploy", final: true });
		call.created("u2", "user", "Stop");
		call.turn("user", "", "u2");
		expect(last(call)).toEqual({ role: "user", turn: 2, text: "Stop", final: true });
		await call.controller.stop();
	});

	test("a request turn abandoned by the next one still matches its delegation when its end comes", async () => {
		const call = await startCall();
		call.created("u1", "user", "Deploy");
		call.delegate("d1", "Deploy staging");
		call.created("u2", "user", "Thanks");
		call.turn("user", "Deploy staging.", "u1");
		call.turn("assistant", "Sure, one moment.");
		call.turn("user", "Use the staging branch.", "u2");
		call.delegate("d2", "Use the staging branch");

		const [, second] = call.backendSees();
		expect(second).toContain("You (spoken): Sure, one moment.");
		expect(second).not.toContain("User: Deploy");
		await call.controller.stop();
	});

	test("a turn that ends and a next one that starts are numbered apart, with the same words repeated", async () => {
		const call = await startCall();
		call.created("u1", "user", "Yes");
		call.turn("user", "Yes", "u1");
		call.created("u2", "user", "Yes");
		expect(last(call)).toEqual({ role: "user", turn: 2, text: "Yes", final: false });
		await call.controller.stop();
	});
});

describe("live delegation context", () => {
	test("the backend reads the spoken exchange a bare answer replies to, without the answer repeated", async () => {
		const call = await startCall();
		call.turn("assistant", "Keeping your custom kvd, then?");
		call.turn("user", "Yes.");
		call.delegate("d1", "Yes");

		const [request] = call.backendSees();
		expect(request).toContain("You (spoken): Keeping your custom kvd, then?");
		expect(request).not.toContain("User: Yes");
		expect(request?.endsWith("Yes")).toBe(true);
		await call.controller.stop();
	});

	test("a request turn finishing after its delegation stays out of the next request's context", async () => {
		const call = await startCall();
		call.delegate("d1", "Yes, ask");
		call.turn("user", "Yes, ask.");
		call.turn("assistant", "Sure, one moment.");
		call.turn("user", "Use the staging branch.");
		call.delegate("d2", "Use the staging branch");

		const [first, second] = call.backendSees();
		expect(first).not.toContain("You (spoken)");
		expect(second).toContain("You (spoken): Sure, one moment.");
		expect(second).not.toContain("User: Yes, ask");
		expect(second).not.toContain("User: Use the staging branch");
		await call.controller.stop();
	});
});

describe("live answer delivery", () => {
	test("two requests in one run: each gets its own answer, once", async () => {
		const call = await startCall();
		call.delegate("d1", "Yes, ask");
		call.emit({ type: "agent_start" });
		const first = assistant("Which port should it use?");
		call.emit({ type: "message_start", message: first });
		// The second request steers the same run while the first answer streams.
		call.delegate("d2", "Yes, I'm waiting for the message");
		call.emit({ type: "message_end", message: first });
		const second = assistant("Still here; which port?");
		call.emit({ type: "message_start", message: second });
		call.emit({ type: "message_end", message: second });
		call.emit({ type: "agent_end", messages: [first, second] });
		call.emit({ type: "agent_end", messages: [first, second] });
		await call.sends(2);
		await call.controller.stop();

		const finals = call.sent
			.filter(message => message.type === "delegation.context.append" && message.channel === undefined)
			.map(message => [message.delegation_item_id, message.content?.[0]?.text]);
		expect(finals).toEqual([
			["d1", expect.stringContaining("Which port should it use?")],
			["d2", expect.stringContaining("Still here; which port?")],
		]);
	});
});

describe("live answers while work runs in the background", () => {
	const appends = (sent: SentMessage[]) =>
		sent.map(message => [message.type, message.delegation_item_id, message.channel, message.content?.[0]?.text]);

	test("background work reporting back after every request was answered is spoken as an update", async () => {
		const call = await startCall();
		call.delegate("d1", "Run the full test suite");
		const started = assistant("The suite is running in the background.");
		call.emit({ type: "agent_start" });
		call.answer(started);
		call.emit({ type: "agent_pause", messages: [started], yielded: true, awaiting: true });
		// The background job reports back: the run resumes and the model answers again, unasked.
		const finished = assistant("All 412 tests passed.");
		call.emit({ type: "agent_start" });
		call.answer(finished);
		call.emit({ type: "agent_pause", messages: [finished], yielded: true, awaiting: false });
		call.emit({ type: "agent_end", messages: [started, finished] });
		await call.sends(2);
		await call.controller.stop();

		expect(appends(call.sent).filter(([type]) => type !== "session.close")).toEqual([
			[
				"delegation.context.append",
				"d1",
				undefined,
				expect.stringContaining("The suite is running in the background."),
			],
			["session.context.append", undefined, "speakable", expect.stringContaining('"Agent Update":')],
		]);
		expect(call.sent[1]?.content?.map(part => part.text).join("")).toContain("All 412 tests passed.");
	});

	test("a request arriving mid-run is answered by the run's next words, even from a tool-calling message", async () => {
		const call = await startCall();
		call.delegate("d1", "Fix the flaky login test");
		call.emit({ type: "agent_start" });
		call.answer(assistant("Looking at the login test.", "toolUse"));
		call.setBusy(true);
		call.delegate("d2", "Which port does it use?");
		call.answer(assistant("It uses port 8080; still fixing the test.", "toolUse"));
		call.setBusy(false);
		await call.sends(2);
		await call.controller.stop();

		expect(appends(call.sent).filter(([type]) => type !== "session.close")).toEqual([
			["delegation.context.append", "d1", "commentary", "Looking at the login test."],
			[
				"delegation.context.append",
				"d2",
				undefined,
				expect.stringContaining("It uses port 8080; still fixing the test."),
			],
		]);
	});

	test("only a request steered into a busy run asks the backend to reply in its next message", async () => {
		const call = await startCall();
		call.delegate("d1", "Fix the flaky login test");
		call.setBusy(true);
		call.delegate("d2", "Which port does it use?");
		await call.controller.stop();

		const [idle, busy] = call.backendSees();
		expect(idle).not.toContain("in the middle of other work");
		expect(busy).toContain("You were in the middle of other work when this arrived.");
	});
});

describe("live call started mid-session", () => {
	test("the voice model starts with the earlier conversation", async () => {
		const call = await startCall([
			{ role: "user", content: "Rename the kvd flag", attribution: "user", timestamp: ++clock },
			assistant("Renamed it to keyval. Should I update the docs too?"),
		]);
		await call.controller.stop();

		expect(call.transportOptions()?.initialItems).toEqual([
			{ type: "message", role: "user", content: [{ type: "input_text", text: "Rename the kvd flag" }] },
			{
				type: "message",
				role: "assistant",
				content: [{ type: "output_text", text: "Renamed it to keyval. Should I update the docs too?" }],
			},
		]);
	});

	test("an empty session starts with no history", async () => {
		const call = await startCall();
		await call.controller.stop();

		expect(call.transportOptions()?.initialItems).toEqual([]);
	});
});

describe("custom-endpoint Thinker controls, live state, direct TTS, and barge-in", () => {
	test("pushes replaceable live state on tool events and uses response.speak for concise final answers", async () => {
		const call = await startCall([], { endpoint: "http://127.0.0.1:8765/v1" });
		call.server({ type: "session.started", session: { id: "rtc_custom" } });
		call.delegate("d1", "Run the unit tests");
		call.setBusy(true);
		call.emit({
			type: "tool_execution_start",
			toolCallId: "t1",
			toolName: "bash",
			args: { command: "bun test" },
			intent: "run tests",
		});
		call.emit({ type: "tool_execution_end", toolCallId: "t1", toolName: "bash", result: {}, isError: false });
		call.setBusy(false);
		call.answer(assistant("All twelve tests passed."));
		call.emit({ type: "agent_end", messages: [] });
		await call.sends(5);
		await call.controller.stop();

		const stateUpdates = call.sent.filter(m => m.type === "session.state.update").map(m => m.state);
		expect(stateUpdates.some(s => s?.includes("running_tools: bash(run tests)"))).toBe(true);
		expect(stateUpdates.some(s => s?.includes("recent_tools: bash(run tests):ok"))).toBe(true);
		expect(call.sent.find(m => m.type === "response.speak")).toEqual({
			type: "response.speak",
			text: "All twelve tests passed.",
			delegation_item_id: "d1",
		});
	});

	test("executes abort, steer, follow_up, and status control actions directly on the session", async () => {
		const call = await startCall([], { endpoint: "http://127.0.0.1:8765/v1" });
		call.setBusy(true);
		call.server({ type: "control.requested", call_id: "c_steer", control: { action: "steer", text: "skip lint" } });
		call.server({
			type: "control.requested",
			call_id: "c_follow",
			control: { action: "follow_up", text: "check git status" },
		});
		call.server({ type: "control.requested", call_id: "c_status", control: { action: "status" } });
		call.server({ type: "control.requested", call_id: "c_abort", control: { action: "abort" } });
		// 4 control.result messages plus 2 session.state.update transitions (busy -> idle).
		await call.sends(6);
		await call.controller.stop();

		expect(call.controlCalls).toEqual(["steer:skip lint", "follow_up:check git status", "abort"]);
		const results = call.sent.filter(m => m.type === "control.result");
		expect(results.map(r => r.call_id).sort()).toEqual(["c_abort", "c_follow", "c_status", "c_steer"]);
		expect(results.find(r => r.call_id === "c_abort")?.output).toContain("Aborted");
	});

	test("records exact heard text on barge-in for subsequent delegation context", async () => {
		const call = await startCall([], { endpoint: "http://127.0.0.1:8765/v1" });
		call.server({
			type: "turn.interrupted",
			heard_text: "I found two failing tests",
			full_text: "I found two failing tests in auth and billing.",
		});
		call.delegate("d2", "Fix only the first one");
		await call.controller.stop();

		const [promptText] = call.backendSees();
		expect(promptText).toContain("I found two failing tests [interrupted]");
		expect(promptText).not.toContain("in auth and billing");
	});
});
