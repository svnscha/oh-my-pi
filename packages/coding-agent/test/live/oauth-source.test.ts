import { afterEach, expect, test, vi } from "bun:test";
import type { OAuthAccessSource } from "@oh-my-pi/pi-ai";
import { Settings } from "@oh-my-pi/pi-coding-agent/config/settings";
import { LiveSessionController, type LiveSessionControllerOptions } from "@oh-my-pi/pi-coding-agent/live/controller";

const callbacks = { onPhase() {}, onLevels() {}, onTranscript() {}, onTerminal() {} };

function controller(source?: OAuthAccessSource, fallback?: OAuthAccessSource) {
	const session = {
		settings: Settings.isolated(),
		sessionId: "voice-context-a",
		messages: [],
		modelRegistry: {
			authStorage: {
				credentials: { hasOAuth: () => true },
				...(fallback ?? {
					oauth: {
						access() {
							throw new Error("local credentials used");
						},
					},
				}),
			},
		},
		subscribe: () => () => {},
		sendCustomMessage: async () => {},
	} as unknown as LiveSessionControllerOptions["session"];
	return new LiveSessionController({
		session,
		callbacks,
		extractAssistantText: () => "",
		sdpOffer: "v=0 offer",
		oauthAccessSource: source,
	});
}

afterEach(() => vi.restoreAllMocks());

test("a private live resolver failure cannot borrow the text session's login", async () => {
	const source: OAuthAccessSource = {
		oauth: {
			async access() {
				throw new Error("profile revoked");
			},
		},
		limits: {
			rotate() {
				throw new Error("unexpected rotation");
			},
		},
	};
	await expect(controller(source).start()).rejects.toThrow("profile revoked");
});

test("live signaling refreshes through the bound owner and retains its account metadata", async () => {
	const contexts: string[] = [];
	const requests: Headers[] = [];
	const source: OAuthAccessSource = {
		oauth: {
			async access(provider, sessionId, options) {
				expect(provider).toBe("openai-codex");
				contexts.push(sessionId!);
				if (options?.forceRefresh) expect(options.rejectedAccessToken).toBe("expired-access");
				return {
					accessToken: options?.forceRefresh ? "current-access" : "expired-access",
					accountId: "bound-account",
				};
			},
		},
		limits: {
			rotate() {
				throw new Error("unexpected rotation");
			},
		},
	};
	vi.spyOn(globalThis, "fetch").mockImplementation((async (_input: unknown, init?: RequestInit) => {
		requests.push(new Headers(init?.headers));
		return requests.length === 1
			? new Response("unauthorized", { status: 401 })
			: new Response("provider unavailable", { status: 503 });
	}) as unknown as typeof fetch);
	await expect(controller(source).start()).rejects.toThrow("503");
	expect(contexts).toEqual(["voice-context-a", "voice-context-a"]);
	expect(requests.map(h => h.get("authorization"))).toEqual(["Bearer expired-access", "Bearer current-access"]);
	expect(requests.map(h => h.get("chatgpt-account-id"))).toEqual(["bound-account", "bound-account"]);
});

test("omitting the hook still uses the text session's OAuth source", async () => {
	const fallback: OAuthAccessSource = {
		oauth: {
			async access() {
				throw new Error("text profile unavailable");
			},
		},
		limits: {
			rotate() {
				throw new Error("unexpected rotation");
			},
		},
	};
	await expect(controller(undefined, fallback).start()).rejects.toThrow("text profile unavailable");
});
