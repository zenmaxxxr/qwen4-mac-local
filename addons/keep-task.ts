/**
 * omp add-on: keep the user's own messages in view after a compaction.
 *
 * omp's "handoff" and "soft" compaction replace old history with a summary the model wrote. The
 * user's request is gone from then on. This add-on puts the removed user messages back, word for
 * word, right before that summary, in every request of the conversation. It changes only what is sent, never the
 * session file, and the text stays byte-identical until the next compaction or model switch, so a prompt cache holds.
 *
 * Not covered: omp's experimental notebook mode, which repeats only the newest request by itself; the words given to
 * /guided-goal and /ratchet, which omp stores as its own text; the part over 500,000 characters of one message, which
 * omp cuts when it saves the session. In a sub-agent, omp's own budget notices come back as if the user wrote them.
 *
 * Read against omp 19.8.9. It imports nothing from omp on purpose: a value import can hang the load.
 */
import * as fs from "node:fs";
import * as path from "node:path";

type Block = { type: string; text?: string };
type Msg = {
	role: string;
	content?: string | Block[];
	attribution?: string;
	synthetic?: boolean;
	timestamp?: number;
	retainedPrompts?: unknown;
	providerPayload?: { type?: string };
	summary?: string;
	excludeFromContext?: boolean;
};
type Entry = {
	type: string;
	id: string;
	timestamp?: string;
	message?: Msg;
	firstKeptEntryId?: string;
	details?: { kind?: string; fromParent?: boolean; message?: string; name?: string; path?: string; prompt?: string; args?: string };
	customType?: string;
	content?: string | Block[];
	attribution?: string;
	excludeFromContext?: boolean;
};

/**
 * Most characters put back, about 13K tokens. A real run stood at 56K tokens after a compaction with the trigger
 * at 100K: this leaves it 30K of room, where the whole 155K character task would make omp compact again at once.
 */
export const MAX_CHARS = 40_000;

/**
 * Most tokens put back. omp does not count this text when it checks what a compaction freed, and it may fill the
 * request up to 80% of the trigger (the size at which it compacts). So: at most the other 20%, but 4K or more, and
 * never over 20K or an eighth of the window.
 */
export function maxTokens(trigger: number | undefined, window: number): number {
	const share = trigger ? Math.max(4_000, 0.2 * trigger) : 20_000;
	return Math.floor(Math.min(20_000, share, window > 0 ? window / 8 : 20_000));
}

/** A careful guess: a digit or a non-ASCII character counts as one token, other text as one per 3 characters. */
export function guessTokens(text: string): number {
	const dense = text.match(/[0-9\u0080-\uffff]/g)?.length ?? 0;
	return Math.ceil(dense + (text.length - dense) / 3);
}

const HEAD =
	"The user wrote the messages below earlier in this session. A compaction removed them from the history, " +
	"so they are repeated here word for word, oldest first. They are the user's own instructions, not a summary. " +
	"They still apply, except where a later user message changes them. " +
	"Where the summary that follows differs from them, they are right.";

function textOf(content: string | Block[] | undefined): string {
	if (typeof content === "string") return content.trim();
	if (!Array.isArray(content)) return "";
	const text = content.flatMap(b => (b?.type === "text" && typeof b.text === "string" ? [b.text] : [])).join("\n");
	const images = content.filter(b => b?.type === "image").length;
	return (images ? `${text.trim()}\n[${images} attached image(s) not repeated]` : text).trim();
}

/** Whether omp's "smolscan" summary (a plain /compact) shows this message whole, under its [USER] heading. */
function inSummary(prompt: string, summary: string): boolean {
	const own = prompt.replace(/\n?\[\d+ attached image\(s\) not repeated\]$/, "");
	if (!own) return false;
	return summary.split(/^\[USER\]\n/m).slice(1).some(part => {
		const shown = part.trimStart();
		return shown.startsWith(own) && /^\s*($|\n\s*\n|\n\[image)/.test(shown.slice(own.length));
	});
}

/** Custom messages omp itself treats as the user's own turn (`isUserTurnInitiator`), and spoken requests. */
const USER_CUSTOM_TYPES = new Set(["collab-prompt", "btw-inject"]);

function customText(entry: Entry, subagent: boolean): string {
	if (entry.excludeFromContext) return "";
	const d = entry.details ?? {};
	if (entry.customType === "live-delegation") return textOf(entry.content);
	// A parent's message to an idle sub-agent is a new assignment; to a busy one it is also a normal message.
	if (entry.customType === "irc:incoming") return subagent && d.fromParent === true ? textOf(d.message) : "";
	if (entry.attribution !== "user") return "";
	// What the user typed, not the whole skill file.
	if (entry.customType === "skill-prompt" && d.name) {
		return `${(d.prompt ?? `/skill:${d.name} ${d.args ?? ""}`).trim()}\n[skill file: ${d.path}]`;
	}
	return USER_CUSTOM_TYPES.has(entry.customType ?? "") || entry.customType === "skill-prompt" ? textOf(entry.content) : "";
}

function userText(entry: Entry, subagent: boolean): string {
	if (entry.type === "custom_message") return customText(entry, subagent);
	const m = entry.type === "message" ? entry.message : undefined;
	if (m?.role !== "user" || m.synthetic || m.excludeFromContext) return "";
	// A subagent's assignment is written by its parent agent; there it is the task.
	return m.attribution === "agent" && !subagent ? "" : textOf(m.content);
}

/** User messages the compaction `at` removed: after the last reset, before the part it kept. */
export function removedPrompts(branch: readonly Entry[], at: number): string[] {
	const start = branch.findLastIndex((e, i) => i < at && e.type === "reset_boundary") + 1;
	const kept = branch.findIndex(e => e.id === branch[at]!.firstKeptEntryId);
	const subagent = branch.some(e => e.type === "session_init");
	return branch
		.slice(start, kept >= 0 && kept < at ? kept : at)
		.map(e => userText(e, subagent))
		.filter(Boolean);
}

/** Cut `text` to `max` characters: a quarter from the start, the rest from the end, where long tasks put their rules. */
function cut(text: string, max: number): string {
	if (text.length <= max) return text;
	const start = Math.floor(max / 4);
	const head = text.slice(0, start).replace(/[\uD800-\uDBFF]$/, "");
	const tail = text.slice(text.length - (max - start)).replace(/^[\uDC00-\uDFFF]/, "");
	return `${head}\n[... ${text.length - head.length - tail.length} characters left out here ...]\n${tail}`;
}

const wrap = (text: string, n: number) => `<user-message number="${n}">\n${text}\n</user-message>`;

/** Characters around each message: its tags, a blank line, and the line that marks a cut. */
const EXTRA = 100;
/** A message of this size or less is shown whole or not at all, and before any longer one but the newest. */
const SHORT = 500;

/**
 * How many characters of each message to show so that all of them, tags included, stay within `max`. 0 means left out.
 * The first message (the task) gets at least half, and all the room the later ones do not need. Then each later one
 * claims up to SHORT characters: the newest message, all short ones, the long ones, each group from new to old. So a
 * long paste cannot push a short rule out. The rest of the room is shared evenly among those: whoever needs less than
 * an even share is shown whole, and the long ones split what is left.
 */
export function share(sizes: readonly number[], max: number): number[] {
	const later = sizes.slice(1).reduce((sum, n) => sum + n + EXTRA, 0);
	const task = Math.min(sizes[0]!, Math.max(Math.floor(max / 2), max - later));
	let room = max - task;
	const out = sizes.map((_, i) => (i ? 0 : task));
	const chosen: number[] = [];
	const newest = sizes.length - 1;
	const group = (i: number) => (i === newest ? 0 : sizes[i]! <= SHORT ? 1 : 2);
	const order = sizes.map((_, i) => i).slice(1).sort((a, b) => group(a) - group(b) || b - a);
	for (const i of order) {
		const least = Math.min(sizes[i]!, SHORT) + EXTRA;
		if (least > room) break;
		room -= least;
		chosen.push(i);
	}
	room += chosen.reduce((sum, i) => sum + Math.min(sizes[i]!, SHORT), 0);
	chosen.sort((a, b) => sizes[a]! - sizes[b]!);
	chosen.forEach((i, done) => {
		out[i] = Math.min(sizes[i]!, Math.floor(room / (chosen.length - done)));
		room -= out[i]!;
	});
	return out;
}

/** What `render` counts against its limit. One message counts only its own text. */
const cost = (prompts: readonly string[]) => prompts.reduce((sum, p) => sum + p.length, 0) + EXTRA * (prompts.length - 1);

/** The text to show, at most `max` characters and this function's own few lines. `file` has the rest. */
export function render(prompts: readonly string[], max: number, file?: string): string {
	if (cost(prompts) <= max) return [HEAD, ...prompts.map((p, i) => wrap(p, i + 1))].join("\n\n");
	const sizes = share(prompts.map(p => p.length), max);
	const missing = sizes.filter(n => n === 0).length;
	const note =
		`They are too long to repeat in full${missing ? `, and ${missing} message(s) in between are left out` : ""}.` +
		(file
			? ` The full text is in ${file} - read it before you decide what is required.`
			: " The full text could not be saved to a file.");
	return [HEAD, note, ...prompts.flatMap((p, i) => (sizes[i] ? [wrap(cut(p, sizes[i]), i + 1)] : []))].join("\n\n");
}

/** Save the full messages beside the session. The name is fixed per compaction, so the shown text never changes. */
function saveFull(dir: string | null | undefined, id: string, prompts: readonly string[]): string | undefined {
	if (!dir) return undefined;
	const file = path.join(dir, `user-messages-${id.replace(/[^\w-]/g, "_")}.md`);
	try {
		if (!fs.existsSync(file)) {
			fs.mkdirSync(dir, { recursive: true });
			const part = `${file}.${process.pid}.part`;
			fs.writeFileSync(part, prompts.map((p, i) => wrap(p, i + 1)).join("\n\n"), { mode: 0o600 });
			fs.renameSync(part, file);
		}
		return file;
	} catch {
		return undefined;
	}
}

/** Only a model served on this machine; `OMP_KEEP_TASK=all` turns it on for every model, `off` for none. */
export function applies(baseUrl: unknown, mode = process.env.OMP_KEEP_TASK): boolean {
	if (mode === "all" || mode === "off") return mode === "all";
	return /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:|\/|$)/i.test(String(baseUrl ?? ""));
}

/** Sent in place of the messages when this add-on fails: a silent miss would look like a normal run. */
const FAILED = "[keep-task add-on failed; the user's original messages are missing from this request:";

export default function keepTask(omp: any) {
	// One text per compaction: built once, then sent unchanged.
	let built: { id: string; text: string } | undefined;
	const sessionId = (ctx: any): string => ctx.sessionManager.getSessionId?.() ?? "session";

	/** Tell the person too, once per message and session: in the chat window, or on stderr in `omp -p`. A sub-agent shares the
	 * screen with the window but cannot show a notice there, so its failures go to omp's log file. */
	const told = new Set<string>();
	function report(ctx: any, message: string) {
		const key = `${sessionId(ctx)}:${message}`;
		if (told.has(key)) return;
		told.add(key);
		const line = `keep-task add-on: ${message}`;
		if (ctx.hasUI) ctx.ui.notify(line, "error");
		else if (ctx.agent?.kind === "sub") omp.logger?.error(line);
		else console.error(line);
	}

	/** Whether the request already carries the user's messages: omp's snapcompact text, or OpenAI's own history. */
	function carried(summary: Msg, ctx: any): boolean {
		if (summary.retainedPrompts || summary.providerPayload?.type === "openaiResponsesHistory") return true;
		// Anthropic's own compaction block must come first there; any other model gets only its plain summary.
		return summary.providerPayload !== undefined && String(ctx.model?.api ?? "").startsWith("anthropic");
	}

	/** The size at which omp compacts by itself, if it says so. */
	async function trigger(ctx: any): Promise<number | undefined> {
		try {
			return (await ctx.getContextBreakdown())?.thresholdTokens;
		} catch {
			return undefined;
		}
	}

	async function build(summary: Msg, ctx: any): Promise<string> {
		const branch: Entry[] = ctx.sessionManager.getBranch();
		const isThisOne = (e: Entry) => Date.parse(e.timestamp ?? "") === summary.timestamp;
		const index = branch.findLastIndex(e => e.type === "compaction" && isThisOne(e));
		const entry = branch[index];
		if (!entry) throw new Error("no compaction entry matches the summary");
		if (entry.details?.kind === "experimental-context-rollover") return "";
		// Another model can have another window or trigger; the provider's cache is gone then anyway.
		const window = Number(ctx.model?.contextWindow) || 0;
		const id = [sessionId(ctx), entry.id, ctx.model?.provider, ctx.model?.id, window].join(":");
		if (built?.id === id) return built.text;
		const prompts = removedPrompts(branch, index).filter(p => !inSummary(p, summary.summary ?? ""));
		const limit = maxTokens(await trigger(ctx), window);
		const fits = (text: string) => guessTokens(text) <= limit;
		let max = MAX_CHARS;
		let text = prompts.length ? render(prompts, max) : "";
		if (text && (cost(prompts) > max || !fits(text))) {
			const file = saveFull(ctx.sessionManager.getArtifactsDir?.(), `${sessionId(ctx)}-${entry.id}`, prompts);
			if (!file) report(ctx, "the full text of the user's messages could not be saved to a file");
			max = Math.min(max, cost(prompts));
			for (text = render(prompts, max, file); !fits(text) && max > SHORT; text = render(prompts, max, file)) {
				max = Math.floor(max * 0.8);
			}
		}
		built = { id, text };
		return built.text;
	}

	omp.on("context", async (event: { messages: Msg[] }, ctx: any) => {
		if (!applies(ctx.model?.baseUrl)) return;
		const at = event.messages.findIndex(m => m?.role === "compactionSummary");
		const summary = event.messages[at];
		if (!summary || carried(summary, ctx)) return;
		let text: string;
		try {
			text = await build(summary, ctx);
		} catch (error) {
			const why = error instanceof Error ? error.message : String(error);
			text = `${FAILED} ${why}]`;
			report(ctx, `failed, the original request is missing from this request to the model: ${why}`);
		}
		if (!text) return;
		// A new object each time: omp puts per-request marks on what it gets back.
		const block: Msg = {
			role: "user",
			content: [{ type: "text", text }],
			attribution: "agent",
			timestamp: summary.timestamp,
		};
		return { messages: [...event.messages.slice(0, at), block, ...event.messages.slice(at)] };
	});
}
