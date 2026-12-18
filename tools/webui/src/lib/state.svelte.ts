import type { AceRequest, AceProps, Song } from './types.js';
import { OUTPUT_FORMATS } from './config.js';
import { emptyRequest } from './fields.js';

const STORAGE_KEY = 'acemusic';

interface Saved {
	name: string;
	volume: number;
	format: string;
	dark: boolean;
	logsOpen: boolean;
	request: AceRequest;
	srcSongId: number | null;
}

function load(): Saved {
	try {
		const raw = localStorage.getItem(STORAGE_KEY);
		if (raw) {
			const parsed = JSON.parse(raw);
			return {
				name: parsed.name || '',
				volume: parsed.volume ?? 0.5,
				format: OUTPUT_FORMATS.includes(parsed.format) ? parsed.format : 'mp3',
				dark: parsed.dark ?? true,
				logsOpen: parsed.logsOpen ?? true,
				request: parsed.request || emptyRequest(),
				srcSongId: parsed.srcSongId ?? null
			};
		}
	} catch {
		// corrupt or unavailable
	}
	return {
		name: '',
		volume: 0.5,
		format: 'mp3',
		dark: false,
		logsOpen: true,
		request: emptyRequest(),
		srcSongId: null
	};
}

const saved = load();

export const app = $state({
	name: saved.name,
	volume: saved.volume,
	format: saved.format,
	dark: saved.dark,
	logsOpen: saved.logsOpen,
	request: saved.request as AceRequest,
	// the card a continuation opens with a section of
	srcSongId: saved.srcSongId,
	songs: [] as Song[],
	props: null as AceProps | null,
	toast: '' as string,
	toastOk: false
});

let toastTimer = 0;

export function toast(msg: string, ms = 4000, ok = false) {
	clearTimeout(toastTimer);
	app.toast = msg;
	app.toastOk = ok;
	toastTimer = setTimeout(() => {
		app.toast = '';
	}, ms) as unknown as number;
}

// overwrite app.request. A release is three GGUF fixed at server startup, so
// there is no routing to preserve across a load. An incoming request is
// sparse, every field left at its default being absent, so it lands on top of
// an empty one: a field the sender omitted reads back as unset instead of
// missing, which is what the form binds to.
export function setRequest(incoming: AceRequest) {
	const base = emptyRequest();
	app.request = {
		...base,
		...incoming,
		plan_sampling: { ...base.plan_sampling, ...incoming.plan_sampling },
		abc_sampling: { ...base.abc_sampling, ...incoming.abc_sampling },
		music_sampling: { ...base.music_sampling, ...incoming.music_sampling }
	};
}

// persist on every change
$effect.root(() => {
	$effect(() => {
		const data: Saved = {
			name: app.name,
			volume: app.volume,
			format: app.format,
			dark: app.dark,
			logsOpen: app.logsOpen,
			request: app.request,
			srcSongId: app.srcSongId
		};
		localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
	});
});
