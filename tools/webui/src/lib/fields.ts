// field descriptor table: single source of truth for AceRequest field knowledge.
//
// every flat field in AceRequest is listed here with its section and type.
// the three sampling recipes are objects, so they carry their own key list and
// the helpers walk them the same way.
// helpers derive clear and serialize logic from this table.
// adding a field = adding one line here.

import type { AceRequest, AceSampling } from './types.js';

export type FieldSection = 'content' | 'lm' | 'plan' | 'score' | 'music' | 'post';

interface FieldDef {
	key: keyof AceRequest;
	section: FieldSection;
	type: 'str' | 'num' | 'bool';
}

export const FIELDS: readonly FieldDef[] = [
	// content: the prompt, and the two texts the model writes that the user
	// can edit and give back
	{ key: 'caption', section: 'content', type: 'str' },
	{ key: 'lyrics', section: 'content', type: 'str' },
	{ key: 'plan', section: 'content', type: 'str' },
	{ key: 'score', section: 'content', type: 'str' },

	// lm: what the language model is asked to write
	{ key: 'abc', section: 'lm', type: 'bool' },
	{ key: 'bpm', section: 'lm', type: 'num' },
	{ key: 'keyscale', section: 'lm', type: 'str' },
	{ key: 'timesignature', section: 'lm', type: 'str' },
	{ key: 'duration', section: 'lm', type: 'num' },
	{ key: 'lm_batch_size', section: 'lm', type: 'num' },
	{ key: 'lm_seed', section: 'lm', type: 'num' },

	// music: the codes of the music stage
	{ key: 'music_tokens', section: 'music', type: 'str' },

	// post: the flow solver, the rendering mode and the output encoding
	{ key: 'sampler', section: 'post', type: 'str' },
	{ key: 'steps', section: 'post', type: 'num' },
	{ key: 'streaming', section: 'post', type: 'bool' },
	{ key: 'redo', section: 'post', type: 'num' },
	{ key: 'synth_batch_size', section: 'post', type: 'num' },
	{ key: 'seed', section: 'post', type: 'num' },
	{ key: 'source_start', section: 'post', type: 'num' },
	{ key: 'source_end', section: 'post', type: 'num' },
	{ key: 'mp3_bitrate', section: 'post', type: 'num' }
];

// the five knobs of a sampling recipe, same order as the protocol
export const SAMPLING_KEYS: readonly (keyof AceSampling)[] = [
	'temperature',
	'top_k',
	'top_p',
	'repetition_penalty',
	'penalty_window'
];

// which recipe belongs to which section
export const SAMPLING_FIELDS: readonly {
	key: 'plan_sampling' | 'abc_sampling' | 'music_sampling';
	section: FieldSection;
}[] = [
	{ key: 'plan_sampling', section: 'plan' },
	{ key: 'abc_sampling', section: 'score' },
	{ key: 'music_sampling', section: 'music' }
];

// convert to number, undefined if empty/NaN
export function num(v: unknown): number | undefined {
	if (v == null || v === '') return undefined;
	const n = Number(v);
	return isNaN(n) ? undefined : n;
}

// typed dynamic access helpers
type Rec = Record<string, unknown>;
function get(r: AceRequest, key: keyof AceRequest): unknown {
	return (r as unknown as Rec)[key];
}
function set(r: AceRequest, key: keyof AceRequest, val: unknown): void {
	(r as unknown as Rec)[key] = val;
}

// resolve a field value to its serialized form, undefined if empty. A
// boolean travels only once the user has set it.
function resolveField(f: FieldDef, raw: unknown): unknown {
	if (f.type === 'num') {
		const n = num(raw);
		return n != null ? n : undefined;
	}
	if (f.type === 'bool') {
		return typeof raw === 'boolean' ? raw : undefined;
	}
	return raw ? String(raw) : undefined;
}

// a recipe only travels with the knobs the user actually set
function resolveSampling(raw: unknown): AceSampling | undefined {
	if (!raw || typeof raw !== 'object') return undefined;
	const src = raw as Record<string, unknown>;
	const out: Record<string, number> = {};
	for (const key of SAMPLING_KEYS) {
		const n = num(src[key]);
		if (n != null) out[key] = n;
	}
	return Object.keys(out).length ? (out as AceSampling) : undefined;
}

// serialize non-empty fields for the server payload and JSON export
export function buildSparse(r: AceRequest): AceRequest {
	const out: AceRequest = {
		caption: String(r.caption || ''),
		plan_sampling: {},
		abc_sampling: {},
		music_sampling: {}
	};
	for (const f of FIELDS) {
		if (f.key === 'caption') continue;
		const val = resolveField(f, get(r, f.key));
		if (val !== undefined) set(out, f.key, val);
	}
	for (const s of SAMPLING_FIELDS) {
		const recipe = resolveSampling(get(r, s.key));
		if (recipe !== undefined) {
			set(out, s.key, recipe);
		} else {
			delete (out as unknown as Rec)[s.key];
		}
	}
	return out;
}

// the value of a cleared field
function cleared(f: FieldDef): unknown {
	return f.type === 'str' ? '' : undefined;
}

// an empty request: every section cleared, so a full reset and a section
// clear leave a field in the exact same state
export function emptyRequest(): AceRequest {
	const r: AceRequest = { caption: '', plan_sampling: {}, abc_sampling: {}, music_sampling: {} };
	for (const f of FIELDS) {
		set(r, f.key, cleared(f));
	}
	return r;
}

// reset all fields in a section to empty/undefined
export function clearSection(r: AceRequest, section: FieldSection): void {
	for (const f of FIELDS) {
		if (f.section !== section) continue;
		set(r, f.key, cleared(f));
	}
	for (const s of SAMPLING_FIELDS) {
		if (s.section !== section) continue;
		set(r, s.key, {});
	}
}
