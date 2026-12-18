import type { AceRequest, AceProps } from './types.js';
import { FETCH_TIMEOUT_MS, JOB_POLL_MS, STREAM_UPDATE_MS } from './config.js';

// shared: submit a request and return the job ID
async function submitJob(url: string, init: RequestInit): Promise<string> {
	const res = await fetch(url, init);
	if (!res.ok) {
		const err = await res.json().catch(() => ({ error: res.statusText }));
		throw new Error(`${res.status} ${err.error || res.statusText}`);
	}
	const data = await res.json();
	return data.id;
}

// POST /synth: submit the full pipeline request, returns job ID.
// format fills output_format so the UI selector drives the encoding. A
// retake sends the latents of its source beside the request (multipart).
export function synthSubmit(req: AceRequest, format: string, srcLatents?: Blob): Promise<string> {
	const body = JSON.stringify({ ...req, output_format: format });
	if (!srcLatents) {
		return submitJob('synth', {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body
		});
	}
	const form = new FormData();
	form.append('request', new Blob([body], { type: 'application/json' }), 'request.json');
	form.append('src_latents', srcLatents, 'src.vae');
	return submitJob('synth', { method: 'POST', body: form });
}

// POST /transcribe (multipart): submit a recording, returns job ID. The
// melody_only field drops the chord symbols from the score.
export function transcribeSubmit(audio: Blob, melodyOnly: boolean): Promise<string> {
	const form = new FormData();
	form.append('audio', audio, 'input.audio');
	if (melodyOnly) {
		form.append('melody_only', '1');
	}
	return submitJob('transcribe', { method: 'POST', body: form });
}

// GET /job?id=X&result=1: fetch a transcribe result, the score it heard.
export async function jobResultTranscribe(id: string): Promise<{ abc: string }> {
	const res = await fetch(`job?id=${encodeURIComponent(id)}&result=1`);
	if (!res.ok) throw new Error(`${res.status} Result not ready`);
	return res.json();
}

// POST /tokenize (multipart): the music codes of latents, read under the
// caption and the lyrics, returns job ID
export function tokenizeSubmit(latents: Blob, caption: string, lyrics: string): Promise<string> {
	const form = new FormData();
	form.append('src_latents', latents, 'src.vae');
	if (caption) form.append('caption', caption);
	if (lyrics) form.append('lyrics', lyrics);
	return submitJob('tokenize', { method: 'POST', body: form });
}

// GET /job?id=X&result=1 of a tokenize: the codes it heard (CSV)
export async function jobResultTokenize(id: string): Promise<{ codes: string }> {
	const res = await fetch(`job?id=${encodeURIComponent(id)}&result=1`);
	if (!res.ok) throw new Error(`${res.status} Result not ready`);
	return res.json();
}

// POST /vae (multipart) with an audio part: encode a recording into its
// latents, raw f32 [frames, 128], returns job ID
export function vaeEncode(audio: Blob): Promise<string> {
	const form = new FormData();
	form.append('audio', audio, 'src.audio');
	return submitJob('vae', { method: 'POST', body: form });
}

// GET /job?id=X&result=1 of an encode: the raw latents
export async function jobResultLatents(id: string): Promise<Blob> {
	const res = await fetch(`job?id=${encodeURIComponent(id)}&result=1`);
	if (!res.ok) throw new Error(`${res.status} Result not ready`);
	return res.blob();
}

// POST /vae (multipart): decode latents into audio in the given format,
// returns job ID
export function vaeDecode(latents: Blob, request: AceRequest, format: string): Promise<string> {
	const form = new FormData();
	form.append('src_latents', latents, 'src.vae');
	form.append(
		'request',
		new Blob([JSON.stringify({ ...request, output_format: format })], { type: 'application/json' }),
		'request.json'
	);
	return submitJob('vae', { method: 'POST', body: form });
}

// GET /job?id=X: the status of a job and, per track, the length its plan
// announces in seconds once the track renders, 0 before
export interface JobState {
	status: string;
	seconds: number[];
}

export async function jobState(id: string): Promise<JobState> {
	const res = await fetch(`job?id=${encodeURIComponent(id)}`, {
		signal: AbortSignal.timeout(FETCH_TIMEOUT_MS)
	});
	if (!res.ok) throw new Error(`${res.status} Job not found`);
	return res.json();
}

// GET /job?id=X&stream=T: follow the audio of a track while it renders.
// onAudio receives the file so far STREAM_UPDATE_MS after bytes arrive, so
// the pieces of one burst land together. Returns the whole file once the
// server closes it: the audio of a job comes from here alone.
export async function followTrack(
	id: string,
	track: number,
	onAudio?: (file: Blob) => void
): Promise<Blob> {
	const res = await fetch(`job?id=${encodeURIComponent(id)}&stream=${track}`);
	if (!res.ok || !res.body) throw new Error(`${res.status} Track not found`);
	const type = res.headers.get('Content-Type') || '';
	const reader = res.body.getReader();
	const chunks: Uint8Array<ArrayBuffer>[] = [];
	let pending = 0;
	for (;;) {
		const { done, value } = await reader.read();
		if (done) {
			clearTimeout(pending);
			return new Blob(chunks, { type });
		}
		chunks.push(value);
		if (onAudio && !pending) {
			pending = window.setTimeout(() => {
				pending = 0;
				onAudio(new Blob(chunks, { type }));
			}, STREAM_UPDATE_MS);
		}
	}
}

// poll until done, throws on failure or cancel.
// no timeout: long jobs (several minutes of music) can take a while.
// the user cancels via the Cancel button if needed.
// retries on network errors (TypeError) and timeouts (DOMException).
// propagates HTTP errors (404 = job evicted, server restarted).
export async function pollJob(id: string): Promise<void> {
	for (;;) {
		try {
			const { status } = await jobState(id);
			if (status === 'done') return;
			if (status === 'failed') throw new Error('Generation failed');
			if (status === 'cancelled') throw new Error('Cancelled');
		} catch (e) {
			if (e instanceof TypeError || e instanceof DOMException) {
				// network down or timeout: retry next cycle
			} else {
				throw e;
			}
		}
		await new Promise((r) => setTimeout(r, JOB_POLL_MS));
	}
}

// One rendered track: its latents and the replay request the server pairs
// with it (plan, score, music codes and exact seeds, replays the track
// deterministically)
export interface JobTrack {
	request: AceRequest;
	latents: Blob;
}

// GET /job?id=X&result=1: the finished tracks of a job. The response is
// multipart/mixed, per track one JSON replay request part and one
// application/octet-stream latent part, in song-major order.
export async function jobResultTracks(id: string): Promise<JobTrack[]> {
	const res = await fetch(`job?id=${encodeURIComponent(id)}&result=1`);
	if (!res.ok) throw new Error(`${res.status} Result not ready`);
	const ct = res.headers.get('Content-Type') || '';
	const match = ct.match(/boundary=([^\s;]+)/);
	if (!match) throw new Error('Missing boundary in multipart response');
	const parts = parseMultipartParts(new Uint8Array(await res.arrayBuffer()), match[1]);

	const tracks: JobTrack[] = [];
	let request: AceRequest | null = null;
	for (const part of parts) {
		if (part.type === 'application/json') {
			request = JSON.parse(await part.text()) as AceRequest;
		} else if (request) {
			tracks.push({ request, latents: part });
			request = null;
		}
	}
	return tracks;
}

// Split a multipart/mixed body on its boundary and return one Blob per
// part, typed by the part's own Content-Type header.
function parseMultipartParts(buf: Uint8Array, boundary: string): Blob[] {
	const enc = new TextEncoder();
	const delim = enc.encode('--' + boundary);
	const dec = new TextDecoder();
	const results: Blob[] = [];

	// find all boundary positions
	const positions: number[] = [];
	for (let i = 0; i <= buf.length - delim.length; i++) {
		let ok = true;
		for (let j = 0; j < delim.length; j++) {
			if (buf[i + j] !== delim[j]) {
				ok = false;
				break;
			}
		}
		if (ok) positions.push(i);
	}

	for (let p = 0; p < positions.length - 1; p++) {
		const partStart = positions[p] + delim.length + 2;
		const partEnd = positions[p + 1] - 2;
		if (partStart >= partEnd) continue;

		// split headers from body at \r\n\r\n
		let splitAt = -1;
		for (let i = partStart; i < partEnd - 3; i++) {
			if (buf[i] === 13 && buf[i + 1] === 10 && buf[i + 2] === 13 && buf[i + 3] === 10) {
				splitAt = i;
				break;
			}
		}
		if (splitAt < 0) continue;

		// scan headers for Content-Type. Headers are CRLF-separated ASCII.
		const headerText = dec.decode(buf.slice(partStart, splitAt));
		let contentType = 'application/octet-stream';
		for (const line of headerText.split(/\r\n/)) {
			const m = line.match(/^Content-Type:\s*(.+)$/i);
			if (m) {
				contentType = m[1].trim();
				break;
			}
		}

		const body = buf.slice(splitAt + 4, partEnd);
		results.push(new Blob([body], { type: contentType }));
	}

	return results;
}

// POST /job?id=X&cancel=1: cancel a specific job
export async function cancelJob(id: string): Promise<void> {
	await fetch(`job?id=${encodeURIComponent(id)}&cancel=1`, { method: 'POST' });
}

// GET /props: server config (2s timeout)
export async function props(): Promise<AceProps> {
	const res = await fetch('props', {
		signal: AbortSignal.timeout(FETCH_TIMEOUT_MS)
	});
	if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
	return res.json();
}
