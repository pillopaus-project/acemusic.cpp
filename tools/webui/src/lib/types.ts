// mirrors AceRequest from request.h
// all fields optional except caption: unset = server applies default

// one sampling recipe per autoregressive stage
export interface AceSampling {
	temperature?: number;
	top_k?: number;
	top_p?: number;
	repetition_penalty?: number;
	penalty_window?: number;
}

export interface AceRequest {
	caption: string;
	lyrics?: string;
	abc?: boolean;
	// the fields of the plan, without the tags the model writes around them
	plan?: string;
	score?: string;
	bpm?: number;
	keyscale?: string;
	timesignature?: string;
	duration?: number;
	lm_seed?: number;
	seed?: number;
	sampler?: string;
	steps?: number;
	streaming?: boolean;
	redo?: number;
	lm_batch_size?: number;
	synth_batch_size?: number;
	music_tokens?: string;
	// continuation: the codes of the Src audio card, filled at submit, and
	// the section of it in seconds that opens the song, -1 its end
	source_tokens?: string;
	source_start?: number;
	source_end?: number;
	plan_sampling: AceSampling;
	abc_sampling: AceSampling;
	music_sampling: AceSampling;
	output_format?: string;
	mp3_bitrate?: number;
}

// GET /props response
export interface AceProps {
	version: string;
	lm: string;
	dit: string;
	decoder: string;
	// whether the server was given a transcriber, which serves /transcribe
	transcriber: boolean;
	// whether the server was given a VAE encoder, which turns audio into
	// latents on /vae
	encoder: boolean;
	// whether the server was given an LM audio tokenizer, which serves
	// /tokenize: latents to music codes
	tokenizer: boolean;
	sample_rate: number;
	frame_rate: number;
	context: number;
	max_batch: number;
	defaults: AceRequest;
}

// what we store in IndexedDB per song
export interface Song {
	id?: number;
	name: string;
	format: string;
	created: number;
	caption: string;
	seed: number; // the LM seed, the one that decides which song it is
	// length of the audio in seconds, decoded once and cached with the peaks
	duration: number;
	// the score of the song, written by the model, given or transcribed
	score: string;
	request: AceRequest;
	audio: Blob;
	// set while the track renders, its audio growing: the length its plan
	// announces in seconds, 0 before the server tells
	rendering?: number;
	// raw f32 [T * 128] latents the audio decoder produced this audio from.
	// Present for songs from /synth, for .vae files opened and for audio the
	// encoder turned into latents.
	latents?: Blob;
	// user-marked favorite, persisted across reloads. Acts as a sticky
	// flag for the bulk "Delete non-favorites" action.
	favorite?: boolean;
	// 4096 normalized peaks [0..1] cached after the first decode, so F5
	// and re-mounts skip decodeAudioData entirely. Downsampled at draw
	// time to whatever canvas width is on screen.
	peaks?: Float32Array;
}
