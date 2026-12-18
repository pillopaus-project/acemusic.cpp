<script lang="ts">
	import { onMount } from 'svelte';
	import { parse as yamlParse, stringify as yamlStringify } from 'yaml';
	import { RotateCcw, Download, FolderOpen, X } from '@lucide/svelte';
	import { app, toast, setRequest } from '../lib/state.svelte.js';
	import { example } from '../lib/example.js';
	import {
		synthSubmit,
		pollJob,
		jobState,
		followTrack,
		jobResultTracks,
		cancelJob,
		vaeDecode
	} from '../lib/api.js';
	import type { JobTrack } from '../lib/api.js';
	import { putSong, getAllSongs, saveJob, loadJob, clearJob } from '../lib/db.js';
	import { num, buildSparse, clearSection, emptyRequest } from '../lib/fields.js';
	import { SAMPLER_AB3, SAMPLER_EULER } from '../lib/config.js';
	import type { AceRequest, Song } from '../lib/types.js';
	import type { PendingJob } from '../lib/db.js';
	import Dialog from './Dialog.svelte';
	import DialogButton from './DialogButton.svelte';

	let busy = $state(false);
	let fileInput: HTMLInputElement;
	let saveFormatOpen = $state(false);
	let takeOpen = $state(false);

	let d = $derived(app.props?.defaults);

	// The menus show the published default until a value is picked, so the
	// request carries a choice only when it is yours.
	let abc = $derived(app.request.abc ?? d?.abc ?? false);
	let streaming = $derived(app.request.streaming ?? d?.streaming ?? true);
	let sampler = $derived(app.request.sampler || d?.sampler || '');

	// resume a pending job after page reload, or land a fresh submission.
	// shared tail of both the onMount resume and the generate path.
	async function landJob(job: PendingJob) {
		const request = job.request;
		const n = (num(request.lm_batch_size) ?? 1) * (num(request.synth_batch_size) ?? 1);
		// A track gets its card when its audio starts, and the card follows
		// the audio as it grows. Unsaved cards are those of the job.
		const show = async (t: number, file: Blob) => {
			const created = job.created + t;
			const card = app.songs.find((s) => s.created === created);
			if (card) {
				card.audio = file;
				return;
			}
			const { seconds } = await jobState(job.id);
			if (app.songs.some((s) => s.created === created)) return;
			app.songs = [
				{
					name: n > 1 ? `${job.name} ${t}` : job.name,
					format: job.format,
					created,
					caption: request.caption || '',
					seed: num(request.lm_seed) ?? 0,
					duration: 0,
					score: '',
					request,
					audio: file,
					rendering: seconds[t] ?? 0
				},
				...app.songs
			];
		};
		const followers = Array.from({ length: n }, (_, t) =>
			followTrack(job.id, t, (file) => show(t, file))
		);
		let tracks: JobTrack[];
		let audio: Blob[];
		try {
			await pollJob(job.id);
			tracks = await jobResultTracks(job.id);
			// a stream that broke is read again, the server keeps the file
			audio = await Promise.all(followers.map((f, t) => f.catch(() => followTrack(job.id, t))));
		} catch (e) {
			app.songs = app.songs.filter((s) => s.id != null);
			throw e;
		} finally {
			clearJob();
		}
		// one card per track, in the place of the one that followed it. The
		// card keeps the track's replay request: the plan, the score, the
		// music codes and the exact seeds.
		for (let i = 0; i < tracks.length; i++) {
			const r = tracks[i].request;
			const t =
				((num(r.lm_seed) ?? 0) - (num(request.lm_seed) ?? 0)) *
					(num(request.synth_batch_size) ?? 1) +
				((num(r.seed) ?? 0) - (num(request.seed) ?? 0));
			const song: Song = {
				name: n > 1 ? `${job.name} ${t}` : job.name,
				format: job.format,
				created: job.created + t,
				caption: r.caption || '',
				seed: r.lm_seed ?? 0,
				duration: 0,
				score: r.score || '',
				request: r,
				audio: audio[t],
				latents: tracks[i].latents
			};
			song.id = await putSong(song);
		}
		app.songs = (await getAllSongs()).reverse();
		// The plan and the score travel back: resubmitting them varies the
		// performance of the same composition. The music codes stay out, they
		// would render the very same music.
		if (tracks.length) {
			app.request.plan = tracks[0].request.plan || '';
			app.request.score = tracks[0].request.score || '';
		}
	}

	// on mount: resume polling for a pending job in localStorage.
	onMount(() => {
		const job = loadJob();
		if (job) {
			busy = true;
			landJob(job)
				.catch(() => {
					clearJob();
				})
				.finally(() => {
					busy = false;
				});
		}
	});

	function reset() {
		app.name = '';
		setRequest(emptyRequest());
	}

	function saveAs(format: 'json' | 'yaml') {
		const req = buildRequest();
		const text = format === 'json' ? JSON.stringify(req, null, 2) : yamlStringify(req);
		const mime = format === 'json' ? 'application/json' : 'application/x-yaml';
		const blob = new Blob([text], { type: mime });
		const url = URL.createObjectURL(blob);
		const a = document.createElement('a');
		a.href = url;
		const safe = app.name.replace(/[\\/:*?"<>|\x00-\x1f]/g, '') || 'request';
		a.download = `${safe}.${format}`;
		a.click();
		URL.revokeObjectURL(url);
	}

	function importJson() {
		fileInput.click();
	}

	function onFileSelected(e: Event) {
		const input = e.target as HTMLInputElement;
		const file = input.files?.[0];
		if (!file) return;
		// reset so the same file can be re-opened
		input.value = '';

		const ext = file.name.split('.').pop()?.toLowerCase() || '';

		// MP3 or WAV: a song card with the audio alone, transcribed from the
		// card into the score of a cover
		if (ext === 'mp3' || ext === 'wav') {
			openAudio(file, ext);
			return;
		}

		// VAE latents: decoded through /vae into the audio, a card holding
		// both from the start
		if (ext === 'vae') {
			openLatents(file);
			return;
		}

		// JSON and YAML share the same load path: parse, push the request into
		// the form, and use the file basename as app.name.
		const parsers: Record<string, (s: string) => AceRequest> = {
			json: JSON.parse,
			yml: yamlParse,
			yaml: yamlParse
		};
		const parse = parsers[ext];
		if (!parse) {
			toast('Unsupported file type: ' + ext);
			return;
		}
		file
			.text()
			.then((text) => {
				const parsed = parse(text) as any;

				// optional title field: lets a LLM authored YAML/JSON pre-fill
				// the song name on import. Stripped before setRequest.
				const importedName =
					typeof parsed?.title === 'string' && parsed.title.trim() ? parsed.title.trim() : '';
				delete parsed.title;
				setRequest(parsed as AceRequest);
				app.name = importedName || file.name.replace(/\.(json|ya?ml)$/i, '') || 'Imported';
			})
			.catch(() => {
				toast(`Invalid ${ext.toUpperCase()} file`);
			});
	}

	// open audio file: create song card with audio only (no server call).
	// use Transcribe on the card to read its score.
	async function openAudio(file: File, ext: string) {
		const blob = new Blob([await file.arrayBuffer()], {
			type: ext === 'wav' ? 'audio/wav' : 'audio/mpeg'
		});
		const name = file.name.replace(/\.(mp3|wav)$/i, '') || 'Imported';
		const song: Song = {
			name,
			format: ext,
			created: Date.now(),
			caption: '',
			seed: 0,
			duration: 0,
			score: '',
			request: emptyRequest(),
			audio: blob
		};
		song.id = await putSong(song);
		app.songs.unshift(song);
		app.name = name;
		toast('Opened: ' + name, 4000, true);
	}

	// open VAE latents file: check the framing, decode it through /vae, then
	// create a card with the audio and the latents
	async function openLatents(file: File) {
		const buf = await file.arrayBuffer();
		if (buf.byteLength === 0 || buf.byteLength % 512 !== 0) {
			toast('Invalid .vae file: size must be a multiple of 512 bytes (128 channels x f32)');
			return;
		}
		const latents = new Blob([buf], { type: 'application/octet-stream' });
		const name = file.name.replace(/\.vae$/i, '') || 'Imported';
		const format = app.format;
		try {
			const jobId = await vaeDecode(latents, buildRequest(), format);
			await pollJob(jobId);
			const song: Song = {
				name,
				format,
				created: Date.now(),
				caption: '',
				seed: 0,
				duration: 0,
				score: '',
				request: emptyRequest(),
				audio: await followTrack(jobId, 0),
				latents
			};
			song.id = await putSong(song);
			app.songs.unshift(song);
			app.name = name;
			toast('Opened: ' + name, 4000, true);
		} catch (e: unknown) {
			toast(e instanceof Error ? e.message : String(e));
		}
	}

	// snapshot app.request into a clean AceRequest with proper types.
	// bind:value guarantees app.request always matches the DOM.
	function buildRequest(): AceRequest {
		return buildSparse(app.request);
	}

	// Example: pick a random official example prompt, fill the form and name
	// the song after it
	function pickExample() {
		const ex = example();
		setRequest(ex.request);
		app.name = ex.title;
	}

	// Generate: submit the request, poll until done, land the song card.
	// The webui resolves the seeds so the stored request reproduces the song.
	async function generate() {
		busy = true;
		try {
			const req = buildRequest();
			// Both seeds are resolved here so the stored request replays the
			// exact track, the token draw and the flow noise alike
			const userLmSeed = num(req.lm_seed);
			req.lm_seed =
				userLmSeed != null && userLmSeed >= 0
					? userLmSeed
					: Math.floor(Math.random() * 0x100000000);
			const userSeed = num(req.seed);
			req.seed =
				userSeed != null && userSeed >= 0 ? userSeed : Math.floor(Math.random() * 0x100000000);

			// A source card opens the song with its section: its latents ride
			// beside the request, the music codes of the form in source_tokens
			const src = app.srcSongId != null ? app.songs.find((s) => s.id === app.srcSongId) : null;
			if (src && !src.latents) {
				toast('The Src audio card has no VAE latents: compute them first');
				return;
			}
			if (src && !req.music_tokens) {
				toast('Music codes empty: Edit prompt or Tokenize audio on the Src audio card');
				return;
			}
			if (src) {
				req.source_tokens = req.music_tokens;
				req.music_tokens = undefined;
				req.streaming = undefined;
			}

			const format = app.format;
			const jobId = await synthSubmit(req, format, src?.latents);
			const job: PendingJob = {
				id: jobId,
				name: app.name || 'Untitled',
				created: Date.now(),
				format,
				request: req
			};
			saveJob(job);
			await landJob(job);
		} catch (e: unknown) {
			toast(e instanceof Error ? e.message : String(e));
		} finally {
			busy = false;
		}
	}

	// A request carrying music codes renders the take they hold, so the run
	// asks which take is wanted before it starts. An empty box goes straight
	// to the pipeline.
	function askTake() {
		if (app.request.music_tokens?.trim() && app.srcSongId == null) {
			takeOpen = true;
			return;
		}
		generate();
	}

	// The codes leave the request and both seeds go back to a free draw, so
	// the language model performs the prompt again instead of retracing the take
	function newTake() {
		app.request.music_tokens = '';
		app.request.lm_seed = -1;
		app.request.seed = -1;
		generate();
	}

	// cancel the active pipeline job
	async function cancelPipeline() {
		try {
			const job = loadJob();
			if (job) await cancelJob(job.id);
		} catch {}
	}

	function ph(v: unknown): string {
		return v != null ? String(v) : '';
	}
</script>

<form class="request-form" onsubmit={(e) => e.preventDefault()}>
	<input
		type="file"
		accept=".json,.yml,.yaml,.mp3,.wav,.vae"
		bind:this={fileInput}
		onchange={onFileSelected}
		hidden
	/>
	<div class="toolbar">
		<button type="button" onclick={importJson} title="Open JSON/YAML prompt"
			><FolderOpen size={14} /> Open</button
		>
		<button
			type="button"
			onclick={() => (saveFormatOpen = true)}
			title="Save prompt as JSON or YAML"><Download size={14} /> Save</button
		>
		<button type="button" onclick={reset} title="Reset prompt"><RotateCcw size={14} /> Reset</button
		>
	</div>

	<div class="section-title">Name</div>
	<input type="text" bind:value={app.name} placeholder="Untitled" />

	<div class="section-title">Caption</div>
	<textarea
		rows="8"
		placeholder="An upbeat synth pop song with a driving bass line and bright female vocals..."
		bind:value={app.request.caption}
	></textarea>

	<div class="section-title">Lyrics</div>
	<textarea
		rows="8"
		placeholder={'[verse]\nWrite your lyrics here, or leave empty for an instrumental...'}
		bind:value={app.request.lyrics}
	></textarea>

	<div class="section-title section-header">
		Plan
		<button
			type="button"
			class="clear-btn"
			title="Clear plan"
			onclick={() => (app.request.plan = '')}
			aria-label="Clear plan"
		>
			<X size={20} />
		</button>
	</div>
	<textarea
		rows="8"
		placeholder={'Left empty the model writes one.\nbpm: 120\ncaption: ...\nduration: 180\nkeyscale: C major\nlanguage: en\ntimesignature: 4'}
		bind:value={app.request.plan}
	></textarea>

	<div class="section-title section-header">
		Score
		<button
			type="button"
			class="clear-btn"
			title="Clear score"
			onclick={() => (app.request.score = '')}
			aria-label="Clear score"
		>
			<X size={20} />
		</button>
	</div>
	<textarea
		rows="8"
		placeholder={'ABC notation of a cover. Left empty the model writes one when asked to.\nX:1\nL:1/8\nM:4/4\nK:C\n"C"c2 e2 g2 c\'2|'}
		bind:value={app.request.score}
	></textarea>

	<div class="section-title section-header">
		LM configuration
		<button
			type="button"
			class="clear-btn"
			title="Clear LM configuration"
			onclick={() => clearSection(app.request, 'lm')}
			aria-label="Clear LM configuration"
		>
			<X size={20} />
		</button>
	</div>
	<div class="field-row">
		<span class="field-label">Score</span>
		<select
			class="field-select"
			value={abc ? 'on' : 'off'}
			onchange={(e) => (app.request.abc = e.currentTarget.value === 'on')}
			title="Whether the language model writes an ABC score between its plan and the music."
		>
			<option value="off">Off: plan, then music</option>
			<option value="on">On: plan, score, then music</option>
		</select>
	</div>
	<div class="meta-grid">
		<label
			>Duration <input
				type="text"
				placeholder={ph(d?.duration)}
				bind:value={app.request.duration}
				title="Target length in seconds, 600 at most. -1 lets the plan choose it."
			/></label
		>
		<label
			>BPM <input
				type="text"
				placeholder={ph(d?.bpm)}
				bind:value={app.request.bpm}
				title="Tempo the plan has to follow. -1 lets the model choose it."
			/></label
		>
		<label
			>Key <input
				type="text"
				placeholder={ph(d?.keyscale)}
				bind:value={app.request.keyscale}
				title="Key and scale the plan has to follow, like A minor. Left empty the model chooses it."
			/></label
		>
		<label
			>Time signature <input
				type="text"
				placeholder={ph(d?.timesignature)}
				bind:value={app.request.timesignature}
				title="Beats per bar the plan has to follow, like 4. Left empty the model chooses it."
			/></label
		>
		<label
			>LM batch <input
				type="text"
				placeholder={ph(d?.lm_batch_size)}
				bind:value={app.request.lm_batch_size}
				title="Songs drawn from this prompt, each with its own plan and codes, seeds LM seed + index."
			/></label
		>
		<label
			>LM seed <input
				type="text"
				placeholder={ph(d?.lm_seed)}
				bind:value={app.request.lm_seed}
				title="Seed of the token draw: the plan, the score and the music codes come from this one."
			/></label
		>
	</div>

	<details class="has-clear">
		<summary>Plan sampling</summary>
		<button
			type="button"
			class="clear-btn details-clear"
			title="Clear plan sampling"
			onclick={() => clearSection(app.request, 'plan')}
			aria-label="Clear plan sampling"
		>
			<X size={20} />
		</button>
		<div class="details-body">
			<div class="meta-grid">
				<label
					>Temperature <input
						type="text"
						placeholder={ph(d?.plan_sampling?.temperature)}
						bind:value={app.request.plan_sampling.temperature}
					/></label
				>
				<label
					>Top K <input
						type="text"
						placeholder={ph(d?.plan_sampling?.top_k)}
						bind:value={app.request.plan_sampling.top_k}
					/></label
				>
				<label
					>Top P <input
						type="text"
						placeholder={ph(d?.plan_sampling?.top_p)}
						bind:value={app.request.plan_sampling.top_p}
					/></label
				>
				<label
					>Repetition penalty <input
						type="text"
						placeholder={ph(d?.plan_sampling?.repetition_penalty)}
						bind:value={app.request.plan_sampling.repetition_penalty}
					/></label
				>
				<label
					>Penalty window <input
						type="text"
						placeholder={ph(d?.plan_sampling?.penalty_window)}
						bind:value={app.request.plan_sampling.penalty_window}
					/></label
				>
			</div>
		</div>
	</details>

	<details class="has-clear">
		<summary>Score sampling</summary>
		<button
			type="button"
			class="clear-btn details-clear"
			title="Clear score sampling"
			onclick={() => clearSection(app.request, 'score')}
			aria-label="Clear score sampling"
		>
			<X size={20} />
		</button>
		<div class="details-body">
			<div class="meta-grid">
				<label
					>Temperature <input
						type="text"
						placeholder={ph(d?.abc_sampling?.temperature)}
						bind:value={app.request.abc_sampling.temperature}
					/></label
				>
				<label
					>Top K <input
						type="text"
						placeholder={ph(d?.abc_sampling?.top_k)}
						bind:value={app.request.abc_sampling.top_k}
					/></label
				>
				<label
					>Top P <input
						type="text"
						placeholder={ph(d?.abc_sampling?.top_p)}
						bind:value={app.request.abc_sampling.top_p}
					/></label
				>
				<label
					>Repetition penalty <input
						type="text"
						placeholder={ph(d?.abc_sampling?.repetition_penalty)}
						bind:value={app.request.abc_sampling.repetition_penalty}
					/></label
				>
				<label
					>Penalty window <input
						type="text"
						placeholder={ph(d?.abc_sampling?.penalty_window)}
						bind:value={app.request.abc_sampling.penalty_window}
					/></label
				>
			</div>
		</div>
	</details>

	<details class="has-clear">
		<summary>Music sampling</summary>
		<button
			type="button"
			class="clear-btn details-clear"
			title="Clear music sampling"
			onclick={() => clearSection(app.request, 'music')}
			aria-label="Clear music sampling"
		>
			<X size={20} />
		</button>
		<div class="details-body">
			<div class="meta-grid">
				<label
					>Temperature <input
						type="text"
						placeholder={ph(d?.music_sampling?.temperature)}
						bind:value={app.request.music_sampling.temperature}
					/></label
				>
				<label
					>Top K <input
						type="text"
						placeholder={ph(d?.music_sampling?.top_k)}
						bind:value={app.request.music_sampling.top_k}
					/></label
				>
				<label
					>Top P <input
						type="text"
						placeholder={ph(d?.music_sampling?.top_p)}
						bind:value={app.request.music_sampling.top_p}
					/></label
				>
				<label
					>Repetition penalty <input
						type="text"
						placeholder={ph(d?.music_sampling?.repetition_penalty)}
						bind:value={app.request.music_sampling.repetition_penalty}
					/></label
				>
				<label
					>Penalty window <input
						type="text"
						placeholder={ph(d?.music_sampling?.penalty_window)}
						bind:value={app.request.music_sampling.penalty_window}
					/></label
				>
			</div>
			<div class="section-title">Music codes</div>
			<textarea
				rows="4"
				placeholder="Comma separated codes, 25 per second. They render without the language model, under the plan or else the caption and the lyrics."
				bind:value={app.request.music_tokens}
			></textarea>
		</div>
	</details>

	<details class="has-clear">
		<summary>Advanced and post-processing</summary>
		<button
			type="button"
			class="clear-btn details-clear"
			title="Clear advanced and post-processing"
			onclick={() => clearSection(app.request, 'post')}
			aria-label="Clear advanced and post-processing"
		>
			<X size={20} />
		</button>
		<div class="details-body">
			<div class="field-row">
				<span class="field-label">Mode</span>
				<select
					class="field-select"
					value={streaming ? 'windows' : 'whole'}
					onchange={(e) => (app.request.streaming = e.currentTarget.value === 'windows')}
					title="How the DiT renders the song."
				>
					<option value="windows">Windows: 30 s at a time, as the release streams</option>
					<option value="whole">Whole song: one pass over every frame</option>
				</select>
			</div>
			<div class="field-row">
				<span class="field-label">Sampler</span>
				<select
					class="field-select"
					value={sampler}
					onchange={(e) => (app.request.sampler = e.currentTarget.value)}
					title="Solver of the flow matching."
				>
					<option value={SAMPLER_AB3}>AB3: 15 steps by default</option>
					<option value={SAMPLER_EULER}>Euler: 16 steps by default</option>
				</select>
			</div>
			<div class="meta-grid">
				<label
					>Steps <input
						type="text"
						placeholder={ph(d?.steps)}
						bind:value={app.request.steps}
						title="Flow matching steps, 100 at most. -1 is the default of the sampler."
					/></label
				>
				<label
					>Redo <input
						type="text"
						placeholder={ph(d?.redo)}
						bind:value={app.request.redo}
						title="Frames a window shares with the previous one and generates again: 12, 16 or 32."
					/></label
				>
				<label
					>Synth batch <input
						type="text"
						placeholder={ph(d?.synth_batch_size)}
						bind:value={app.request.synth_batch_size}
						title="Renderings of each song, on the same music codes, seeds Seed + index."
					/></label
				>
				<label
					>Source start <input
						type="text"
						placeholder={ph(d?.source_start)}
						bind:value={app.request.source_start}
						title="Seconds into the Src audio card where the section opening the song starts. Drag on its waveform to set the section."
					/></label
				>
				<label
					>Source end <input
						type="text"
						placeholder={ph(d?.source_end)}
						bind:value={app.request.source_end}
						title="Seconds into the Src audio card where the section ends and the model writes on, -1 its end."
					/></label
				>
				<label
					>Seed <input
						type="text"
						placeholder={ph(d?.seed)}
						bind:value={app.request.seed}
						title="Seed of the flow noise: the sound of the rendering comes from this one."
					/></label
				>
				<label
					>MP3 bitrate <input
						type="text"
						placeholder={ph(d?.mp3_bitrate)}
						bind:value={app.request.mp3_bitrate}
					/></label
				>
				<label
					>Format <select bind:value={app.format} title="Output audio format.">
						<option value="mp3">MP3</option>
						<option value="wav16">WAV16</option>
						<option value="wav24">WAV24</option>
						<option value="wav32">WAV32</option>
					</select></label
				>
			</div>
		</div>
	</details>

	<div class="action-row">
		<button
			type="button"
			disabled={busy}
			onclick={pickExample}
			title="Pick a random official example prompt">Example</button
		>
		<button
			type="button"
			disabled={busy}
			onclick={askTake}
			title="Run the full pipeline: plan, score, music codes, DiT, audio decoder">Generate</button
		>
		<button type="button" disabled={!busy} onclick={cancelPipeline} title="Cancel the active job"
			>Cancel</button
		>
	</div>
</form>

<Dialog bind:open={takeOpen} title="Reuse this take?">
	{#snippet body()}
		The music codes hold a performance already written. Keeping them renders it again, dropping them
		performs the prompt anew.
	{/snippet}
	{#snippet actions(close)}
		<DialogButton
			onclick={() => {
				close();
				generate();
			}}>Same take</DialogButton
		>
		<DialogButton
			onclick={() => {
				close();
				newTake();
			}}>New take</DialogButton
		>
	{/snippet}
</Dialog>

<Dialog bind:open={saveFormatOpen} title="Save format">
	{#snippet actions(close)}
		<DialogButton onclick={close}>Cancel</DialogButton>
		<DialogButton
			onclick={() => {
				saveAs('json');
				close();
			}}>JSON</DialogButton
		>
		<DialogButton
			onclick={() => {
				saveAs('yaml');
				close();
			}}>YAML</DialogButton
		>
	{/snippet}
</Dialog>

<style>
	.request-form {
		display: flex;
		flex-direction: column;
		gap: 0.75rem;
	}
	.toolbar {
		display: flex;
		gap: 0.5rem;
	}
	.toolbar button {
		flex: 1;
		display: flex;
		align-items: center;
		justify-content: center;
		gap: 0.3rem;
	}
	label {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
		font-size: 0.85rem;
		color: var(--fg-dim);
	}
	.section-title {
		font-size: 0.85rem;
		color: var(--fg);
		font-weight: 600;
		padding: 0.4rem 0 0;
	}
	.section-header {
		display: flex;
		align-items: center;
		justify-content: space-between;
	}
	.has-clear {
		position: relative;
	}
	.details-clear {
		position: absolute;
		top: 0.4rem;
		right: 0;
	}
	.clear-btn {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		padding: 0;
		border: none;
		background: transparent;
		color: var(--fg-dim);
		cursor: pointer;
		line-height: 0;
	}
	.clear-btn:hover {
		color: var(--fg);
	}
	textarea,
	input[type='text'],
	select {
		font-family: inherit;
		font-size: 0.9rem;
		padding: 0.4rem 0.5rem;
		border: 1px solid var(--border);
		border-radius: 4px;
		background: var(--bg-input);
		color: var(--fg);
		resize: vertical;
	}
	textarea:focus,
	input:focus {
		outline: 2px solid var(--focus);
		outline-offset: -1px;
	}
	.field-row {
		display: flex;
		align-items: center;
		gap: 0.5rem;
	}
	.field-label {
		font-size: 0.85rem;
		color: var(--fg-dim);
		flex-shrink: 0;
		min-width: 2rem;
	}
	.field-select {
		flex: 1;
		min-width: 0;
	}

	.meta-grid {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(8rem, 1fr));
		gap: 0.5rem;
	}
	details summary {
		cursor: pointer;
		font-size: 0.85rem;
		color: var(--fg);
		font-weight: 600;
		padding: 0.4rem 0;
	}
	details summary:hover {
		color: var(--fg);
	}
	.details-body {
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
		padding: 0.25rem 0 0.5rem;
	}
	.action-row {
		display: flex;
		gap: 0.5rem;
	}
	.action-row button {
		flex: 1;
	}
	button {
		padding: 0.5rem 1rem;
		border: 1px solid var(--border);
		border-radius: 4px;
		background: var(--bg-btn);
		color: var(--fg);
		cursor: pointer;
		font-size: 0.85rem;
	}
	button:hover:not(:disabled) {
		background: var(--bg-btn-hover);
	}
	button:disabled {
		opacity: 0.4;
	}
</style>
