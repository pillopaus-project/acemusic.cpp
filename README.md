# acemusic.cpp

Local ACE Music V1 Flash song generation server with browser UI, powered
by GGML. A caption and lyrics in, complete stereo 48kHz songs out, with the
plan and the symbolic score the model wrote on the way.
Runs on CPU, CUDA, Metal, Vulkan.

The model is ACE Music v1 Flash by [ACE Music](https://acemusic.ai). Its
weights, and the GGUF conversions of them, are under the
[ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE),
not under the license of this code.

## Download models

Grab one GGUF of each type from Hugging Face and drop them in the
`models/` folder:

https://huggingface.co/Serveurperso/ACE-Music-V1-Flash-GGUF/tree/main

| Type | Pick one | Size |
|------|----------|------|
| Language model | ACE-Music-V1-Flash-lm-Q8_0.gguf | 2.09 GB |
| DiT | ACE-Music-V1-Flash-dit-Q8_0.gguf | 3.20 GB |
| Audio decoder | ACE-Music-V1-Flash-decoder-F32.gguf | 724 MB |
| VAE encoder (optional) | ACE-Music-V1-Flash-encoder-BF16.gguf | 156 MB |
| Audio tokenizer (optional) | ACE-Music-V1-Flash-tokenizer-F32.gguf | 285 MB |
| Audio encoder (optional) | MERT-v2-FullSong-Q8_0.gguf | 902 MB |
| Transcriber (optional) | SheetSage2-Q8_0.gguf | 106 MB |

Q8_0 is near lossless. The language model and the DiT also ship in BF16 /
Q6_K / Q5_K_M, the audio decoder in F32 only since its weights are the
audio. The transcriber turns a recording into its score for covers, a head
on the MERT audio encoder it finds beside it in the same quant; both ship
in F32 / Q8_0 and load only when used. The VAE encoder turns a recording
into the latents the audio decoder reads; ACE Music does not publish one,
this one is a network trained to them by romananderson (see Convert). The
audio tokenizer reads those latents with the language model and a LoRA of
HoppouAI and writes the music codes of a recording, what a continuation
opens with.

Alternative: `./models.sh` downloads the default set automatically
(needs `pip install hf`), `./models.sh --all` everything.

## VRAM

Peak VRAM of a 2 minute song, three ways to run each set, from the most
comfortable to the smallest:

| Set | Default (realtime song streaming) | `--low-vram` (no streaming) | `--low-vram` and smaller tiles |
|-----|-----------------------------------|-----------------------------|--------------------------------|
| BF16 | 12.9 GB | 5.8 GB | no gain |
| Q8_0 | 8.8 GB | 3.9 GB | 3.6 GB with `--vae-chunk 96 --vae-overlap 16` |
| Q6_K | 7.8 GB | 3.9 GB | 3.0 GB with `--vae-chunk 80 --vae-overlap 16` |
| Q5_K_M | 7.3 GB | 3.9 GB | 2.7 GB with `--vae-chunk 64 --vae-overlap 16` |

- Default: every model stays in VRAM and a song plays while it renders.
- `--low-vram`: one model in VRAM at a time, a song renders after its last
  music code. From Q8_0 down the peak is the audio decoder, which is never
  quantized: a smaller quant alone does not lower it.
- Smaller tiles: the audio decoder works on tiles of latent frames,
  `--vae-chunk` frames each and `--vae-overlap` shared by two tiles, 128
  and 32 by default as the model sets them. The tiles of the table bring
  the decoder below the DiT of each quant, for the same audio within
  rounding. Keep the overlap at 16: less degrades the audio.

## Build

```
git clone --recurse-submodules https://github.com/ServeurpersoCom/acemusic.cpp.git
cd acemusic.cpp
```

### Windows

To build from source, install
[Visual C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
(select "Desktop development with C++" workload) and optionally the
[CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) and/or the
[Vulkan SDK](https://vulkan.lunarg.com/sdk/home).

```cmd
buildcuda.cmd     # NVIDIA GPU
buildvulkan.cmd   # AMD/Intel GPU (Vulkan)
buildall.cmd      # all backends (CUDA + Vulkan + CPU, runtime loading)
```

### Linux / macOS

```bash
./buildcuda.sh    # NVIDIA GPU
./buildvulkan.sh  # AMD/Intel GPU (Vulkan)
./buildcpu.sh     # CPU only (with BLAS)
./buildall.sh     # all backends (CUDA + Vulkan + CPU, runtime loading)
```

`-DGGML_SOURCE_DIR=<path>` swaps the ggml submodule for another tree (upstream ggml, llama.cpp/ggml).

macOS auto-enables Metal and Accelerate BLAS with any of the above.

## Convert

To build the GGUFs locally from the official checkpoints instead, download
[ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash),
for the VAE encoder `ace_spec_encoder_v2` of
[romananderson/ACE-Music-V1-Flash-utils](https://huggingface.co/romananderson/ACE-Music-V1-Flash-utils),
for the audio tokenizer the LoRA and the projector of
[HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer),
and for the transcriber [m-a-p/SheetSage2](https://huggingface.co/m-a-p/SheetSage2)
with its base model [m-a-p/MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong)
(both gated, accept their terms and `hf auth login` first), into
`checkpoints/`.

```bash
pip install hf gguf numpy py3langid==0.3.0 pretty_midi mir_eval
./checkpoints.sh  # downloads the repositories
./convert.py      # native GGUF, byte-exact dtypes from the source
./quantize.sh     # every quant from the natives, idempotent
```

| GGUF | Component | Size |
|------|-----------|------|
| ACE-Music-V1-Flash-lm-BF16.gguf | Looped Qwen3.5 2B language model | 3.92 GB |
| ACE-Music-V1-Flash-dit-BF16.gguf | Flow matching DiT, its two text encoders, the language identification model | 5.89 GB |
| ACE-Music-V1-Flash-decoder-F32.gguf | Spectral audio decoder | 724 MB |
| ACE-Music-V1-Flash-encoder-BF16.gguf | VAE encoder, its base pass without the closed loop refiner | 156 MB |
| ACE-Music-V1-Flash-tokenizer-F32.gguf | LM audio tokenizer: the LoRA of the language model and the projector of the latents | 285 MB |
| MERT-v2-FullSong-F32.gguf | MERT-v2 audio encoder | 2.53 GB |
| SheetSage2-F32.gguf | SheetSage2 transcriber head and its MERT LoRA | 229 MB |

The DiT GGUF embeds the language identification model of py3langid 0.3.0
(BSD), cut to the languages the DiT was trained with: it names the language
of the lyrics when the plan does not.

## Run

```bash
./server.sh       # Linux / macOS
server.cmd        # Windows
```

Open http://localhost:8087 in your browser. The WebUI handles everything:
write a caption and lyrics, generate, read the plan and the score the model
wrote, play and download tracks. The plan and the score come back into the
form: edit them and generate again to vary the performance of the same
composition. Open an MP3 or WAV to get it on a card, then Transcribe score
or Transcribe melody from the card menu: the score lands in the score
field, add your lyrics and a caption, and the model covers the song.
Compute VAE latents, with `--encoder`, encodes the audio of a card into
the latents of the audio decoder, to download as a `.vae` file. Every
track keeps its replay request, with the plan, the score, the music codes
and the two seeds: rendering it again with other steps or another mode
never runs the language model. Tick Src audio on a card that has its VAE
latents and drag a range on its waveform: the range opens the next song as
it sounds, with the music codes of the form, and the model goes on from
there with what the form asks (Source start and Source end in the advanced
section). Edit prompt puts the codes of a generated song in the form;
Tokenize audio (with `--tokenizer`) writes there those the language model
hears in the latents of a card, under the caption and the lyrics of the
form, replacing what the form held.

## Pipeline

```
caption + lyrics
      |
language model    plan (<think> YAML: bpm, caption, duration, keyscale,
(looped Qwen3.5)  language, timesignature), then an ABC score when asked
      |           for one, then the music codes, 25 per second
      |
DiT               two text encoders condition a bidirectional backbone,
(flow matching)   AB3 or Euler sampler, latents at 25 frames per second
      |
audio decoder     spectrum prediction and inverse STFT, 48 kHz stereo
```

The values a request gives (tempo, key, metre, length) are written into the
plan as the model writes it. Songs of a batch decode together through the
language model. The DiT renders in windows of 30.72 s that overlap by
10.24 s, or the whole song in one pass. A window renders as soon as its
music codes exist, while the language model writes the next ones: the
server streams every track as it renders, and the browser UI plays it and
draws its waveform meanwhile. Under `--low-vram` the same windows render
after the last music code.

For scripting without the server, `am-synth` runs the full pipeline from a
request file:

```bash
./build/am-synth \
    --lm models/ACE-Music-V1-Flash-lm-Q8_0.gguf \
    --dit models/ACE-Music-V1-Flash-dit-Q8_0.gguf \
    --decoder models/ACE-Music-V1-Flash-decoder-F32.gguf \
    --request request.json --out song.mp3
```

```json
{
  "caption": "An upbeat synth pop song with a driving bass line and bright female vocals",
  "lyrics": "[verse]\nNeon lights are calling out my name\n[chorus]\nWe run, we run into the night",
  "duration": 120
}
```

A batch numbers its outputs (`song00.mp3`, song then variation), and every
track gets its replay request next to it (`song.json`).

A continuation opens a song with a section of a source, as an audio prompt:
the request carries the music codes of the source (`source_tokens`) and the
section (`source_start`, `source_end`), and `--source` gives the latents of
the source (`--latent` of its run, or a `.vae`). The latents of the section
are kept as they are, the language model writes on from its codes, the first
window locks up to the 10.24 s before the end of the section, and the audio of
the source past the section fades into the new part, as the release forks a
song at a cut. The replay request of a continuation renders it again whole
from its codes, without its source.

`neural-codec` runs the VAE encoder and the audio decoder alone, audio to
latents and back:

```bash
./build/neural-codec --encoder models/ACE-Music-V1-Flash-encoder-BF16.gguf --encode -i song.mp3 -o song.vae
./build/neural-codec --decoder models/ACE-Music-V1-Flash-decoder-F32.gguf --decode -i song.vae -o song.wav
```

`am-tokenize` writes the music codes of a recording (CSV), through the VAE
encoder, or of its latents:

```bash
./build/am-tokenize --lm models/ACE-Music-V1-Flash-lm-Q8_0.gguf \
    --tokenizer models/ACE-Music-V1-Flash-tokenizer-F32.gguf \
    --encoder models/ACE-Music-V1-Flash-encoder-BF16.gguf --audio song.mp3 --out codes.csv
```

`.vae` is raw f32, 128 per frame at 25 Hz, the layout the server and the
WebUI exchange; `--q8` and `--q4` write it quantized per frame (`.nac8`,
26 kbit/s, and `.nac4`, 13.2 kbit/s), which the decode reads as well.

## Request

Every field is optional but the caption. Unset fields take the defaults
`GET /props` publishes.

| Field | Default | Meaning |
|-------|---------|---------|
| `caption` | | Description of the song |
| `lyrics` | `""` | Lyrics with `[section]` tags, empty for an instrumental |
| `abc` | `false` | Have the model write an ABC score before the music |
| `plan` | `""` | A plan given instead of the one the model would write |
| `score` | `""` | An ABC score given instead: a cover |
| `bpm` | `-1` | Tempo the plan has to follow, -1 lets the model choose |
| `keyscale`, `timesignature` | `""` | Key and metre the plan has to follow, empty lets the model choose |
| `duration` | `-1` | Length in seconds, 600 at most, -1 lets the plan choose |
| `lm_seed`, `seed` | `-1` | Token draw seed and flow noise seed, -1 is random |
| `lm_batch_size` | `1` | Songs drawn from the prompt, seeds `lm_seed + i` |
| `synth_batch_size` | `1` | Renderings of each song, seeds `seed + j` |
| `sampler` | `ab3` | `ab3` (15 steps) or `euler` (16 steps) |
| `steps` | `-1` | Flow matching steps, -1 is the default of the sampler |
| `streaming` | `true` | Render in windows, `false` renders the whole song in one pass |
| `redo` | `16` | Frames a window generates again from the previous one: 12, 16 or 32 |
| `plan_sampling`, `abc_sampling`, `music_sampling` | release recipes | `temperature`, `top_k`, `top_p`, `repetition_penalty`, `penalty_window` |
| `music_tokens` | `""` | Music codes (CSV): no language model run, the DiT reads the plan, or without one the caption, lyrics and metas |
| `source_tokens` | `""` | Continuation: the music codes (CSV) of a source, its latents sent beside the request |
| `source_start`, `source_end` | `0`, `-1` | Continuation: the section of the source in seconds that opens the song, rounded down to even frames, -1 its end |
| `output_format` | `mp3` | `mp3`, `wav16`, `wav24`, `wav32` |
| `mp3_bitrate` | `128` | MP3 bitrate in kbps |

## Server options

```
Usage: am-server --lm <gguf> --dit <gguf> --decoder <gguf> [options]

Required:
  --lm <gguf>            Language model GGUF
  --dit <gguf>           DiT GGUF
  --decoder <gguf>       Audio decoder GGUF

Optional:
  --device <name>        Compute device: CUDA0, Vulkan0, MTL0, CPU...
                         (default: best available)
  --transcriber <gguf>   SheetSage2 GGUF, MERT beside it, enables /transcribe
  --encoder <gguf>       VAE encoder GGUF, enables audio to latents on /vae
  --tokenizer <gguf>     LM audio tokenizer GGUF, enables /tokenize
  --host <addr>          Listen address (default: 0.0.0.0)
  --port <N>             Listen port (default: 8087)
  --max-batch <N>        Song batch limit (default: 1)
  --low-vram             Keep one model in VRAM at a time: a song renders after
                         its last music code (default: every model stays resident)
  --vae-chunk <N>        Latent frames per tile of the audio decoder
                         (default: -1, those of the model)
  --vae-overlap <N>      Latent frames two tiles share
                         (default: -1, those of the model)

Debug:
  --no-fa                Disable flash attention
  --clamp-fp16           Clamp what the attention reads in F16
  --dump <dir>           Dump intermediate tensors
```

| Endpoint | Purpose |
|----------|---------|
| `GET /` | The WebUI |
| `GET /health` | Liveness |
| `GET /props` | Model paths, rates, batch limit and the request defaults |
| `GET /logs` | Server log as an SSE stream |
| `POST /synth` | Submit a request (JSON, or multipart `request` with the `src_latents` of a continuation), returns a job id |
| `POST /transcribe` | Submit a recording (multipart `audio`, optional `melody_only`), returns a job id |
| `POST /tokenize` | Submit latents (multipart `src_latents`, optional `caption` and `lyrics`), the result is their music codes |
| `POST /vae` | Multipart `audio` (with `--encoder`): its latents are the result; or `src_latents` (raw f32, 128 per frame, optional `request` for the output format): track 0 is the audio |
| `GET /job?id=N` | Job status and, per track, the length in seconds its plan announces, `&result=1` fetches the result |
| `GET /job?id=N&stream=T` | The audio of track T in the output format, as it renders, then the whole file |
| `POST /job?id=N&cancel=1` | Cancel a job |

A `/synth` result is `multipart/mixed`: per track its replay request (JSON)
and its latents (raw f32, 128 per frame). The audio of a job is the stream
of its tracks, never part of its result.

## License

The code of this repository is MIT (`LICENSE`). The files adapted from the
ACE Music v1 Flash code say so in their header and keep its Apache-2.0
license (`src/ACE-Music-V1-Flash.LICENSE`). `src/audio-encoder.h` follows
`ace_spec_encoder_v2.py` of romananderson/ACE-Music-V1-Flash-utils and keeps
its Apache-2.0 license. The model weights are not part of this repository
and come with their own license, see above; the VAE encoder weights are
Apache-2.0, those of the audio tokenizer under the ACE Music v1 Flash
Community License.

## Acknowledgements

Independent C++ implementation based on
[ACE Music V1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) by
ACE Music, whose code is Apache-2.0 (see `src/ACE-Music-V1-Flash.LICENSE`).
All model weights are theirs, this is just a native backend.
The VAE encoder is AceSpecEncoderV2 of
[romananderson/ACE-Music-V1-Flash-utils](https://huggingface.co/romananderson/ACE-Music-V1-Flash-utils).
The audio tokenizer is the LM Audio Tokenizer of
[HoppouAI](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer).
The transcriber is [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) on
[MERT-v2](https://huggingface.co/m-a-p/MERT-v2-FullSong) by MAP. The language
identification model is [py3langid](https://github.com/adbar/py3langid)
(langid.py by Marco Lui).
Structural template: [yue2.cpp](https://github.com/ServeurpersoCom/yue2.cpp),
[minimaxmusic.cpp](https://github.com/ServeurpersoCom/minimaxmusic.cpp)
and [acestep.cpp](https://github.com/ServeurpersoCom/acestep.cpp).

```bibtex
@misc{acemusic2026flash,
	title={ACE Music v1 Flash: Loop Is All You Need for SOTA Music Generation},
	author={Junmin Gong, Yulin Song, Wenxiao Zhao, Sen Wang, Shengyuan Xu, Jing Guo, Ruibin Yuan, Junyan Jiang},
	howpublished={\url{https://github.com/ACE-Music/ACE-Music-V1-Flash}},
	year={2026},
	note={GitHub repository}
}
```
