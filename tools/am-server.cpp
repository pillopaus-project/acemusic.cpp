// am-server.cpp: HTTP server (async job queue + embedded webui)
//
// The compute endpoint creates a job and returns its ID immediately. A single
// worker thread owns the resident models and runs jobs in FIFO order. The
// client follows the audio of every track as it renders, polls the job and
// fetches its result, the replay request of every track: the replay carries
// the plan, the score, the music codes and the resolved seeds, so
// re-rendering never pays the autoregression again.
//
// The binary orchestrates only: generation, cancellation and encoding all
// live in src/.

#include "audio-io.h"
#include "backend.h"
#include "httplib.h"
#include "index.html.gz.hpp"
#include "pipeline.h"
#include "version.h"
#include "yyjson.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#    include <fcntl.h>
#    include <io.h>
#    ifndef STDERR_FILENO
#        define STDERR_FILENO 2
#    endif
#else
#    include <unistd.h>
#endif

// Portable fd wrappers as functions: a write() macro would also rewrite
// method calls such as sink.write() in httplib.
#ifdef _WIN32
static int fd_pipe(int fd[2]) {
    return _pipe(fd, 4096, _O_BINARY);
}

static int fd_dup(int fd) {
    return _dup(fd);
}

static int fd_dup2(int src, int dst) {
    return _dup2(src, dst);
}

static int fd_read(int fd, void * buf, size_t n) {
    return _read(fd, buf, (unsigned) n);
}

static int fd_write(int fd, const void * buf, size_t n) {
    return _write(fd, buf, (unsigned) n);
}

static void fd_close(int fd) {
    _close(fd);
}
#else
static int fd_pipe(int fd[2]) {
    return pipe(fd);
}

static int fd_dup(int fd) {
    return dup(fd);
}

static int fd_dup2(int src, int dst) {
    return dup2(src, dst);
}

static int fd_read(int fd, void * buf, size_t n) {
    return (int) read(fd, buf, n);
}

static int fd_write(int fd, const void * buf, size_t n) {
    return (int) write(fd, buf, n);
}

static void fd_close(int fd) {
    close(fd);
}
#endif

static httplib::Server * g_svr = nullptr;

// Build a multipart/mixed body with, per rendered track, its JSON replay
// request part and its latent part (raw f32 [T, 128] time major). The
// boundary is fixed; the client splits on it and types parts by their
// header.
static const char * MULTIPART_BOUNDARY = "acemusic-batch-boundary";

static std::string multipart_build_tracks(const std::vector<std::string> &        request_parts,
                                          const std::vector<std::vector<float>> & latents) {
    // One set of literal fragments sizes the body exactly and builds it:
    // latent parts weigh MB, growing the string through repeated appends
    // would reallocate and copy them
    const char * dash      = "--";
    const char * json_head = "\r\nContent-Type: application/json\r\n\r\n";
    const char * latent_head =
        "\r\nContent-Type: application/octet-stream\r\n"
        "Content-Disposition: form-data; name=\"latent\"\r\n\r\n";
    const char * crlf      = "\r\n";
    const char * close_end = "--\r\n";

    const size_t boundary_len = strlen(MULTIPART_BOUNDARY);
    const size_t per_track =
        2 * strlen(dash) + 2 * boundary_len + strlen(json_head) + 2 * strlen(crlf) + strlen(latent_head);
    size_t total = strlen(dash) + boundary_len + strlen(close_end);
    for (size_t i = 0; i < request_parts.size(); i++) {
        total += per_track + request_parts[i].size() + latents[i].size() * sizeof(float);
    }

    std::string body;
    body.reserve(total);
    for (size_t i = 0; i < request_parts.size(); i++) {
        body += dash;
        body += MULTIPART_BOUNDARY;
        body += json_head;
        body += request_parts[i];
        body += crlf;
        body += dash;
        body += MULTIPART_BOUNDARY;
        body += latent_head;
        body.append(reinterpret_cast<const char *>(latents[i].data()), latents[i].size() * sizeof(float));
        body += crlf;
    }
    body += dash;
    body += MULTIPART_BOUNDARY;
    body += close_end;
    return body;
}

static const std::string MULTIPART_MIME = std::string("multipart/mixed; boundary=") + MULTIPART_BOUNDARY;

// job system: the compute endpoint creates a job and returns its ID
// immediately. the worker thread processes jobs in FIFO order, stores
// the result. the client polls GET /job?id=N until done, then fetches
// the result with GET /job?id=N&result=1. the audio of a job is never in
// its result: it is the stream of its tracks, GET /job?id=N&stream=T.
// cancel: POST /job?id=N&cancel=1 sets the per-job flag.
// The audio of a track, encoded in the output format of the request while
// the track renders: the worker encodes the samples, a reader follows the
// bytes.
struct JobTrack {
    AudioStream encoder;      // owned by the worker
    double      seconds = 0;  // the length its plan announces, 0: not rendering yet
    std::string bytes;        // the file so far
};

enum class JobStatus : int {
    RUNNING   = 0,
    DONE      = 1,
    FAILED    = 2,
    CANCELLED = 3,
};

struct Job {
    std::string            id;
    std::atomic<JobStatus> status{ JobStatus::RUNNING };
    std::string            result_body;
    std::string            result_mime;
    std::atomic<bool>      cancel{ false };

    // the audio of every track, song-major. guarded by mtx_audio: a reader
    // waits on cv_audio for the bytes after those it has until audio_done.
    std::mutex              mtx_audio;
    std::condition_variable cv_audio;
    std::vector<JobTrack>   tracks;
    std::string             audio_mime;
    bool                    audio_done = false;  // every file is whole

    // memory ordering contract: result_body and result_mime are written
    // before status is stored (seq_cst). the client loads status (seq_cst)
    // and only reads result fields after seeing done/failed. this guarantees
    // visibility without an explicit mutex on the result fields.
};

static std::mutex                                            mtx_jobs;
static std::unordered_map<std::string, std::shared_ptr<Job>> g_jobs;
static std::deque<std::string>                               g_job_order;
static const int                                             MAX_JOBS = 32;

// Job currently on the GPU: shutdown cancels it and returns within one
// pipeline cancel poll.
static std::mutex           mtx_active;
static std::shared_ptr<Job> g_active_job;

static void active_job_set(std::shared_ptr<Job> job) {
    std::lock_guard<std::mutex> lock(mtx_active);
    g_active_job = std::move(job);
}

static void active_job_cancel() {
    std::lock_guard<std::mutex> lock(mtx_active);
    if (g_active_job && g_active_job->status.load() == JobStatus::RUNNING) {
        fprintf(stderr, "[Server] Cancelling active job %s\n", g_active_job->id.c_str());
        g_active_job->cancel.store(true);
    }
}

// cancel callback the pipeline polls, reads the per-job atomic flag
static bool server_cancel_job(void * data) {
    auto * flag = (const std::atomic<bool> *) data;
    return flag && flag->load(std::memory_order_relaxed);
}

// generate a random hex ID (64 bits of entropy, non-predictable)
static std::string job_make_id() {
    static std::mt19937_64      rng(std::random_device{}());
    static std::mutex           mtx_rng;
    std::lock_guard<std::mutex> lock(mtx_rng);
    char                        buf[17];
    snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) rng());
    return buf;
}

static std::shared_ptr<Job> job_create() {
    std::lock_guard<std::mutex> lock(mtx_jobs);
    auto                        job = std::make_shared<Job>();
    job->id                         = job_make_id();
    g_jobs[job->id]                 = job;
    g_job_order.push_back(job->id);

    // evict oldest completed jobs to stay under MAX_JOBS.
    // running jobs are never evicted.
    while ((int) g_job_order.size() > MAX_JOBS) {
        bool evicted = false;
        for (auto it = g_job_order.begin(); it != g_job_order.end(); ++it) {
            auto jit = g_jobs.find(*it);
            if (jit == g_jobs.end() || jit->second->status.load() != JobStatus::RUNNING) {
                if (jit != g_jobs.end()) {
                    g_jobs.erase(jit);
                }
                g_job_order.erase(it);
                evicted = true;
                break;
            }
        }
        if (!evicted) {
            break;
        }
    }
    return job;
}

static std::shared_ptr<Job> job_find(const std::string & id) {
    std::lock_guard<std::mutex> lock(mtx_jobs);
    auto                        it = g_jobs.find(id);
    return it != g_jobs.end() ? it->second : nullptr;
}

static const char * job_status_str(JobStatus s) {
    switch (s) {
        case JobStatus::RUNNING:
            return "running";
        case JobStatus::DONE:
            return "done";
        case JobStatus::FAILED:
            return "failed";
        case JobStatus::CANCELLED:
            return "cancelled";
    }
    return "running";
}

// log capture: intercept stderr via pipe, forward to terminal + ring buffer.
// SSE clients connect to /logs and receive lines in real time.
#define LOG_RING_BITS 9
#define LOG_RING_SIZE (1 << LOG_RING_BITS)
#define LOG_RING_MASK (LOG_RING_SIZE - 1)

static std::mutex              mtx_log;
static std::condition_variable cv_log;
static std::string             log_ring[LOG_RING_SIZE];
static uint64_t                log_seq = 0;

static int         g_real_stderr_fd = -1;
static int         g_pipe_read_fd   = -1;
static std::thread g_log_reader;

// reader thread: drain pipe, forward to real stderr, push lines to ring.
// exits when the write end of the pipe is closed (fd_dup2 restores real stderr).
static void log_reader_main() {
    char        buf[4096];
    std::string partial;
    for (;;) {
        int n = fd_read(g_pipe_read_fd, buf, sizeof(buf));
        if (n <= 0) {
            break;
        }
        fd_write(g_real_stderr_fd, buf, (size_t) n);
        partial.append(buf, (size_t) n);
        size_t pos;
        while ((pos = partial.find('\n')) != std::string::npos) {
            std::lock_guard<std::mutex> lock(mtx_log);
            log_ring[log_seq & LOG_RING_MASK] = partial.substr(0, pos);
            log_seq++;
            cv_log.notify_all();
            partial.erase(0, pos + 1);
        }
    }
    if (!partial.empty()) {
        std::lock_guard<std::mutex> lock(mtx_log);
        log_ring[log_seq & LOG_RING_MASK] = std::move(partial);
        log_seq++;
        cv_log.notify_all();
    }
    fd_close(g_pipe_read_fd);
}

// Restore stderr and drain the reader before the pipe dies with the process.
// Idempotent: the destructor and the exit hook both land here, either order.
static void log_capture_stop() {
    if (g_real_stderr_fd < 0) {
        return;
    }
    fflush(stderr);
    // the restore drops the last write end, so the reader reads EOF and returns
    fd_dup2(g_real_stderr_fd, STDERR_FILENO);
    cv_log.notify_all();
    if (g_log_reader.joinable()) {
        g_log_reader.join();
    }
    fd_close(g_real_stderr_fd);
    g_real_stderr_fd = -1;
}

static void setup_log_capture() {
    g_real_stderr_fd = fd_dup(STDERR_FILENO);
    int pipefd[2];
    if (fd_pipe(pipefd) != 0) {
        fd_close(g_real_stderr_fd);
        g_real_stderr_fd = -1;
        return;
    }
    g_pipe_read_fd = pipefd[0];
    fd_dup2(pipefd[1], STDERR_FILENO);
    fd_close(pipefd[1]);
    // A loader aborts the process with exit() on a fatal error, which skips
    // every destructor: the hook still drains the pipe, so the message that
    // explains the failure reaches the terminal.
    atexit(log_capture_stop);
    g_log_reader = std::thread(log_reader_main);
}

// RAII: captures stderr on construction, restores and drains on destruction.
struct LogCapture {
    LogCapture() { setup_log_capture(); }

    ~LogCapture() { log_capture_stop(); }
};

// GET /logs: SSE stream of stderr lines.
// sends backlog (up to LOG_RING_SIZE) then streams new lines in real time.
static void handle_logs(const httplib::Request &, httplib::Response & res) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    res.set_chunked_content_provider(
        "text/event-stream", [cursor = uint64_t(0), init = false](size_t, httplib::DataSink & sink) mutable -> bool {
            std::unique_lock<std::mutex> lock(mtx_log);
            if (!init) {
                uint64_t avail = log_seq < LOG_RING_SIZE ? log_seq : (uint64_t) LOG_RING_SIZE;
                cursor         = log_seq - avail;
                while (cursor < log_seq) {
                    std::string ev = "data: " + log_ring[cursor & LOG_RING_MASK] + "\n\n";
                    cursor++;
                    lock.unlock();
                    if (!sink.write(ev.c_str(), ev.size())) {
                        return false;
                    }
                    lock.lock();
                }
                init = true;
            }
            cv_log.wait_for(lock, std::chrono::seconds(2));
            while (cursor < log_seq) {
                std::string ev = "data: " + log_ring[cursor & LOG_RING_MASK] + "\n\n";
                cursor++;
                lock.unlock();
                if (!sink.write(ev.c_str(), ev.size())) {
                    return false;
                }
                lock.lock();
            }
            return true;
        });
}

// work queue: one worker owns the models, jobs run in FIFO order
static std::deque<std::function<void()>> g_work_queue;
static std::mutex                        mtx_work;
static std::condition_variable           cv_work;
static bool                              g_work_stop = false;

static void work_push(std::function<void()> fn) {
    {
        std::lock_guard<std::mutex> lock(mtx_work);
        g_work_queue.push_back(std::move(fn));
    }
    cv_work.notify_one();
}

static void worker_main() {
    for (;;) {
        std::function<void()> job;
        {
            std::unique_lock<std::mutex> lock(mtx_work);
            cv_work.wait(lock, [] { return g_work_stop || !g_work_queue.empty(); });
            if (g_work_stop && g_work_queue.empty()) {
                return;
            }
            job = std::move(g_work_queue.front());
            g_work_queue.pop_front();
        }
        job();
    }
}

// Channels of a latent frame, the framing of an uploaded .vae file
static const int VAE_LATENT_CHANNELS = 128;

static AcePipeline g_pipeline;
static bool        g_low_vram = false;
static std::string g_lm_path;
static std::string g_dit_path;
static std::string g_decoder_path;
static std::string g_transcriber_path;
static std::string g_encoder_path;
static std::string g_tokenizer_path;

static void on_signal(int) {
    active_job_cancel();
    if (g_svr) {
        g_svr->stop();
    }
}

static std::string json_string(const char * key, const std::string & value) {
    yyjson_mut_doc * doc  = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_strncpy(doc, root, key, value.c_str(), value.size());
    char *      json = yyjson_mut_write(doc, 0, NULL);
    std::string out  = json ? json : "{}";
    if (json) {
        free(json);
    }
    yyjson_mut_doc_free(doc);
    return out;
}

static void handle_props(const httplib::Request &, httplib::Response & res) {
    AceRequest d;
    request_init(&d);

    yyjson_mut_doc * doc  = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_str(doc, root, "version", AM_VERSION);
    yyjson_mut_obj_add_strncpy(doc, root, "lm", g_lm_path.c_str(), g_lm_path.size());
    yyjson_mut_obj_add_strncpy(doc, root, "dit", g_dit_path.c_str(), g_dit_path.size());
    yyjson_mut_obj_add_strncpy(doc, root, "decoder", g_decoder_path.c_str(), g_decoder_path.size());
    yyjson_mut_obj_add_bool(doc, root, "transcriber", !g_transcriber_path.empty());
    yyjson_mut_obj_add_bool(doc, root, "encoder", !g_encoder_path.empty());
    yyjson_mut_obj_add_bool(doc, root, "tokenizer", !g_tokenizer_path.empty());
    yyjson_mut_obj_add_int(doc, root, "sample_rate", AUDIO_DECODER_SAMPLE_RATE);
    yyjson_mut_obj_add_int(doc, root, "frame_rate", LM_CODE_RATE);
    yyjson_mut_obj_add_int(doc, root, "context", LM_CONTEXT);
    yyjson_mut_obj_add_int(doc, root, "max_batch", g_pipeline.params.max_batch);

    // The defaults are the request schema itself, serialized by the request
    // writer and grafted here: one source of truth, one float formatting
    std::string  def_json = request_to_json(&d, false);
    yyjson_doc * def_doc  = yyjson_read(def_json.c_str(), def_json.size(), 0);
    if (def_doc) {
        yyjson_mut_obj_add_val(doc, root, "defaults", yyjson_val_mut_copy(doc, yyjson_doc_get_root(def_doc)));
        yyjson_doc_free(def_doc);
    }

    char * json = yyjson_mut_write(doc, 0, NULL);
    res.set_content(json ? json : "{}", "application/json");
    if (json) {
        free(json);
    }
    yyjson_mut_doc_free(doc);
}

// Validates what the pipeline would refuse: a bad request gets its 400
// before reaching the worker.
static bool validate(const std::string & json, httplib::Response & res, AceRequest * r) {
    if (!request_parse_json(r, json.c_str())) {
        res.status = 400;
        res.set_content(json_string("error", "invalid JSON"), "application/json");
        return false;
    }
    bool      is_mp3  = false;
    WavFormat wav_fmt = WAV_S16;
    if (!audio_parse_format(r->output_format.c_str(), is_mp3, wav_fmt)) {
        res.status = 400;
        res.set_content(json_string("error", "unknown output format " + r->output_format), "application/json");
        return false;
    }
    if (r->synth_batch_size > 9) {
        res.status = 400;
        res.set_content(json_string("error", "synth_batch_size must be between 1 and 9"), "application/json");
        return false;
    }
    std::string user;
    if (r->music_tokens.empty() && !lm_user_prompt(r->caption, r->lyrics, &user)) {
        res.status = 400;
        res.set_content(json_string("error", "caption is empty"), "application/json");
        return false;
    }
    DiTSampler sampler;
    int        steps;
    if (!pipeline_validate(&g_pipeline, *r, &sampler, &steps)) {
        res.status = 400;
        res.set_content(json_string("error", "request outside what the pipeline renders, the log names the field"),
                        "application/json");
        return false;
    }
    request_resolve_seed(r);
    return true;
}

// Transcribe worker: the uploaded recording becomes an ABC score, the chord
// symbols dropped when only the melody is wanted.
static void run_transcribe(std::shared_ptr<Job> job, std::vector<float> audio, bool melody_only) {
    active_job_set(job);
    fprintf(stderr, "[Server] Transcribe job %s: %.1f s of audio, %s\n", job->id.c_str(),
            (double) audio.size() / MERT_SAMPLE_RATE, melody_only ? "melody only" : "full score");
    std::string abc, error;
    bool        ok = pipeline_transcribe(&g_pipeline, audio.data(), (int) audio.size(), melody_only, &abc, &error);
    active_job_set(nullptr);
    if (!ok) {
        fprintf(stderr, "[Server] Transcribe job %s failed: %s\n", job->id.c_str(), error.c_str());
        job->status.store(job->cancel.load() ? JobStatus::CANCELLED : JobStatus::FAILED);
        return;
    }
    job->result_body = json_string("abc", abc);
    job->result_mime = "application/json";
    job->status.store(JobStatus::DONE);
}

// Open the audio of n tracks in the output format of the request
static bool job_open_audio(Job * job, const AceRequest & request, int n) {
    bool      is_mp3  = false;
    WavFormat wav_fmt = WAV_S16;
    audio_parse_format(request.output_format.c_str(), is_mp3, wav_fmt);
    job->audio_mime = is_mp3 ? "audio/mpeg" : "audio/wav";
    job->tracks     = std::vector<JobTrack>((size_t) n);
    for (JobTrack & track : job->tracks) {
        if (!audio_stream_open(&track.encoder, is_mp3, wav_fmt, AUDIO_DECODER_SAMPLE_RATE, request.mp3_bitrate)) {
            return false;
        }
    }
    return true;
}

// Sink of the pipeline: a track starts to render
static void job_begin_audio(void * data, int track, double seconds) {
    Job *                       job = (Job *) data;
    std::lock_guard<std::mutex> lock(job->mtx_audio);
    job->tracks[(size_t) track].seconds = seconds;
}

// Sink of the pipeline: the samples of a track that became final
static void job_feed_audio(void * data, int track, const float * left, const float * right, size_t n) {
    Job *       job = (Job *) data;
    JobTrack &  t   = job->tracks[(size_t) track];
    std::string bytes;
    audio_stream_feed(&t.encoder, left, right, n, &bytes);
    std::lock_guard<std::mutex> lock(job->mtx_audio);
    t.bytes += bytes;
    job->cv_audio.notify_all();
}

// Finish every file and release the readers
static void job_close_audio(Job * job) {
    std::lock_guard<std::mutex> lock(job->mtx_audio);
    for (JobTrack & track : job->tracks) {
        audio_stream_close(&track.encoder, &track.bytes);
    }
    job->audio_done = true;
    job->cv_audio.notify_all();
}

// GET /job?id=N: the status of a job and, per track, the length its plan
// announces once the track renders
static std::string job_status_json(Job * job) {
    yyjson_mut_doc * doc  = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_str(doc, root, "status", job_status_str(job->status.load()));
    yyjson_mut_val * seconds = yyjson_mut_obj_add_arr(doc, root, "seconds");
    {
        std::lock_guard<std::mutex> lock(job->mtx_audio);
        for (const JobTrack & track : job->tracks) {
            yyjson_mut_arr_add_real(doc, seconds, track.seconds);
        }
    }
    char *      json = yyjson_mut_write(doc, 0, NULL);
    std::string out  = json ? json : "{}";
    if (json) {
        free(json);
    }
    yyjson_mut_doc_free(doc);
    return out;
}

// GET /job?id=N&stream=T: the audio of a track as it renders, then the end
// of the file when the generation ends
static void handle_stream(std::shared_ptr<Job> job, size_t track, httplib::Response & res) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    res.set_chunked_content_provider(
        job->audio_mime, [job, track, cursor = size_t(0)](size_t, httplib::DataSink & sink) mutable -> bool {
            std::unique_lock<std::mutex> lock(job->mtx_audio);
            const std::string &          bytes = job->tracks[track].bytes;
            if (cursor == bytes.size() && !job->audio_done) {
                job->cv_audio.wait_for(lock, std::chrono::seconds(2));
            }
            std::string chunk = bytes.substr(cursor);
            bool        done  = job->audio_done;
            lock.unlock();
            cursor += chunk.size();
            if (!chunk.empty() && !sink.write(chunk.data(), chunk.size())) {
                return false;
            }
            if (done) {
                sink.done();
            }
            return true;
        });
}

// Tokenize worker: uploaded latents become their music codes, read under the caption and
// the lyrics, the result {"codes": CSV}
static void run_tokenize(std::shared_ptr<Job> job,
                         std::vector<float>   latents,
                         std::string          caption,
                         std::string          lyrics) {
    active_job_set(job);
    const int T = (int) (latents.size() / VAE_LATENT_CHANNELS);
    fprintf(stderr, "[Server] Tokenize job %s: %d latent frames\n", job->id.c_str(), T);
    std::vector<int> codes;
    bool             ok = pipeline_tokenize(&g_pipeline, latents.data(), T, caption, lyrics, &codes);
    active_job_set(nullptr);
    if (!ok) {
        job->status.store(job->cancel.load() ? JobStatus::CANCELLED : JobStatus::FAILED);
        return;
    }
    job->result_body = json_string("codes", pipeline_format_tokens(codes));
    job->result_mime = "application/json";
    job->status.store(JobStatus::DONE);
}

// Encode worker: the uploaded recording becomes its latents, raw f32
// [T, 128] time major, the .vae layout
static void run_vae_encode(std::shared_ptr<Job> job, std::vector<float> planar, int T, int sr) {
    active_job_set(job);
    fprintf(stderr, "[Server] VAE encode job %s: %.1f s of audio\n", job->id.c_str(), (double) T / sr);
    std::vector<float> latents;
    int                T_lat = 0;
    bool               ok =
        pipeline_encode(&g_pipeline, planar.data(), T, sr, &latents, &T_lat, server_cancel_job, (void *) &job->cancel);
    active_job_set(nullptr);
    if (!ok) {
        job->status.store(job->cancel.load() ? JobStatus::CANCELLED : JobStatus::FAILED);
        return;
    }
    job->result_body.assign(reinterpret_cast<const char *>(latents.data()), latents.size() * sizeof(float));
    job->result_mime = "application/octet-stream";
    job->status.store(JobStatus::DONE);
}

// Decode worker: uploaded latents become audio in the output format of the
// request
static void run_vae_decode(std::shared_ptr<Job> job, AceRequest request, std::vector<float> latents, int T_lat) {
    active_job_set(job);
    fprintf(stderr, "[Server] VAE decode job %s: %d latent frames\n", job->id.c_str(), T_lat);
    std::vector<float> audio;
    int                T_audio = 0;
    bool               ok      = pipeline_decode(&g_pipeline, latents.data(), T_lat, &audio, &T_audio);
    if (ok) {
        job_feed_audio(job.get(), 0, audio.data(), audio.data() + T_audio, (size_t) T_audio);
    }
    job_close_audio(job.get());
    active_job_set(nullptr);
    if (!ok) {
        job->status.store(job->cancel.load() ? JobStatus::CANCELLED : JobStatus::FAILED);
        return;
    }
    job->status.store(JobStatus::DONE);
}

// A continuation carries the latent of its source, empty otherwise
static void run_job(std::shared_ptr<Job> job, AceRequest request, std::vector<float> source_latent) {
    active_job_set(job);
    fprintf(stderr, "[Server] Job %s: %s\n", job->id.c_str(), request_to_json(&request).c_str());

    std::vector<AceSong> songs;
    AceSink              sink   = { job_begin_audio, job_feed_audio, job.get() };
    AceSource            source = { source_latent.data(), (int) (source_latent.size() / VAE_LATENT_CHANNELS) };
    bool ok = pipeline_generate(&g_pipeline, request, &songs, &sink, server_cancel_job, (void *) &job->cancel,
                                source_latent.empty() ? nullptr : &source);
    job_close_audio(job.get());
    active_job_set(nullptr);
    if (!ok) {
        job->status.store(job->cancel.load() ? JobStatus::CANCELLED : JobStatus::FAILED);
        return;
    }

    // One part pair per track, song-major. The replay request of a track
    // carries its plan, its score, its music codes and the seeds it consumed,
    // so a resubmit reproduces it without the autoregression.
    const int                       M = request.synth_batch_size;
    std::vector<std::string>        request_parts;
    std::vector<std::vector<float>> latents;
    for (AceSong & song : songs) {
        AceRequest replay = request_replay(request, song.plan, song.score, pipeline_format_tokens(song.codes),
                                           song.track / M, song.track % M);
        request_parts.push_back(request_to_json(&replay));
        latents.push_back(std::move(song.latents));
    }

    job->result_body = multipart_build_tracks(request_parts, latents);
    job->result_mime = MULTIPART_MIME;
    job->status.store(JobStatus::DONE);
}

static void print_usage(const char * prog) {
    fprintf(stderr, "acemusic.cpp %s\n", AM_VERSION);
    fprintf(stderr, "Runs ACE Music v1 Flash, a model by ACE Music: https://acemusic.ai\n\n");
    fprintf(stderr,
            "Usage: %s --lm <gguf> --dit <gguf> --decoder <gguf> [options]\n"
            "\n"
            "Required:\n"
            "  --lm <gguf>            Language model GGUF\n"
            "  --dit <gguf>           DiT GGUF\n"
            "  --decoder <gguf>       Audio decoder GGUF\n"
            "\n"
            "Optional:\n"
            "  --device <name>        Compute device: CUDA0, Vulkan0, MTL0, CPU...\n"
            "                         (default: best available)\n"
            "  --transcriber <gguf>   SheetSage2 GGUF, MERT beside it, enables /transcribe\n"
            "  --encoder <gguf>       VAE encoder GGUF, enables audio to latents on /vae\n"
            "  --tokenizer <gguf>     LM audio tokenizer GGUF, enables /tokenize\n"
            "  --host <addr>          Listen address (default: 0.0.0.0)\n"
            "  --port <N>             Listen port (default: 8087)\n"
            "  --max-batch <N>        Song batch limit (default: 1)\n"
            "  --low-vram             Keep one model in VRAM at a time: a song renders after\n"
            "                         its last music code (default: every model stays resident)\n"
            "  --vae-chunk <N>        Latent frames per tile of the audio decoder\n"
            "                         (default: -1, those of the model)\n"
            "  --vae-overlap <N>      Latent frames two tiles share\n"
            "                         (default: -1, those of the model)\n"
            "\n"
            "Debug:\n"
            "  --no-fa                Disable flash attention\n"
            "  --clamp-fp16           Clamp what the attention reads in F16\n"
            "  --dump <dir>           Dump intermediate tensors\n",
            prog);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    const char *      host   = "0.0.0.0";
    const char *      device = nullptr;
    int               port   = 8087;
    AcePipelineParams params;

    for (int i = 1; i < argc; i++) {
        bool last = i + 1 >= argc;
        if (!strcmp(argv[i], "--lm") && !last) {
            g_lm_path = argv[++i];
        } else if (!strcmp(argv[i], "--dit") && !last) {
            g_dit_path = argv[++i];
        } else if (!strcmp(argv[i], "--decoder") && !last) {
            g_decoder_path = argv[++i];
        } else if (!strcmp(argv[i], "--device") && !last) {
            device = argv[++i];
        } else if (!strcmp(argv[i], "--transcriber") && !last) {
            g_transcriber_path = argv[++i];
        } else if (!strcmp(argv[i], "--encoder") && !last) {
            g_encoder_path = argv[++i];
        } else if (!strcmp(argv[i], "--tokenizer") && !last) {
            g_tokenizer_path = argv[++i];
        } else if (!strcmp(argv[i], "--host") && !last) {
            host = argv[++i];
        } else if (!strcmp(argv[i], "--port") && !last) {
            port = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--low-vram")) {
            g_low_vram = true;
        } else if (!strcmp(argv[i], "--max-batch") && !last) {
            params.max_batch = atoi(argv[++i]);
            if (params.max_batch < 1) {
                params.max_batch = 1;
            }
        } else if (!strcmp(argv[i], "--vae-chunk") && !last) {
            params.vae_chunk = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--vae-overlap") && !last) {
            params.vae_overlap = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--no-fa")) {
            params.no_fa = true;
        } else if (!strcmp(argv[i], "--clamp-fp16")) {
            params.clamp_fp16 = true;
        } else if (!strcmp(argv[i], "--dump") && !last) {
            params.dump_dir = argv[++i];
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (g_lm_path.empty() || g_dit_path.empty() || g_decoder_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }
    if (device && !backend_set_device(device)) {
        print_usage(argv[0]);
        return 1;
    }

    LogCapture log_capture;

    // Model loads go through the store: NEVER by default (everything
    // accumulates), STRICT with --low-vram (the language model and the audio
    // models never resident together)
    g_pipeline.store            = store_create(g_low_vram ? EVICT_STRICT : EVICT_NEVER);
    g_pipeline.transcriber_path = g_transcriber_path;
    g_pipeline.encoder_path     = g_encoder_path;
    g_pipeline.tokenizer_path   = g_tokenizer_path;
    if (!pipeline_configure(&g_pipeline, g_lm_path.c_str(), g_dit_path.c_str(), g_decoder_path.c_str(), params)) {
        store_free(g_pipeline.store);
        return 1;
    }

    std::thread worker(worker_main);

    httplib::Server svr;
    g_svr = &svr;

    // SO_REUSEADDR rebinds a port still in TIME_WAIT after a restart.
    // Without SO_REUSEPORT a second instance on the same port gets EADDRINUSE.
    svr.set_socket_options([](socket_t sock) {
        int one = 1;
#ifdef _WIN32
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, (const char *) &one, sizeof(one));
#else
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#endif
    });

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    svr.Get("/health", [](const httplib::Request &, httplib::Response & res) {
        res.set_content(json_string("status", "ok"), "application/json");
    });

    svr.Get("/props", handle_props);

    svr.Get("/logs", handle_logs);

    // POST /synth: the request as the body (JSON), or multipart/form-data with
    // a "request" part and, for a continuation, a "src_latents" part (raw f32
    // [T, 128] time major), the latent of the source.
    svr.Post("/synth", [](const httplib::Request & req, httplib::Response & res) {
        AceRequest         request;
        std::vector<float> source;
        const bool         multipart = req.is_multipart_form_data();
        if (multipart && !req.form.has_file("request")) {
            res.status = 400;
            res.set_content(json_string("error", "multipart request part required"), "application/json");
            return;
        }
        if (!validate(multipart ? req.form.get_file("request").content : req.body, res, &request)) {
            return;
        }
        if (multipart && req.form.has_file("src_latents")) {
            const std::string & file  = req.form.get_file("src_latents").content;
            const size_t        frame = (size_t) VAE_LATENT_CHANNELS * sizeof(float);
            if (file.empty() || file.size() % frame != 0 ||
                file.size() / frame > (size_t) lm_music_budget(LM_DURATION_MAX)) {
                res.status = 400;
                res.set_content(json_string("error", "src_latents must be raw f32 [T, 128], at most 600 s"),
                                "application/json");
                return;
            }
            source.resize(file.size() / sizeof(float));
            memcpy(source.data(), file.data(), file.size());
        }
        if (!request.source_tokens.empty() && source.empty()) {
            res.status = 400;
            res.set_content(json_string("error", "a continuation (source_tokens) needs the src_latents of its source"),
                            "application/json");
            return;
        }
        auto job = job_create();
        if (!job_open_audio(job.get(), request, request.lm_batch_size * request.synth_batch_size)) {
            res.status = 400;
            res.set_content(json_string("error", "cannot encode the output format " + request.output_format),
                            "application/json");
            return;
        }
        work_push([job, request, source] { run_job(job, request, source); });
        res.set_content(json_string("id", job->id), "application/json");
    });

    // POST /transcribe, multipart/form-data: an "audio" part (WAV or MP3)
    // and an optional "melody_only" field that drops the chord symbols. The
    // route is served when a transcriber is given.
    if (!g_transcriber_path.empty()) {
        svr.Post("/transcribe", [](const httplib::Request & req, httplib::Response & res) {
            if (!req.is_multipart_form_data() || !req.form.has_file("audio")) {
                res.status = 400;
                res.set_content(json_string("error", "multipart audio part required"), "application/json");
                return;
            }
            bool                melody_only = req.form.has_field("melody_only");
            const std::string & file        = req.form.get_file("audio").content;
            int                 T = 0, sr = 0;
            float *             planar = audio_read_buf((const uint8_t *) file.data(), file.size(), &T, &sr);
            std::vector<float>  audio;
            if (!planar || !mert_mono_24k(planar, T, sr, &audio)) {
                res.status = 400;
                res.set_content(json_string("error", "cannot decode audio"), "application/json");
                return;
            }
            auto job = job_create();
            work_push([job, audio, melody_only] { run_transcribe(job, audio, melody_only); });
            res.set_content(json_string("id", job->id), "application/json");
        });
    }

    // POST /tokenize, multipart/form-data: a "src_latents" part (raw f32 [T, 128]
    // time major) and optional "caption" and "lyrics" fields. The route is
    // served when a tokenizer is given.
    if (!g_tokenizer_path.empty()) {
        svr.Post("/tokenize", [](const httplib::Request & req, httplib::Response & res) {
            const bool        has   = req.is_multipart_form_data() && req.form.has_file("src_latents");
            const std::string file  = has ? req.form.get_file("src_latents").content : std::string();
            const size_t      frame = (size_t) VAE_LATENT_CHANNELS * sizeof(float);
            if (file.empty() || file.size() % frame != 0 ||
                file.size() / frame > (size_t) lm_music_budget(LM_DURATION_MAX)) {
                res.status = 400;
                res.set_content(json_string("error",
                                            "multipart src_latents part required, raw f32 [T, 128], at "
                                            "most 600 s"),
                                "application/json");
                return;
            }
            std::vector<float> latents(file.size() / sizeof(float));
            memcpy(latents.data(), file.data(), file.size());
            std::string caption = req.form.has_field("caption") ? req.form.get_field("caption") : "";
            std::string lyrics  = req.form.has_field("lyrics") ? req.form.get_field("lyrics") : "";
            auto        job     = job_create();
            work_push([job, latents, caption, lyrics] { run_tokenize(job, latents, caption, lyrics); });
            res.set_content(json_string("id", job->id), "application/json");
        });
    }

    // POST /vae, multipart/form-data: exactly one of an "audio" part (WAV or
    // MP3, encode: the raw latents are the result) or a "src_latents" part
    // (raw f32 [T, 128] time major, decode: the audio is track 0 of the job,
    // which has no result: the client holds the latents it sent), and an
    // optional "request" part whose output format and bitrate drive the decode.
    svr.Post("/vae", [](const httplib::Request & req, httplib::Response & res) {
        const bool has_audio   = req.is_multipart_form_data() && req.form.has_file("audio");
        const bool has_latents = req.is_multipart_form_data() && req.form.has_file("src_latents");
        if (has_audio == has_latents) {
            res.status = 400;
            res.set_content(json_string("error", "provide exactly one of audio (encode) or src_latents (decode)"),
                            "application/json");
            return;
        }
        if (has_audio) {
            if (g_encoder_path.empty()) {
                res.status = 400;
                res.set_content(json_string("error", "no VAE encoder: start the server with --encoder"),
                                "application/json");
                return;
            }
            const std::string & file = req.form.get_file("audio").content;
            int                 T = 0, sr = 0;
            float *             planar = audio_read_buf((const uint8_t *) file.data(), file.size(), &T, &sr);
            if (!planar) {
                res.status = 400;
                res.set_content(json_string("error", "cannot decode the audio part, WAV or MP3 expected"),
                                "application/json");
                return;
            }
            if ((double) T / sr > LM_DURATION_MAX) {
                free(planar);
                res.status = 400;
                res.set_content(json_string("error", "audio of " + std::to_string(T / sr) + " s, at most " +
                                                         std::to_string((int) LM_DURATION_MAX) + " s"),
                                "application/json");
                return;
            }
            std::vector<float> audio(planar, planar + (size_t) 2 * T);
            free(planar);
            auto job = job_create();
            work_push([job, audio, T, sr] { run_vae_encode(job, audio, T, sr); });
            res.set_content(json_string("id", job->id), "application/json");
            return;
        }
        AceRequest request;
        request_init(&request);
        bool      is_mp3  = false;
        WavFormat wav_fmt = WAV_S16;
        if (req.form.has_file("request") &&
            !request_parse_json(&request, req.form.get_file("request").content.c_str())) {
            res.status = 400;
            res.set_content(json_string("error", "invalid JSON in the request part"), "application/json");
            return;
        }
        if (!audio_parse_format(request.output_format.c_str(), is_mp3, wav_fmt)) {
            res.status = 400;
            res.set_content(json_string("error", "unknown output format " + request.output_format), "application/json");
            return;
        }
        const std::string & file  = req.form.get_file("src_latents").content;
        const size_t        frame = (size_t) VAE_LATENT_CHANNELS * sizeof(float);
        const int           T_lat = (int) (file.size() / frame);
        if (file.empty() || file.size() % frame != 0 || T_lat > lm_music_budget(LM_DURATION_MAX)) {
            res.status = 400;
            res.set_content(json_string("error", "src_latents must be raw f32 [T, 128], at most 600 s"),
                            "application/json");
            return;
        }
        std::vector<float> latents((size_t) T_lat * VAE_LATENT_CHANNELS);
        memcpy(latents.data(), file.data(), file.size());
        auto job = job_create();
        if (!job_open_audio(job.get(), request, 1)) {
            res.status = 400;
            res.set_content(json_string("error", "cannot encode the output format " + request.output_format),
                            "application/json");
            return;
        }
        work_push([job, request, latents, T_lat] { run_vae_decode(job, request, latents, T_lat); });
        res.set_content(json_string("id", job->id), "application/json");
    });

    svr.Get("/job", [](const httplib::Request & req, httplib::Response & res) {
        auto job = job_find(req.get_param_value("id"));
        if (!job) {
            res.status = 404;
            res.set_content(json_string("error", "job not found"), "application/json");
            return;
        }
        if (req.has_param("stream")) {
            size_t track = (size_t) atoi(req.get_param_value("stream").c_str());
            if (track >= job->tracks.size()) {
                res.status = 404;
                res.set_content(json_string("error", "track not found"), "application/json");
                return;
            }
            handle_stream(job, track, res);
            return;
        }
        JobStatus status = job->status.load();
        if (!req.has_param("result")) {
            res.set_content(job_status_json(job.get()), "application/json");
            return;
        }
        if (status != JobStatus::DONE || job->result_mime.empty()) {
            res.status = 404;
            res.set_content(json_string("error", "no result"), "application/json");
            return;
        }
        res.set_content(job->result_body, job->result_mime.c_str());
    });

    svr.Post("/job", [](const httplib::Request & req, httplib::Response & res) {
        auto job = job_find(req.get_param_value("id"));
        if (!job) {
            res.status = 404;
            res.set_content(json_string("error", "job not found"), "application/json");
            return;
        }
        if (req.has_param("cancel")) {
            job->cancel.store(true);
            fprintf(stderr, "[Server] Cancel requested for job %s\n", job->id.c_str());
        }
        res.set_content(json_string("status", job_status_str(job->status.load())), "application/json");
    });

    svr.Get("/", [](const httplib::Request & req, httplib::Response & res) {
        if (req.get_header_value("Accept-Encoding").find("gzip") == std::string::npos) {
            res.status = 406;
            res.set_content("gzip required", "text/plain");
            return;
        }
        res.set_header("Content-Encoding", "gzip");
        res.set_content(std::string((const char *) index_html_gz, index_html_gz_len), "text/html");
    });

    fprintf(stderr, "[Server] am-server %s\n", AM_VERSION);
    fprintf(stderr, "[Server] Listening on %s:%d\n", host, port);
    // A failed bind must reach the caller: a supervisor that reads only the
    // exit code would otherwise believe the daemon is up.
    int exit_code = 0;
    if (!svr.listen(host, port)) {
        fprintf(stderr, "[Server] FATAL: cannot bind %s:%d\n", host, port);
        exit_code = 1;
    }

    {
        std::lock_guard<std::mutex> lock(mtx_work);
        g_work_stop = true;
    }
    cv_work.notify_all();
    worker.join();
    store_free(g_pipeline.store);
    fprintf(stderr, "[Server] Done\n");
    return exit_code;
}
