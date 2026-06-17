/*
 * xml_dfa_cuda.cu
 *
 * Each CUDA thread processes a chunk of the XML document independently,
 * running the DFA character by character on its chunk, and writes out
 * a partial skeleton (open/close tag events) for that chunk.
 *
 * DFA Table:
 *
 *   Columns:  0=<   1=/   2=>   3=alpha/digit/other
 *
 *   State 0 : START
 *   State 1 : SEEN <
 *   State 2 : SEEN <name>       --> OPEN TAG complete
 *   State 3 : SEEN </
 *   State 4 : SEEN </name
 *   State 5 : SEEN </name>      --> CLOSE TAG complete
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ─── DFA ─────────────────────────────────────────────── */

#define NUM_STATES  6
#define NUM_COLS    4

__constant__ int d_dfa[NUM_STATES][NUM_COLS] = {
    {1, 0, 0, 0},   /* 0 START        */
    {0, 3, 2, 1},   /* 1 SEEN <       */
    {0, 0, 0, 0},   /* 2 SEEN <name>  */
    {0, 0, 5, 3},   /* 3 SEEN </      */
    {0, 0, 5, 0},   /* 4 SEEN </name  */
    {0, 0, 0, 0},   /* 5 SEEN </name> */
};

/* ─── Skeleton event written by each thread ───────────── */

#define MAX_EVENTS_PER_CHUNK 128
#define MAX_TAG_LEN          64

#define EVENT_OPEN  1
#define EVENT_CLOSE 2

struct TagEvent {
    int  type;
    char tag[MAX_TAG_LEN];
};

struct ChunkResult {
    TagEvent events[MAX_EVENTS_PER_CHUNK];
    int      count;
    int      end_state;   /* DFA state at end of chunk, needed for merge later */
};

/* ─── Device helpers ──────────────────────────────────── */

__device__ int getCol(char c) {
    if (c == '<') return 0;
    if (c == '/') return 1;
    if (c == '>') return 2;
    return 3;
}

__device__ void appendChar(char *buf, int &len, char c) {
    if (len < MAX_TAG_LEN - 1) {
        buf[len++] = c;
        buf[len]   = '\0';
    }
}

/* ─── Main Kernel ─────────────────────────────────────── */

__global__ void xmlDFAKernel(
    const char  *input,
    int          total_len,
    int          chunk_size,
    ChunkResult *results)
{
    int tid         = blockIdx.x * blockDim.x + threadIdx.x;
    int chunk_start = tid * chunk_size;

    if (chunk_start >= total_len) return;

    int chunk_end = chunk_start + chunk_size;
    if (chunk_end > total_len) chunk_end = total_len;

    ChunkResult *res = &results[tid];
    res->count = 0;

    int  state   = 0;
    char tag_buf[MAX_TAG_LEN];
    int  tag_len = 0;
    tag_buf[0] = '\0';

    for (int i = chunk_start; i < chunk_end; i++) {
        char c    = input[i];
        int  col  = getCol(c);
        int  next = d_dfa[state][col];

        /* Reset tag buffer on '<' */
        if (c == '<') {
            tag_len    = 0;
            tag_buf[0] = '\0';
        }
        /* Accumulate tag name chars (skip '<', '/', '>') */
        else if (c != '>' && c != '/') {
            appendChar(tag_buf, tag_len, c);
        }

        /* Entering state 2 = open tag complete */
        if (next == 2 && state != 2) {
            if (res->count < MAX_EVENTS_PER_CHUNK) {
                TagEvent &ev = res->events[res->count++];
                ev.type = EVENT_OPEN;
                int k = 0;
                while (k < tag_len && k < MAX_TAG_LEN - 1)
                    { ev.tag[k] = tag_buf[k]; k++; }
                ev.tag[k] = '\0';
            }
        }

        /* Entering state 5 = close tag complete */
        if (next == 5 && state != 5) {
            if (res->count < MAX_EVENTS_PER_CHUNK) {
                TagEvent &ev = res->events[res->count++];
                ev.type = EVENT_CLOSE;
                int k = 0;
                while (k < tag_len && k < MAX_TAG_LEN - 1)
                    { ev.tag[k] = tag_buf[k]; k++; }
                ev.tag[k] = '\0';
            }
        }

        state = next;
    }

    res->end_state = state;
}

/* ─── Host helpers ────────────────────────────────────── */

static long readFile(const char *path, char **out) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    rewind(f);
    *out = (char *)malloc(len + 1);
    fread(*out, 1, len, f);
    (*out)[len] = '\0';
    fclose(f);
    return len;
}

#define CUDA_CHECK(call) \
    do { \
        cudaError_t e = (call); \
        if (e != cudaSuccess) { \
            fprintf(stderr, "CUDA error: %s  (%s:%d)\n", \
                    cudaGetErrorString(e), __FILE__, __LINE__); \
            exit(1); \
        } \
    } while(0)

/* ─── main ────────────────────────────────────────────── */

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <xml_file> [chunk_size]\n", argv[0]);
        return 1;
    }

    char *h_input;
    long  total_len = readFile(argv[1], &h_input);
    printf("File length : %ld bytes\n", total_len);

    int chunk_size  = (argc >= 3) ? atoi(argv[2]) : 32;
    int num_threads = (int)((total_len + chunk_size - 1) / chunk_size);
    printf("Chunk size  : %d\n", chunk_size);
    printf("Threads     : %d\n\n", num_threads);

    /* Device memory */
    char        *d_input;
    ChunkResult *d_results;

    CUDA_CHECK(cudaMalloc(&d_input,   total_len * sizeof(char)));
    CUDA_CHECK(cudaMalloc(&d_results, num_threads * sizeof(ChunkResult)));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, total_len, cudaMemcpyHostToDevice));

    /* Launch */
    int threads_per_block = 64;
    int blocks = (num_threads + threads_per_block - 1) / threads_per_block;

    xmlDFAKernel<<<blocks, threads_per_block>>>(
        d_input, (int)total_len, chunk_size, d_results);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Copy back */
    ChunkResult *h_results = (ChunkResult *)malloc(num_threads * sizeof(ChunkResult));
    CUDA_CHECK(cudaMemcpy(h_results, d_results,
                          num_threads * sizeof(ChunkResult),
                          cudaMemcpyDeviceToHost));

    /* Print partial skeletons */
    printf("=== Partial Skeletons (pre-merge) ===\n\n");
    for (int t = 0; t < num_threads; t++) {
        ChunkResult *r = &h_results[t];
        int start = t * chunk_size;
        int end   = start + chunk_size;
        if (end > (int)total_len) end = (int)total_len;

        printf("Thread %2d  chars[%d..%d]  end_state=%d  events=%d\n",
               t, start, end - 1, r->end_state, r->count);

        for (int e = 0; e < r->count; e++) {
            TagEvent *ev = &r->events[e];
            if (ev->type == EVENT_OPEN)
                printf("    OPEN   <%s>\n", ev->tag);
            else
                printf("    CLOSE  </%s>\n", ev->tag);
        }
    }

    free(h_input);
    free(h_results);
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_results));
    return 0;
}
