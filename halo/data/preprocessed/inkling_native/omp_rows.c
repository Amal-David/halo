#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

extern int encode_doc(void *, void *, const unsigned char *, size_t, uint32_t *, size_t);

int parallel_encode(void *split, void *bpe, const uint8_t *data, size_t bytes,
                    const int64_t *offsets, size_t rows, uint32_t eos, uint32_t *out,
                    size_t cap, int32_t *outoffs, uint8_t *fallback, int threads)
{
    if (!split || !bpe || !offsets || !outoffs || (bytes && !data) ||
        (rows && !fallback) || threads < 1 || rows > INT64_MAX ||
        bytes > SIZE_MAX - rows || bytes + rows > SIZE_MAX / sizeof(uint32_t) ||
        cap < bytes + rows || (cap && !out) || offsets[0] != 0)
        return -1;
    for (size_t i = 0; i < rows; i++) {
        if (offsets[i] < 0 || offsets[i + 1] < offsets[i] || (uint64_t)offsets[i + 1] > bytes)
            return -1;
    }
    size_t slots = bytes + rows;
    uint32_t *temp = malloc((slots ? slots : 1) * sizeof(*temp));
    size_t *lengths = calloc(rows ? rows : 1, sizeof(*lengths));
    if (!temp || !lengths) { free(temp); free(lengths); return -1; }
#ifndef _OPENMP
    (void)threads;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(threads)
#endif
    for (int64_t i = 0; i < (int64_t)rows; i++) {
        size_t start = (size_t)offsets[i], end = (size_t)offsets[i + 1];
        size_t nbytes = end - start, slot = start + (size_t)i;
        fallback[i] = 0;
        for (size_t j = start; j + 1 < end; j++) {
            if (data[j] == '<' && data[j + 1] == '|') { fallback[i] = 1; break; }
        }
        if (nbytes && !fallback[i]) {
            int n = encode_doc(split, bpe, data + start, nbytes, temp + slot, nbytes);
            if (n < 0 || (size_t)n > nbytes) fallback[i] = 1;
            else { temp[slot + (size_t)n] = eos; lengths[i] = (size_t)n + 1; }
        }
    }
    size_t total = 0;
    outoffs[0] = 0;
    for (size_t i = 0; i < rows; i++) {
        if (lengths[i] > INT32_MAX - total) { free(temp); free(lengths); return -1; }
        total += lengths[i];
        outoffs[i + 1] = (int32_t)total;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(threads)
#endif
    for (int64_t i = 0; i < (int64_t)rows; i++) {
        if (lengths[i])
            memcpy(out + outoffs[i], temp + (size_t)offsets[i] + (size_t)i, lengths[i] * sizeof(*out));
    }
    free(temp);
    free(lengths);
    return 0;
}
