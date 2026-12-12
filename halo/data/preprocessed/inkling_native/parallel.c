#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#include <string.h>

extern int encode_doc_prefix(void *, void *, const unsigned char *, size_t,
                             uint32_t *, size_t, size_t);

int encode_rows(void *split, void *bpe, const uint8_t *data, size_t bytes,
                const int64_t *offsets, size_t rows, uint32_t eos,
                uint32_t *out, size_t cap, int32_t *outoffs,
                uint8_t *fallback, size_t limit) {
  if (!split || !bpe || !offsets || !outoffs || (bytes && !data) ||
      (rows && !fallback) || rows > INT64_MAX || bytes > SIZE_MAX - rows ||
      bytes + rows > SIZE_MAX / sizeof(uint32_t) || cap < bytes + rows ||
      (cap && !out) || offsets[0] != 0)
    return -1;
  for (size_t i = 0; i < rows; i++) {
    if (offsets[i] < 0 || offsets[i + 1] < offsets[i] ||
        (uint64_t)offsets[i + 1] > bytes)
      return -1;
  }
  /* Each dataset worker already owns a disjoint batch. Write directly to the
   * final buffer. */
  size_t written = 0;
  outoffs[0] = 0;
  for (size_t i = 0; i < rows; i++) {
    const size_t start = (size_t)offsets[i],
                 length = (size_t)offsets[i + 1] - start;
    const unsigned char *begin = length ? data + start : NULL;
    fallback[i] = 0;
    size_t remain = length;
    const unsigned char *cursor = begin;
    while (remain > 1) {
      const unsigned char *marker = memchr(cursor, '<', remain - 1);
      if (!marker)
        break;
      if (marker[1] == '|') {
        fallback[i] = 1;
        break;
      }
      remain -= (size_t)(marker + 1 - cursor);
      cursor = marker + 1;
    }
    if (length && !fallback[i]) {
      int count = encode_doc_prefix(split, bpe, begin, length, out + written,
                                    length, limit);
      if (count < 0)
        fallback[i] = 1;
      else {
        if ((size_t)count > length ||
            (size_t)count >= (size_t)INT32_MAX - written)
          return -1;
        written += (size_t)count;
        if (!limit || (size_t)count < limit)
          out[written++] = eos;
      }
    }
    outoffs[i + 1] = (int32_t)written;
  }
  return 0;
}
