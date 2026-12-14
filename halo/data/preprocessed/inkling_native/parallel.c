#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include <string.h>

extern int piece_memo_new(size_t, void **);
extern int encode_doc_prefix(void *, void *, void *, const unsigned char *, size_t,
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
  void *memo = NULL;
  if (piece_memo_new(bytes, &memo))
    return -1;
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
      int count = encode_doc_prefix(memo, split, bpe, begin, length, out + written,
                                    length, limit);
      if (count < 0)
        fallback[i] = 1;
      else {
        if ((size_t)count > length ||
            (size_t)count >= (size_t)INT32_MAX - written) {
          free(memo);
          return -1;
        }
        written += (size_t)count;
        if (!limit || (size_t)count < limit)
          out[written++] = eos;
      }
    }
    outoffs[i + 1] = (int32_t)written;
  }
  free(memo);
  return 0;
}


typedef struct {
  int32_t length, row;
} Document;

typedef struct {
  int32_t remaining, bin;
} OpenBin;

static int descending_length(const void *a, const void *b) {
  const Document *left = a, *right = b;
  if (left->length != right->length)
    return right->length - left->length;
  return left->row - right->row;
}

/* Insert after all equal capacities and consume the first fit, so ties follow
 * the order in which bins became available at this capacity. */
static int bound(const OpenBin *bins, int count, int size, int after_equal) {
  int low = 0;
  while (low < count) {
    int mid = low + (count - low) / 2;
    int remaining = bins[mid].remaining;
    if (remaining < size || (after_equal && remaining == size))
      low = mid + 1;
    else
      count = mid;
  }
  return low;
}

int pack_rows(const uint32_t *tokens, int count, const int32_t *offsets,
              int rows, int limit, uint32_t *packed, int32_t *ends,
              int32_t *lengths, int32_t *groups) {
  if (rows <= 0 || count <= 0 || limit <= 0 || offsets[0] || offsets[rows] != count)
    return -1;
  Document *docs = malloc((size_t)rows * sizeof(*docs));
  OpenBin *open = malloc((size_t)rows * sizeof(*open));
  int *next = malloc((size_t)rows * sizeof(*next));
  int *last = malloc((size_t)rows * sizeof(*last));
  int result = -1;
  if (!docs || !open || !next || !last)
    goto done;
  for (int i = 0; i < rows; ++i) {
    if (offsets[i + 1] <= offsets[i] || offsets[i + 1] > count)
      goto done;
    int n = offsets[i + 1] - offsets[i];
    docs[i] = (Document){n < limit ? n : limit, i};
    next[i] = -1;
  }
  qsort(docs, rows, sizeof(*docs), descending_length);
  int bins = 0, active = 0;
  for (int i = 0; i < rows; ++i) {
    int size = docs[i].length;
    int pos = bound(open, active, size, 0);
    int bin, space;
    if (pos == active) {
      bin = bins++;
      space = limit;
      groups[bin] = i;
    } else {
      bin = open[pos].bin;
      space = open[pos].remaining;
      next[last[bin]] = i;
      --active;
      memmove(open + pos, open + pos + 1, (active - pos) * sizeof(*open));
    }
    last[bin] = i;
    if (space > size) {
      pos = bound(open, active, space - size, 1);
      memmove(open + pos + 1, open + pos, (active - pos) * sizeof(*open));
      open[pos] = (OpenBin){space - size, bin};
      ++active;
    }
  }
  int written = 0, used = 0;
  for (int bin = 0; bin < bins; ++bin) {
    int i = groups[bin];
    groups[bin] = used;
    ends[bin] = written;
    for (; i >= 0; i = next[i]) {
      int n = docs[i].length;
      memcpy(packed + written, tokens + offsets[docs[i].row], n * sizeof(*tokens));
      written += n;
      lengths[used++] = n;
    }
  }
  ends[bins] = written;
  groups[bins] = used;
  result = bins;
done:
  free(last);
  free(next);
  free(open);
  free(docs);
  return result;
}
