#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "unicode_table.h"

extern int bpe_piece(void *, void *, const unsigned char *, size_t, uint32_t *, size_t,
                     size_t);

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

/* Locate the end of an ASCII letter run. Non-ASCII tails are handled by the
 * full Unicode expression. */
static size_t letter_run(const unsigned char *s, size_t len, size_t at,
                         int lower) {
  unsigned char first = lower ? 'a' : 'A', last = lower ? 'z' : 'Z';
  if (at == len || s[at] < first || s[at] > last)
    return at;
  ++at;
#if defined(__SSE2__)
  const __m128i lo = _mm_set1_epi8((char)(first - 1));
  const __m128i hi = _mm_set1_epi8((char)(last + 1));
  while (len - at >= 16) {
    __m128i v = _mm_loadu_si128((const __m128i *)(s + at));
    unsigned stop = (~(unsigned)_mm_movemask_epi8(_mm_and_si128(
                        _mm_cmpgt_epi8(v, lo), _mm_cmpgt_epi8(hi, v)))) &
                    0xffffu;
    if (stop)
      return at + (size_t)__builtin_ctz(stop);
    at += 16;
  }
#endif
  while (at < len && s[at] >= first && s[at] <= last)
    ++at;
  return at;
}

static const char pattern[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}"
    "\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{"
    "Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'"
    "re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| "
    "?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

enum {
  L = 1,
  N = 2,
  M = 4,
  LU = 8,
  LT = 16,
  LL = 32,
  LM = 64,
  LO = 128,
  WS = 256,
  S = 1 << 9,
  T = 1 << 10,
  R = 1 << 11,
  E = 1 << 12,
  V = 1 << 13,
  CM = 1 << 14,
  CL = 1 << 15,
  D = 1 << 16
};

static int decode(const unsigned char *s, size_t len, size_t at, uint32_t *cp,
                  size_t *next) {
  unsigned char c = s[at];
  if (c < 128) {
    *cp = c;
    *next = at + 1;
    return 0;
  }
  unsigned n = c >= 0xc2 && c <= 0xdf   ? 2
               : c >= 0xe0 && c <= 0xef ? 3
               : c >= 0xf0 && c <= 0xf4 ? 4
                                        : 0;
  if (!n || len - at < n)
    return -1;
  uint32_t value = c & (0x7fU >> n);
  for (unsigned i = 1; i < n; i++) {
    if ((s[at + i] & 0xc0) != 0x80)
      return -1;
    value = (value << 6) | (s[at + i] & 0x3f);
  }
  if ((n == 3 && value < 0x800) || (n == 4 && value < 0x10000) ||
      (value >= 0xd800 && value <= 0xdfff) || value > 0x10ffff)
    return -1;
  *cp = value;
  *next = at + n;
  return 0;
}

static _Thread_local int invalid_scalar;
static uint32_t at_class(const unsigned char *s, size_t len, size_t at,
                         uint32_t *cp, size_t *next) {
  if (decode(s, len, at, cp, next)) {
    invalid_scalar = 1;
    *cp = 0xfffd;
    *next = at + 1;
    return WS;
  }
  return ink_class(*cp);
}

static size_t word_end(const unsigned char *s, size_t len, size_t start,
                       int first) {
  size_t p = start, next, last_lower = start;
  uint32_t cp, f;
  while (p < len &&
         (f = at_class(s, len, p, &cp, &next), (f & (LU | LT | LM | LO | M)))) {
    p = next;
    if (f & (LL | LM | LO | M))
      last_lower = p;
  }
  size_t upper_end = p;
  while (p < len &&
         (f = at_class(s, len, p, &cp, &next), (f & (LL | LM | LO | M))))
    p = next;
  if (!first)
    return upper_end == start ? start : p;
  if (p > upper_end)
    return p;
  return last_lower;
}

void *split_new(const char *input) {
  if (!input || strcmp(input, pattern))
    return NULL;
  return malloc(1);
}

void split_free(void *split) { free(split); }

int encode_doc_prefix(void *memo, void *split, void *bpe, const unsigned char *s, size_t len,
                      uint32_t *out, size_t cap, size_t limit) {
  if (!split || !bpe || (!s && len) || (!out && cap))
    return -1;
  invalid_scalar = 0;
  size_t pos = 0, count = 0;
  while (pos < len) {
    size_t start = pos, next, word = pos;
    uint32_t cp, flags;
    flags = at_class(s, len, pos, &cp, &next);
    size_t prefix = pos;
    if (s[pos] < 128 && !(flags & (L | N)) && cp != '\n' && cp != '\r' &&
        next < len)
      prefix = next;
    size_t stop = letter_run(s, len, prefix, 0);
    stop = letter_run(s, len, stop, 1);
    size_t end;
    if (stop > prefix && (stop == len || s[stop] < 0x80)) {
      word = prefix;
      end = stop;
    } else {
      if (!(flags & (L | N)) && cp != '\r' && cp != '\n' && next < len)
        word = next;
      end = word_end(s, len, word, 1);
      if (end == word && word != pos) {
        word = pos;
        end = word_end(s, len, word, 1);
      }
      if (end == word) {
        if (!(flags & (L | N)) && cp != '\r' && cp != '\n' && next < len)
          word = next;
        end = word_end(s, len, word, 0);
        if (end == word && word != pos) {
          word = pos;
          end = word_end(s, len, word, 0);
        }
      }
    }
    if (end > word) {
      pos = end;
      if (pos < len && s[pos] == '\'' && pos + 1 < len) {
        size_t a, b;
        uint32_t x, y;
        uint32_t xf = at_class(s, len, pos + 1, &x, &a);
        if (xf & (S | T | CM | D))
          pos = a;
        else if (a < len) {
          uint32_t yf = at_class(s, len, a, &y, &b);
          if (((xf & R) && (yf & E)) || ((xf & V) && (yf & E)) ||
              ((xf & CL) && (yf & CL)))
            pos = b;
        }
      }
    } else if (flags & N) {
      unsigned n = 0;
      while (pos < len && n < 3 && (at_class(s, len, pos, &cp, &next) & N)) {
        pos = next;
        n++;
      }
    } else {
      size_t punct = pos;
      if (cp == ' ' && next < len)
        punct = next;
      uint32_t pf = at_class(s, len, punct, &cp, &next);
      if (!(pf & (WS | L | N))) {
        pos = next;
        while (pos < len && !(at_class(s, len, pos, &cp, &next) & (WS | L | N)))
          pos = next;
        while (pos < len && (at_class(s, len, pos, &cp, &next),
                             cp == '\r' || cp == '\n' || cp == '/'))
          pos = next;
      } else if (flags & WS) {
        size_t scan = pos, last = pos, previous = pos;
        while (scan < len && (at_class(s, len, scan, &cp, &next) & WS)) {
          previous = scan;
          if (cp == '\r' || cp == '\n')
            last = next;
          scan = next;
        }
        pos = last != start                    ? last
              : scan < len && previous > start ? previous
                                               : scan;
      } else
        return -2;
    }
    int n = bpe_piece(memo, bpe, s + start, pos - start, out ? out + count : NULL,
                      cap - count, len - start);
    if (n < 0 || (size_t)n > cap - count || (size_t)n > INT_MAX - count)
      return -1;
    count += (size_t)n;
    /* A piece's merges depend on the whole piece. Only cut after resolving it. */
    if (limit && count >= limit)
      return invalid_scalar ? -2 : (int)limit;
  }
  return invalid_scalar ? -2 : (int)count;
}

int encode_doc(void *split, void *bpe, const unsigned char *s, size_t len,
               uint32_t *out, size_t cap) {
  return encode_doc_prefix(NULL, split, bpe, s, len, out, cap, 0);
}

void *split_pinned(void) { return split_new(pattern); }
