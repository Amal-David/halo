#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  uint64_t key;
  uint32_t value, rank;
  int used;
} Pair;
typedef struct {
  uint32_t index;
  int used;
} Slot;
enum { SHORT_MAX = 8 };
typedef struct {
  uint64_t bytes;
  uint32_t id, length;
} ShortWord;
/* Exact lexical merges only, scoped to one vocabulary. Occupied slots
 * become immutable until the encoder is reconfigured or destroyed. */
enum { LEX_SLOTS = 262144 };
typedef struct {
  uint32_t state;
  unsigned char word[16];
  uint32_t ids[4];
} LexSlot;
typedef struct {
  LexSlot *lex;
  unsigned char *vocab;
  uint32_t *offsets, *ids;
  size_t count, vcap, pcap;
  Slot *vslots;
  ShortWord *short_words;
  size_t short_cap;
  Pair *pairs;
  uint64_t initial_edge[65536];
  uint32_t byte_ids[256];
  uint32_t two_byte[65536];
  uint32_t digits[1000];
  unsigned char have_byte[256];
} BPE;
typedef struct {
  uint32_t id, next, version;
  int alive;
} Node;
typedef struct {
  uint32_t rank, left, right, lv, rv, result;
} Item;

static uint64_t hash_bytes(const unsigned char *p, size_t n) {
  uint64_t h = UINT64_C(1469598103934665603);
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= UINT64_C(1099511628211);
  }
  return h;
}
static uint64_t hash_pair(uint64_t x) {
  x ^= x >> 30;
  x *= UINT64_C(0xbf58476d1ce4e5b9);
  x ^= x >> 27;
  x *= UINT64_C(0x94d049bb133111eb);
  return x ^ (x >> 31);
}
static uint64_t short_key(const unsigned char *p, size_t n) {
  uint64_t key = 0;
  memcpy(&key, p, n);
  return key;
}
static size_t short_slot(const BPE *c, uint64_t key, size_t length) {
  /* short_cap is a power of two. Take the high bits after mixing the length. */
  uint64_t mixed = (key ^ ((uint64_t)length << 51)) * UINT64_C(11400714819323198485);
  return mixed >> __builtin_clzll(c->short_cap - 1);
}

static uint64_t edge_code(const Pair *pair) {
  /* Valid ranks stop at UINT32_MAX - 1, leaving the maximum for a missing edge. */
  return pair ? ((uint64_t)pair->rank << 32) | pair->value : UINT64_MAX;
}
static size_t table_size(size_t count) {
  size_t n = 8;
  if (count > SIZE_MAX / 2)
    return 0;
  while (n < count * 2) {
    if (n > SIZE_MAX / 2)
      return 0;
    n *= 2;
  }
  return n;
}
void bpe_free(void *ptr) {
  BPE *c = ptr;
  if (!c)
    return;
  free(c->lex);
  free(c->vocab);
  free(c->offsets);
  free(c->ids);
  free(c->vslots);
  free(c->short_words);
  free(c->pairs);
  free(c);
}
void *bpe_new(const unsigned char *vocab, const uint32_t *offsets,
              const uint32_t *ids, size_t count) {
  if (!vocab || !offsets || !ids || count > UINT32_MAX || offsets[0] != 0)
    return NULL;
  if (count > SIZE_MAX / sizeof(uint32_t) - 1)
    return NULL;
  for (size_t i = 0; i < count; ++i)
    if (offsets[i] > offsets[i + 1])
      return NULL;
  BPE *c = calloc(1, sizeof(*c));
  if (!c)
    return NULL;
  c->vocab = malloc(offsets[count] ? offsets[count] : 1);
  c->offsets = malloc((count + 1) * sizeof(uint32_t));
  c->ids = malloc((count ? count : 1) * sizeof(uint32_t));
  /* Disjoint vocabularies: the short table also checks duplicates, so
   * probing the general table for each short token at load time is redundant. */
  size_t short_count = 0;
  for (size_t i = 0; i < count; ++i) {
    size_t n = offsets[i + 1] - offsets[i];
    short_count += n && n <= SHORT_MAX;
  }
  size_t cap = table_size(count - short_count);
  c->short_cap = table_size(short_count);
  if (!cap || !c->short_cap) {
    bpe_free(c);
    return NULL;
  }
  c->short_words = calloc(c->short_cap, sizeof(ShortWord));
  c->vslots = calloc(cap, sizeof(Slot));
  if (!c->vocab || !c->offsets || !c->ids || !c->vslots || !c->short_words) {
    bpe_free(c);
    return NULL;
  }
  memcpy(c->vocab, vocab, offsets[count]);
  memcpy(c->offsets, offsets, (count + 1) * sizeof(uint32_t));
  memcpy(c->ids, ids, count * sizeof(uint32_t));
  c->count = count;
  c->vcap = cap;
  for (size_t i = 0; i < count; ++i) {
    size_t n = offsets[i + 1] - offsets[i];
    const unsigned char *p = vocab + offsets[i];
    if (n == 2 && ids[i] < UINT32_MAX)
      c->two_byte[((unsigned)p[0] << 8) | p[1]] = ids[i] + 1;
    if (n == 3 && p[0] >= '0' && p[0] <= '9' && p[1] >= '0' && p[1] <= '9' &&
        p[2] >= '0' && p[2] <= '9' && ids[i] < UINT32_MAX)
      c->digits[100 * (p[0] - '0') + 10 * (p[1] - '0') + p[2] - '0'] =
          ids[i] + 1;
    if (n && n <= SHORT_MAX) {
      uint64_t key = short_key(p, n);
      size_t pos = short_slot(c, key, n);
      while (c->short_words[pos].length) {
        if (c->short_words[pos].bytes == key && c->short_words[pos].length == n) {
          bpe_free(c);
          return NULL;
        }
        pos = (pos + 1) & (c->short_cap - 1);
      }
      c->short_words[pos] = (ShortWord){key, ids[i], (uint32_t)n};
      if (n == 1) {
        c->have_byte[*p] = 1;
        c->byte_ids[*p] = ids[i];
      }
      continue;
    }
    size_t s = hash_bytes(p, n) & (cap - 1);
    while (c->vslots[s].used) {
      size_t j = c->vslots[s].index;
      if (offsets[j + 1] - offsets[j] == n &&
          !memcmp(vocab + offsets[j], p, n)) {
        bpe_free(c);
        return NULL;
      }
      s = (s + 1) & (cap - 1);
    }
    c->vslots[s] = (Slot){(uint32_t)i, 1};
  }
  return c;
}
int bpe_pairs(void *ptr, const uint32_t *left, const uint32_t *right,
              const uint32_t *result, size_t count) {
  BPE *c = ptr;
  size_t cap = table_size(count);
  if (!c || (!left && count) || (!right && count) || (!result && count) ||
      count > UINT32_MAX || !cap)
    return -1;
  Pair *pairs = calloc(cap, sizeof(Pair));
  if (!pairs)
    return -1;
  for (size_t i = 0; i < count; ++i) {
    uint64_t key = ((uint64_t)left[i] << 32) | right[i];
    size_t s = hash_pair(key) & (cap - 1);
    while (pairs[s].used) {
      if (pairs[s].key == key) {
        free(pairs);
        return -1;
      }
      s = (s + 1) & (cap - 1);
    }
    pairs[s] = (Pair){key, result[i], (uint32_t)i, 1};
    if (i + 12 < count)
      __builtin_prefetch(pairs + (hash_pair(((uint64_t)left[i+12] << 32) |
                                           right[i+12]) & (cap - 1)), 1, 1);
  }
  free(c->lex);
  c->lex = calloc(LEX_SLOTS, sizeof(LexSlot));
  if (!c->lex) {
    free(pairs);
    return -1;
  }
  free(c->pairs);
  c->pairs = pairs;
  c->pcap = cap;
  /* Initial edges depend only on adjacent raw bytes. */
  for (unsigned a = 0; a < 256; ++a) {
    for (unsigned b = 0; b < 256; ++b) {
      uint64_t key = ((uint64_t)c->byte_ids[a] << 32) | c->byte_ids[b];
      size_t slot = hash_pair(key) & (cap - 1);
      while (pairs[slot].used && pairs[slot].key != key)
        slot = (slot + 1) & (cap - 1);
      c->initial_edge[(a << 8) | b] = edge_code(pairs[slot].used ? &pairs[slot] : NULL);
    }
  }
  return 0;
}
static void warm_pair(BPE *c, uint32_t a, uint32_t b) {
  const uint64_t key = ((uint64_t)a << 32) | b;
  __builtin_prefetch(c->pairs + (hash_pair(key) & (c->pcap - 1)), 0, 1);
}

static Pair *lookup(BPE *c, uint32_t a, uint32_t b) {
  if (!c->pairs)
    return NULL;
  uint64_t key = ((uint64_t)a << 32) | b;
  size_t s = hash_pair(key) & (c->pcap - 1);
  while (c->pairs[s].used) {
    if (c->pairs[s].key == key)
      return &c->pairs[s];
    s = (s + 1) & (c->pcap - 1);
  }
  return NULL;
}
static int less(Item a, Item b) {
  return a.rank < b.rank || (a.rank == b.rank && a.left < b.left);
}
static void push(Item *heap, size_t *size, Item v) {
  size_t i = (*size)++;
  while (i) {
    size_t p = (i - 1) / 2;
    if (!less(v, heap[p]))
      break;
    heap[i] = heap[p];
    i = p;
  }
  heap[i] = v;
}
static Item pop(Item *heap, size_t *size) {
  Item r = heap[0], v = heap[--*size];
  size_t i = 0;
  while (i * 2 + 1 < *size) {
    size_t j = i * 2 + 1;
    if (j + 1 < *size && less(heap[j + 1], heap[j]))
      ++j;
    if (!less(heap[j], v))
      break;
    heap[i] = heap[j];
    i = j;
  }
  if (*size)
    heap[i] = v;
  return r;
}
static void add(BPE *c, Node *nodes, uint32_t a, Item *heap, size_t *size) {
  uint32_t b = nodes[a].next;
  if (b == UINT32_MAX)
    return;
  Pair *p = lookup(c, nodes[a].id, nodes[b].id);
  if (!p)
    return;
  push(heap, size,
       (Item){p->rank, a, b, nodes[a].version, nodes[b].version, p->value});
}
/* Keep merge scratch space off the direct vocabulary lookup path. */
static __attribute__((noinline)) int merge_piece(BPE *c, const unsigned char *p,
                                                 size_t n, uint32_t *out,
                                                 size_t capacity);

/* Scratch belongs to one encode_rows call, never shared between models, jobs or workers. */
enum { MEMO_SIZE = 8192 };
typedef struct {
  unsigned char piece[16];
  uint32_t ids[4];
  uint16_t length, count;
} PieceMemo;

int piece_memo_new(size_t bytes, void **memo) {
  /* Keep scratch at or below one input byte per byte of text. */
  if (bytes < MEMO_SIZE * sizeof(PieceMemo))
    return 0;
  *memo = calloc(MEMO_SIZE, sizeof(PieceMemo));
  return *memo ? 0 : -1;
}

int bpe_piece(void *memo, void *ptr, const unsigned char *p, size_t n, uint32_t *out,
              size_t capacity, size_t remaining) {
  BPE *c = ptr;
  if (!c || (!p && n) || (!out && capacity) || n > remaining)
    return -1;
  if (!n)
    return 0;
  if (n == 1 && c->have_byte[p[0]]) {
    if (!capacity)
      return -1;
    out[0] = c->byte_ids[p[0]];
    return 1;
  }
  uint32_t direct = 0;
  if (n == 2)
    direct = c->two_byte[((unsigned)p[0] << 8) | p[1]];
  if (n == 3 && (unsigned)(p[0] - '0') < 10 && (unsigned)(p[1] - '0') < 10 &&
      (unsigned)(p[2] - '0') < 10)
    direct = c->digits[100 * (p[0] - '0') + 10 * (p[1] - '0') + p[2] - '0'];
  if (direct) {
    if (!capacity)
      return -1;
    out[0] = direct - 1;
    return 1;
  }
  if (n <= SHORT_MAX) {
    uint64_t key;
    /* Read a word only when all eight bytes belong to this document. */
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    if (remaining >= sizeof(key)) {
      memcpy(&key, p, sizeof(key));
      key &= UINT64_MAX >> (8 * (sizeof(key) - n));
    } else
#endif
      key = short_key(p, n);
    size_t pos = short_slot(c, key, n);
    while (c->short_words[pos].length) {
      if (c->short_words[pos].bytes == key && c->short_words[pos].length == n) {
        if (!capacity)
          return -1;
        out[0] = c->short_words[pos].id;
        return 1;
      }
      pos = (pos + 1) & (c->short_cap - 1);
    }
  } else {
    size_t s = hash_bytes(p, n) & (c->vcap - 1);
    while (c->vslots[s].used) {
      size_t i = c->vslots[s].index, len = c->offsets[i + 1] - c->offsets[i];
      if (len == n && !memcmp(c->vocab + c->offsets[i], p, n)) {
        if (!capacity)
          return -1;
        out[0] = c->ids[i];
        return 1;
      }
      s = (s + 1) & (c->vcap - 1);
    }
  }
  PieceMemo *slot = NULL;
  LexSlot *shared = NULL;
  if (memo && n >= 4 && n <= sizeof(slot->piece)) {
    uint32_t first, last;
    memcpy(&first, p, sizeof(first));
    memcpy(&last, p + n - sizeof(last), sizeof(last));
    uint64_t hash = (((uint64_t)last << 32) ^ first ^ (n << 12)) *
                    UINT64_C(11400714819323198485);
    if (c->lex) {
      shared = c->lex + (hash >> __builtin_clzll(LEX_SLOTS - 1));
      uint32_t state = __atomic_load_n(&shared->state, __ATOMIC_ACQUIRE);
      if ((state >> 8) == n && !memcmp(shared->word, p, n)) {
        size_t hits = state & 255;
        if (hits > capacity)
          return -1;
        memcpy(out, shared->ids, hits * sizeof(*out));
        return (int)hits;
      }
      if (state)
        shared = NULL;
    }
    slot = (PieceMemo *)memo + (hash >> __builtin_clzll(MEMO_SIZE - 1));
    /* Equal ends are common. Only a full byte match can reuse a merge. */
    if (slot->length == n && !memcmp(slot->piece, p, n)) {
      if (slot->count > capacity)
        return -1;
      memcpy(out, slot->ids, slot->count * sizeof(*out));
      return slot->count;
    }
  }
  int count = merge_piece(c, p, n, out, capacity);
  if (slot && count > 0 && (size_t)count <= sizeof(slot->ids) / sizeof(*out)) {
    uint32_t empty = 0;
    if (shared && __atomic_compare_exchange_n(&shared->state, &empty, 1, 0,
                                               __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
      memcpy(shared->word, p, n);
      memcpy(shared->ids, out, (size_t)count * sizeof(*out));
      __atomic_store_n(&shared->state, ((uint32_t)n << 8) | (uint32_t)count, __ATOMIC_RELEASE);
    }
    memcpy(slot->piece, p, n);
    memcpy(slot->ids, out, (size_t)count * sizeof(*out));
    slot->count = (uint16_t)count;
    slot->length = (uint16_t)n;
  }
  return count;
}

static int merge_piece(BPE *c, const unsigned char *p, size_t n, uint32_t *out,
                       size_t capacity) {
  if (n > 65536 || !c->pairs)
    return -2;
  /* Short pieces need at most n - 1 merges. Scanning cached edge ranks avoids
   * heap allocations. */
  if (n <= 32) {
    uint32_t ids[32];
    uint64_t edges[31];
    for (size_t i = 0; i < n; ++i) {
      if (!c->have_byte[p[i]])
        return -2;
      ids[i] = c->byte_ids[p[i]];
      if (i)
        edges[i - 1] = c->initial_edge[((unsigned)p[i - 1] << 8) | p[i]];
    }
    size_t length = n;
    while (length > 1) {
      size_t best = length;
      uint32_t rank = UINT32_MAX;
      for (size_t i = 0; i + 1 < length; ++i) {
        uint32_t candidate = edges[i] >> 32;
        if (candidate < rank) {
          rank = candidate;
          best = i;
        }
      }
      if (best == length)
        break;
      ids[best] = (uint32_t)edges[best];
      size_t tail = length - best - 2;
      /* Only the two edges adjacent to the merge can change. Probe while
       * the trailing token IDs and their ranks move into place. */
      if (best)
        warm_pair(c, ids[best - 1], ids[best]);
      if (tail)
        warm_pair(c, ids[best], ids[best + 2]);
      memmove(ids + best + 1, ids + best + 2, tail * sizeof(*ids));
      if (tail > 1)
        memmove(edges + best + 1, edges + best + 2,
                (tail - 1) * sizeof(*edges));
      --length;
      if (best)
        edges[best - 1] = edge_code(lookup(c, ids[best - 1], ids[best]));
      if (best + 1 < length)
        edges[best] = edge_code(lookup(c, ids[best], ids[best + 1]));
    }
    if (length > capacity)
      return -1;
    memcpy(out, ids, length * sizeof(*out));
    return (int)length;
  }
  Node *nodes = malloc(n * sizeof(Node));
  uint32_t *prev = malloc(n * sizeof(uint32_t));
  Item *heap = malloc((3 * n) * sizeof(Item));
  if (!nodes || !prev || !heap) {
    free(nodes);
    free(prev);
    free(heap);
    return -1;
  }
  for (size_t i = 0; i < n; ++i) {
    if (!c->have_byte[p[i]]) {
      free(nodes);
      free(prev);
      free(heap);
      return -2;
    }
    nodes[i] = (Node){c->byte_ids[p[i]],
                      i + 1 < n ? (uint32_t)(i + 1) : UINT32_MAX, 0, 1};
    prev[i] = i ? (uint32_t)(i - 1) : UINT32_MAX;
  }
  size_t size = 0;
  for (uint32_t i = 0; i + 1 < n; ++i)
    add(c, nodes, i, heap, &size);
  while (size) {
    Item v = pop(heap, &size);
    Node *a = &nodes[v.left], *b = &nodes[v.right];
    if (!a->alive || !b->alive || a->next != v.right || a->version != v.lv ||
        b->version != v.rv)
      continue;
    a->id = v.result;
    ++a->version;
    a->next = b->next;
    b->alive = 0;
    if (a->next != UINT32_MAX)
      prev[a->next] = v.left;
    if (prev[v.left] != UINT32_MAX)
      add(c, nodes, prev[v.left], heap, &size);
    add(c, nodes, v.left, heap, &size);
  }
  size_t count = 0;
  for (uint32_t i = 0; i != UINT32_MAX; i = nodes[i].next) {
    if (count < capacity)
      out[count] = nodes[i].id;
    ++count;
  }
  free(nodes);
  free(prev);
  free(heap);
  return count > capacity ? -1 : (int)count;
}
