#include <stdatomic.h>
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
typedef struct {
  unsigned char *vocab;
  uint32_t *offsets, *ids;
  size_t count, vcap, pcap;
  uint64_t generation;
  Slot *vslots;
  Pair *pairs;
  uint32_t byte_ids[256];
  unsigned char have_byte[256];
} BPE;
typedef struct {
  uint32_t id, next, version;
  int alive;
} Node;
typedef struct {
  uint32_t rank, left, right, lv, rv, result;
} Item;

/* Cache only within one tokenizer generation. Equality checks include every
 * input byte. */
typedef struct {
  uint64_t generation;
  uint8_t length, count;
  unsigned char text[32];
  uint32_t ids[8];
} CachedPiece;
static _Atomic uint64_t next_generation = 1;
static _Thread_local CachedPiece recent[4096];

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
  free(c->vocab);
  free(c->offsets);
  free(c->ids);
  free(c->vslots);
  free(c->pairs);
  free(c);
}
void *bpe_new(const unsigned char *vocab, const uint32_t *offsets,
              const uint32_t *ids, size_t count) {
  if (!vocab || !offsets || !ids || count > UINT32_MAX || offsets[0] != 0)
    return NULL;
  size_t cap = table_size(count);
  if (!cap || count > SIZE_MAX / sizeof(uint32_t) - 1)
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
  c->vslots = calloc(cap, sizeof(Slot));
  if (!c->vocab || !c->offsets || !c->ids || !c->vslots) {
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
    if (n == 1) {
      c->have_byte[*p] = 1;
      c->byte_ids[*p] = ids[i];
    }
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
  }
  free(c->pairs);
  c->pairs = pairs;
  c->pcap = cap;
  c->generation = atomic_fetch_add(&next_generation, 1);
  return 0;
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
static int encode_piece(void *ptr, const unsigned char *p, size_t n,
                        uint32_t *out, size_t capacity, uint64_t hash) {
  BPE *c = ptr;
  if (!c || (!p && n) || (!out && capacity))
    return -1;
  if (!n)
    return 0;
  size_t s = hash & (c->vcap - 1);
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
  if (n > 65536 || !c->pairs)
    return -2;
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

int bpe_piece(void *ptr, const unsigned char *p, size_t n, uint32_t *out,
              size_t capacity) {
  BPE *model = ptr;
  if (!model || (!p && n) || (!out && capacity))
    return -1;
  if (!n)
    return 0;
  uint64_t hash = hash_bytes(p, n);
  if (n > sizeof(recent[0].text) || !model->generation)
    return encode_piece(ptr, p, n, out, capacity, hash);
  CachedPiece *entry = &recent[hash & 4095];
  if (entry->generation == model->generation && entry->length == n &&
      memcmp(entry->text, p, n) == 0) {
    if (entry->count > capacity)
      return -1;
    memcpy(out, entry->ids, entry->count * sizeof(*out));
    return entry->count;
  }
  int count = encode_piece(ptr, p, n, out, capacity, hash);
  if (count > 0 && count <= 8) {
    memcpy(entry->text, p, n);
    memcpy(entry->ids, out, (size_t)count * sizeof(*out));
    entry->generation = model->generation;
    entry->length = (uint8_t)n;
    entry->count = (uint8_t)count;
  }
  return count;
}
