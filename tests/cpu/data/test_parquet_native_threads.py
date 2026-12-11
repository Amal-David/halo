"""The native decoder must never publish pages after thread startup fails."""

import subprocess
from pathlib import Path

import pytest


@pytest.mark.cpu
def test_native_page_worker_failures(tmp_path):
    source = Path(__file__).resolve().parents[3] / "halo/data/preprocessed/parquet_native"
    harness = tmp_path / "worker_faults.c"
    harness.write_text(
        r"""
#include <pthread.h>
#include <stdlib.h>
#include <errno.h>
#include <assert.h>
#include <string.h>

static int creates, fail_create, allocations, fail_allocation, fail_join;
static int test_create(pthread_t *t, const pthread_attr_t *a, void *(*f)(void *), void *p) {
    if (++creates == fail_create) return EAGAIN;
    return pthread_create(t, a, f, p);
}
static int test_join(pthread_t t, void **p) {
    int rc = pthread_join(t, p);
    return fail_join ? EINVAL : rc;
}
static void *test_malloc(size_t n) {
    if (++allocations == fail_allocation) return NULL;
    return malloc(n);
}
#define pthread_create test_create
#define pthread_join test_join
#define malloc test_malloc
#include "parquet_pages_native.c"
#undef malloc

int main(int argc, char **argv) {
    const uint8_t bytes[] = {2, 0, 0, 0, 2, 1, 1, 0, 0, 0, 'x'};
    PPQInput input[] = {{bytes, sizeof(bytes), 1}, {bytes, sizeof(bytes), 1}};
    if (argc > 1 && !strcmp(argv[1], "join")) {
        fail_join = 1;
        ppq_decode_plain_pages_contiguous(input, 1, 1);
        return 0;
    }
    void *ok = ppq_decode_plain_pages_contiguous(input, 1, 1);
    assert(ok && ppq_contiguous_rows(ok) == 1);
    assert(((const char *)ppq_contiguous_values_ptr(ok))[0] == 'x');
    ppq_free_contiguous(ok);
    creates = 0; fail_create = 1;
    assert(!ppq_decode_plain_pages_contiguous(input, 1, 1));
    creates = 0; fail_create = 2;
    assert(!ppq_decode_plain_pages_contiguous(input, 1, 1));
    creates = 0; fail_create = 2;
    assert(!ppq_decode_plain_pages(input, 2, 2));
    creates = 0; fail_create = 1;
    assert(!ppq_decode_plain_pages(input, 1, 1));
    fail_create = 0; allocations = 0; fail_allocation = 4;
    assert(!ppq_decode_plain_pages_contiguous(input, 1, 1));
    return 0;
}
"""
    )
    binary = tmp_path / "worker_faults"
    subprocess.run(["cc", "-std=c11", "-pthread", "-I", str(source), str(harness), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True, cwd=tmp_path)
    assert subprocess.run([str(binary), "join"], capture_output=True, cwd=tmp_path).returncode != 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
