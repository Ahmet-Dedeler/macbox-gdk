#!/bin/sh
# Exercise the bridge's actual first-use switch concurrently under TSan.
set -eu
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-residency-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/probe.c" <<'EOF'
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
EOF
awk '
    /^static int eager_residency_commit_on\(void\)/ { copy = 1 }
    copy { print }
    copy && /^}/ { found = 1; exit }
    END { if (!found) exit 1 }
' tools/macos/metal-bridge.sh >> "$tmp/probe.c"
cat >> "$tmp/probe.c" <<'EOF'
static _Atomic int ready, start, failed;
static int expected;
static void *worker(void *unused) {
    (void)unused;
    atomic_fetch_add(&ready, 1);
    while (!atomic_load(&start)) { }
    if (eager_residency_commit_on() != expected) atomic_store(&failed, 1);
    return NULL;
}
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    expected = atoi(argv[1]);
    pthread_t threads[32];
    for (int i = 0; i < 32; ++i)
        if (pthread_create(&threads[i], NULL, worker, NULL)) return 2;
    while (atomic_load(&ready) != 32) { }
    atomic_store(&start, 1);
    for (int i = 0; i < 32; ++i) pthread_join(threads[i], NULL);
    return atomic_load(&failed);
}
EOF
xcrun clang -O1 -g -fblocks -fsanitize=thread "$tmp/probe.c" -o "$tmp/probe"
export TSAN_OPTIONS=halt_on_error=1
env -u MACBOX_METAL_EAGER_RESIDENCY_COMMIT "$tmp/probe" 1
MACBOX_METAL_EAGER_RESIDENCY_COMMIT=0 "$tmp/probe" 0
MACBOX_METAL_EAGER_RESIDENCY_COMMIT=1 "$tmp/probe" 1
echo 'eager residency switch: concurrent initialization passed'
