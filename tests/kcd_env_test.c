/* SPDX-License-Identifier: MIT */
#include "lggpu_kcd_launch.h"

#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#define TEST_THREADS 8

struct thread_result {
    int value;
};

static void* worker(void* arg) {
    struct thread_result* r = (struct thread_result*)arg;
    r->value = lggpu_kcd_async_mode() ? 1 : 0;
    return NULL;
}

static int child_check(bool set_env, const char* value, bool expected) {
    if (set_env) {
        if (setenv("LGGPU_KCD_ASYNC", value, 1) != 0) return 1;
    } else {
        if (unsetenv("LGGPU_KCD_ASYNC") != 0) return 1;
    }

    pthread_t tids[TEST_THREADS];
    struct thread_result results[TEST_THREADS];
    memset(results, 0, sizeof(results));
    for (int i = 0; i < TEST_THREADS; ++i) {
        if (pthread_create(&tids[i], NULL, worker, &results[i]) != 0) return 1;
    }
    for (int i = 0; i < TEST_THREADS; ++i) pthread_join(tids[i], NULL);
    for (int i = 0; i < TEST_THREADS; ++i) {
        const int want = expected ? 1 : 0;
        if (results[i].value != want) {
            fprintf(stderr,
                    "FAIL: env presence=%d expected=%d got=%d (thread %d)\n",
                    set_env, want, results[i].value, i);
            return 1;
        }
    }

    /* The cache was sampled by the first calls above; later env changes must
     * not change the answer. */
    if (set_env) {
        if (unsetenv("LGGPU_KCD_ASYNC") != 0) return 1;
    } else {
        if (setenv("LGGPU_KCD_ASYNC", "1", 1) != 0) return 1;
    }
    const int want = expected ? 1 : 0;
    if ((lggpu_kcd_async_mode() ? 1 : 0) != want) {
        fprintf(stderr, "FAIL: env cache changed after first use (presence was %d)\n",
                set_env);
        return 1;
    }
    return 0;
}

static int run_case(const char* name, bool set_env, const char* value, bool expected) {
    fflush(NULL);
    const pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return 1;
    }
    if (pid == 0) {
        const int rc = child_check(set_env, value, expected);
        fflush(NULL);
        _exit(rc);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        perror("waitpid");
        return 1;
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        printf("PASS: %s\n", name);
        return 0;
    }
    fprintf(stderr, "FAIL: %s (status=0x%x)\n", name, status);
    return 1;
}

int main(void) {
    int rc = 0;
    rc |= run_case("unset", false, NULL, false);
    rc |= run_case("presence=1", true, "1", true);
    rc |= run_case("presence=0", true, "0", true);
    int open_err = 0;
    if (lggpu_kcd_launch_open_node("/nonexistent_lggpu_kcd_node_test", 0, &open_err) != -1 ||
        open_err != ENOENT) {
        fprintf(stderr, "FAIL: open_node missing node expected -1/ENOENT, got err=%d\n", open_err);
        rc |= 1;
    }
    printf("kcd_env_test: %s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
