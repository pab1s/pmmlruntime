/* c_smoke.c — C smoke for pmml_runtime.h (Api v2).
 *
 * Scores one Iris row (Petal.Length=1.4, Petal.Width=0.2) and prints
 * predictedValue ("setosa"). Build against the cargo-built library:
 *
 *   cc -Iinclude examples/c_api/c_smoke.c -Ltarget/debug -lpmmlruntime \
 *      -Wl,-rpath,$PWD/target/debug -o /tmp/c_smoke
 *   /tmp/c_smoke bench/pmml/DecisionTreeIris.pmml
 */
#include "pmml_runtime.h"

#include <stdio.h>
#include <stdlib.h>

static void die(PmmlStatus* status, const char* what) {
    fprintf(stderr, "%s failed: [%d] %s\n", what, (int)PmmlGetErrorCode(status),
            PmmlGetErrorMessage(status));
    PmmlReleaseStatus(status);
    exit(1);
}

#define CHECK(expr, what) \
    do {                  \
        PmmlStatus* s_ = (expr); \
        if (s_) die(s_, what);   \
    } while (0)

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "bench/pmml/DecisionTreeIris.pmml";

    const PmmlApi* api = PmmlGetApi(PMML_API_VERSION);
    if (!api) {
        fprintf(stderr, "PmmlGetApi(%u) returned NULL\n", PMML_API_VERSION);
        return 1;
    }

    PmmlEnv* env = NULL;
    CHECK(api->CreateEnv(PMML_LOG_WARNING, "c_smoke", &env), "CreateEnv");

    PmmlSession* sess = NULL;
    CHECK(api->CreateSession(env, path, NULL, &sess), "CreateSession");

    const char* in_names[] = {"Petal.Length", "Petal.Width"};
    PmmlValue in[2];
    in[0].tag = PMML_VALUE_CONTINUOUS;
    in[0].continuous = 1.4;
    in[1].tag = PMML_VALUE_CONTINUOUS;
    in[1].continuous = 0.2;

    const char* out_names[] = {"predictedValue"};
    PmmlValue out[1];
    CHECK(api->Run(sess, NULL, in_names, in, 2, out_names, 1, out), "Run");

    if (out[0].tag == PMML_VALUE_DISCRETE) {
        const char* sym = NULL;
        if (api->SessionGetSymbolString) {
            CHECK(api->SessionGetSymbolString(sess, out[0].discrete, &sym),
                  "SessionGetSymbolString");
        }
        printf("predictedValue=%s\n", sym ? sym : "(unresolved)");
    } else if (out[0].tag == PMML_VALUE_CONTINUOUS) {
        printf("predictedValue=%g\n", out[0].continuous);
    } else {
        printf("predictedValue=Missing\n");
    }

    api->ReleaseSession(sess);
    api->ReleaseEnv(env);
    return 0;
}
