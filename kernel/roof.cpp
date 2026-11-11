#include <immintrin.h>
#include <omp.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

static double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static float read_sum(const float * p, size_t n)
{
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps();
    __m256 a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps();
    __m256 a7 = _mm256_setzero_ps();
    for (size_t i = 0; i + 64 <= n; i += 64) {
        a0 = _mm256_add_ps(a0, _mm256_load_ps(p + i));
        a1 = _mm256_add_ps(a1, _mm256_load_ps(p + i + 8));
        a2 = _mm256_add_ps(a2, _mm256_load_ps(p + i + 16));
        a3 = _mm256_add_ps(a3, _mm256_load_ps(p + i + 24));
        a4 = _mm256_add_ps(a4, _mm256_load_ps(p + i + 32));
        a5 = _mm256_add_ps(a5, _mm256_load_ps(p + i + 40));
        a6 = _mm256_add_ps(a6, _mm256_load_ps(p + i + 48));
        a7 = _mm256_add_ps(a7, _mm256_load_ps(p + i + 56));
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)),
                             _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(a6, a7)));
    float out[8];
    _mm256_storeu_ps(out, s);
    return out[0] + out[1] + out[2] + out[3] + out[4] + out[5] + out[6] + out[7];
}

int main(int argc, char ** argv)
{
    std::string test = "read";
    size_t bytes = 1 << 20;
    int threads = 4;
    double total = 4.0 * (1 << 30);
    long iters = 200000000;

    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        const char * val = argv[i + 1];
        if (key == "--test") {
            test = val;
        } else if (key == "--bytes") {
            bytes = (size_t) atoll(val);
        } else if (key == "--threads") {
            threads = atoi(val);
        } else if (key == "--total") {
            total = atof(val);
        } else if (key == "--iters") {
            iters = atol(val);
        } else {
            fprintf(stderr, "unknown option %s\n", key.c_str());
            return 1;
        }
    }

    double t0 = 0.0;
    double t1 = 0.0;
    double sink = 0.0;

    if (test == "read") {
        const size_t n = (bytes / sizeof(float)) & ~(size_t) 63;
        const long passes = (long) (total / (double) (n * sizeof(float))) + 1;
        #pragma omp parallel num_threads(threads) reduction(+ : sink)
        {
            float * buf = (float *) aligned_alloc(64, n * sizeof(float));
            for (size_t i = 0; i < n; i++) {
                buf[i] = 1.0f;
            }
            float local = 0.0f;
            for (int w = 0; w < 3; w++) {
                local += read_sum(buf, n);
            }
            #pragma omp barrier
            #pragma omp master
            t0 = now();
            #pragma omp barrier
            for (long p = 0; p < passes; p++) {
                __asm__ __volatile__("" : : "r"(buf) : "memory");
                local += read_sum(buf, n);
            }
            #pragma omp barrier
            #pragma omp master
            t1 = now();
            sink += local;
            free(buf);
        }
        const double moved = (double) threads * passes * n * sizeof(float);
        printf("{\"test\": \"read\", \"threads\": %d, \"bytes_per_thread\": %zu, \"passes\": %ld, \"seconds\": %.6f, "
               "\"gbs\": %.4f, \"sink\": %.6g}\n", threads, n * sizeof(float), passes, t1 - t0, moved / (t1 - t0) / 1e9, sink);
    } else if (test == "fma") {
        #pragma omp parallel num_threads(threads) reduction(+ : sink)
        {
            const float seed = 1.0f + omp_get_thread_num() * 1e-7f;
            __m256 x0 = _mm256_set1_ps(seed);
            __m256 x1 = _mm256_set1_ps(seed + 1e-6f);
            __m256 x2 = _mm256_set1_ps(seed + 2e-6f);
            __m256 x3 = _mm256_set1_ps(seed + 3e-6f);
            __m256 x4 = _mm256_set1_ps(seed + 4e-6f);
            __m256 x5 = _mm256_set1_ps(seed + 5e-6f);
            __m256 x6 = _mm256_set1_ps(seed + 6e-6f);
            __m256 x7 = _mm256_set1_ps(seed + 7e-6f);
            __m256 x8 = _mm256_set1_ps(seed + 8e-6f);
            __m256 x9 = _mm256_set1_ps(seed + 9e-6f);
            const __m256 m = _mm256_set1_ps(0.9999999f);
            const __m256 a = _mm256_set1_ps(1e-7f);
            #pragma omp barrier
            #pragma omp master
            t0 = now();
            #pragma omp barrier
            for (long i = 0; i < iters; i++) {
                x0 = _mm256_fmadd_ps(x0, m, a);
                x1 = _mm256_fmadd_ps(x1, m, a);
                x2 = _mm256_fmadd_ps(x2, m, a);
                x3 = _mm256_fmadd_ps(x3, m, a);
                x4 = _mm256_fmadd_ps(x4, m, a);
                x5 = _mm256_fmadd_ps(x5, m, a);
                x6 = _mm256_fmadd_ps(x6, m, a);
                x7 = _mm256_fmadd_ps(x7, m, a);
                x8 = _mm256_fmadd_ps(x8, m, a);
                x9 = _mm256_fmadd_ps(x9, m, a);
            }
            #pragma omp barrier
            #pragma omp master
            t1 = now();
            __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3)),
                                     _mm256_add_ps(_mm256_add_ps(x4, x5), _mm256_add_ps(_mm256_add_ps(x6, x7), _mm256_add_ps(x8, x9))));
            float out[8];
            _mm256_storeu_ps(out, s);
            sink += out[0];
        }
        const double flops = (double) threads * iters * 10 * 8 * 2;
        printf("{\"test\": \"fma\", \"threads\": %d, \"iters\": %ld, \"seconds\": %.6f, \"gflops\": %.4f, \"sink\": %.6g}\n",
               threads, iters, t1 - t0, flops / (t1 - t0) / 1e9, sink);
    } else {
        fprintf(stderr, "unknown test %s\n", test.c_str());
        return 1;
    }
    return 0;
}
