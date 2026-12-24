/* Reassociated + 2-row blocked NEON-intrinsics C baseline for Koopman & Durbin (2000)
 * Univariate Sequential Kalman Filter & Durbin-Koopman (2012) Univariate Smoother.
 *
 * Isolates the effect of explicit 128-bit NEON dot-product reassociation, `restrict`
 * pointer aliasing guarantees, and 2-row register blocking in C against both:
 *   1. Strict IEEE-754 ordered-sum C (`baselines/c/kalman_c.c`)
 *   2. Raw hand-encoded ARM64 NEON machine code (`dist/kalman_arm64`, inline Estrin ln)
 *
 * Compile: clang -O3 -mcpu=native -Wall -Wextra -Werror -o baselines/c/kalman_c_simd baselines/c/kalman_c_simd.c -lm
 */

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define KALMAN_MAGIC 0x31304E414D4C414BULL /* "KALMAN01" little-endian */
#define LOG_2PI 1.83787706640934548356065947281123527972
#define MAX_DIM_PM 4096ULL
#define MAX_DIM_TN 16777216ULL /* 2^24 */
#define F_MIN_VALID 1e-15
#define F_MAX_VALID 1e300
#define V_TOL_DEGEN 1e-12

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
}

static inline uint64_t ticks_to_ns(uint64_t dt, uint64_t frq) {
    if (frq == 1000000000ULL) return dt;
    uint64_t q = dt / frq;
    uint64_t r = dt % frq;
    return q * 1000000000ULL + (r * 1000000000ULL) / frq;
}

static inline double neon_dot(const double *restrict a, const double *restrict b, uint64_t n) {
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    uint64_t j = 0;
    for (; j + 4 <= n; j += 4) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + j), vld1q_f64(b + j));
        acc1 = vfmaq_f64(acc1, vld1q_f64(a + j + 2), vld1q_f64(b + j + 2));
    }
    acc0 = vaddq_f64(acc0, acc1);
    if (j + 2 <= n) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + j), vld1q_f64(b + j));
        j += 2;
    }
    double s = vpaddd_f64(acc0);
    if (j < n) {
        s = fma(a[j], b[j], s);
    }
    return s;
}

typedef struct {
    const double *Z;       /* p x m */
    const double *d;       /* p */
    const double *H;       /* p (diagonal) */
    const double *T_mat;   /* m x m */
    const double *c;       /* m */
    const double *Q_star;  /* m x m */
    const double *a1;      /* m */
    const double *P1;      /* m x m */
} ParamView;

static ParamView bind_params(const double *base, uint64_t p, uint64_t m) {
    ParamView pv;
    uint64_t off = 0;
    pv.Z = base + off;      off += p * m;
    pv.d = base + off;      off += p;
    pv.H = base + off;      off += p;
    pv.T_mat = base + off;  off += m * m;
    pv.c = base + off;      off += m;
    pv.Q_star = base + off; off += m * m;
    pv.a1 = base + off;     off += m;
    pv.P1 = base + off;
    return pv;
}

static double kalman_filter_univariate_simd(
    const double *restrict Y,
    uint64_t T,
    uint64_t p,
    uint64_t m,
    const ParamView *pv,
    int save_history,
    double *restrict a,
    double *restrict P,
    double *restrict g,
    double *restrict K_vec,
    double *restrict a_tmp,
    double *restrict W_mat,
    double *restrict a_pred_hist,
    double *restrict P_pred_hist,
    double *restrict a_filt_out,
    double *restrict v_out,
    double *restrict F_out,
    double *restrict Finv_hist,
    double *restrict K_hist,
    uint64_t *n_obs_out
) {
    const uint64_t mm = m * m;
    const double *restrict Z = pv->Z;
    const double *restrict d = pv->d;
    const double *restrict H = pv->H;
    const double *restrict T_mat = pv->T_mat;
    const double *restrict c_vec = pv->c;
    const double *restrict Q_star = pv->Q_star;

    memcpy(a, pv->a1, m * sizeof(double));
    memcpy(P, pv->P1, mm * sizeof(double));

    double loglik = 0.0;
    uint64_t n_obs = 0;

    for (uint64_t t = 0; t < T; ++t) {
        if (save_history) {
            memcpy(a_pred_hist + t * m, a, m * sizeof(double));
            memcpy(P_pred_hist + t * mm, P, mm * sizeof(double));
        }

        const double *yt = Y + t * p;
        for (uint64_t i = 0; i < p; ++i) {
            double y_ti = yt[i];
            if (isnan(y_ti)) {
                if (save_history) {
                    v_out[t * p + i] = 0.0;
                    F_out[t * p + i] = 0.0;
                    Finv_hist[t * p + i] = 0.0;
                    memset(K_hist + (t * p + i) * m, 0, m * sizeof(double));
                }
                continue;
            }

            const double *restrict zi = Z + i * m;
            double v = y_ti - d[i] - neon_dot(zi, a, m);

            /* 2-row shared-z_i NEON g = P * z_i and F = H[i] + z_i^T g */
            double F = H[i];
            uint64_t r = 0;
            for (; r + 2 <= m; r += 2) {
                const double *restrict P0 = P + r * m;
                const double *restrict P1 = P + (r + 1) * m;
                float64x2_t acc0 = vdupq_n_f64(0.0);
                float64x2_t acc1 = vdupq_n_f64(0.0);
                uint64_t c = 0;
                for (; c + 2 <= m; c += 2) {
                    float64x2_t zv = vld1q_f64(zi + c);
                    acc0 = vfmaq_f64(acc0, vld1q_f64(P0 + c), zv);
                    acc1 = vfmaq_f64(acc1, vld1q_f64(P1 + c), zv);
                }
                double s0 = vpaddd_f64(acc0);
                double s1 = vpaddd_f64(acc1);
                if (c < m) {
                    s0 = fma(P0[c], zi[c], s0);
                    s1 = fma(P1[c], zi[c], s1);
                }
                g[r] = s0;
                g[r + 1] = s1;
                F = fma(zi[r], s0, F);
                F = fma(zi[r + 1], s1, F);
            }
            if (r < m) {
                double s0 = neon_dot(P + r * m, zi, m);
                g[r] = s0;
                F = fma(zi[r], s0, F);
            }

            if (!(F > 0.0) || !isfinite(F) || F >= F_MAX_VALID) {
                if (n_obs_out) *n_obs_out = n_obs;
                return -INFINITY;
            }
            if (F < F_MIN_VALID) {
                if (!(fabs(v) <= V_TOL_DEGEN)) {
                    if (n_obs_out) *n_obs_out = n_obs;
                    return -INFINITY;
                }
                if (save_history) {
                    v_out[t * p + i] = v;
                    F_out[t * p + i] = 0.0;
                    Finv_hist[t * p + i] = 0.0;
                    memset(K_hist + (t * p + i) * m, 0, m * sizeof(double));
                }
                continue;
            }

            double Finv = 1.0 / F;
            loglik += -0.5 * (LOG_2PI + log(F) + v * v * Finv);
            n_obs++;

            /* Fused NEON K = g * Finv and a += K * v */
            float64x2_t vfinv = vdupq_n_f64(Finv);
            float64x2_t vv = vdupq_n_f64(v);
            uint64_t j = 0;
            for (; j + 2 <= m; j += 2) {
                float64x2_t kv = vmulq_f64(vld1q_f64(g + j), vfinv);
                vst1q_f64(K_vec + j, kv);
                vst1q_f64(a + j, vfmaq_f64(vld1q_f64(a + j), kv, vv));
            }
            if (j < m) {
                double kr = g[j] * Finv;
                K_vec[j] = kr;
                a[j] = fma(kr, v, a[j]);
            }

            /* 2-row shared-g NEON rank-1 downdate: P -= K * g^T */
            r = 0;
            for (; r + 2 <= m; r += 2) {
                float64x2_t k0 = vdupq_n_f64(K_vec[r]);
                float64x2_t k1 = vdupq_n_f64(K_vec[r + 1]);
                double *restrict P0 = P + r * m;
                double *restrict P1 = P + (r + 1) * m;
                uint64_t c = 0;
                for (; c + 4 <= m; c += 4) {
                    float64x2_t g0 = vld1q_f64(g + c);
                    float64x2_t g1 = vld1q_f64(g + c + 2);
                    vst1q_f64(P0 + c, vfmsq_f64(vld1q_f64(P0 + c), g0, k0));
                    vst1q_f64(P0 + c + 2, vfmsq_f64(vld1q_f64(P0 + c + 2), g1, k0));
                    vst1q_f64(P1 + c, vfmsq_f64(vld1q_f64(P1 + c), g0, k1));
                    vst1q_f64(P1 + c + 2, vfmsq_f64(vld1q_f64(P1 + c + 2), g1, k1));
                }
                for (; c + 2 <= m; c += 2) {
                    float64x2_t g0 = vld1q_f64(g + c);
                    vst1q_f64(P0 + c, vfmsq_f64(vld1q_f64(P0 + c), g0, k0));
                    vst1q_f64(P1 + c, vfmsq_f64(vld1q_f64(P1 + c), g0, k1));
                }
                if (c < m) {
                    P0[c] -= K_vec[r] * g[c];
                    P1[c] -= K_vec[r + 1] * g[c];
                }
            }
            if (r < m) {
                float64x2_t k0 = vdupq_n_f64(K_vec[r]);
                double *restrict P0 = P + r * m;
                uint64_t c = 0;
                for (; c + 2 <= m; c += 2) {
                    vst1q_f64(P0 + c, vfmsq_f64(vld1q_f64(P0 + c), vld1q_f64(g + c), k0));
                }
                if (c < m) {
                    P0[c] -= K_vec[r] * g[c];
                }
            }

            if (save_history) {
                v_out[t * p + i] = v;
                F_out[t * p + i] = F;
                Finv_hist[t * p + i] = Finv;
                memcpy(K_hist + (t * p + i) * m, K_vec, m * sizeof(double));
            }
        }

        if (save_history) {
            memcpy(a_filt_out + t * m, a, m * sizeof(double));
        }

        if (t + 1 < T) {
            /* a_next = T_mat * a + c */
            for (uint64_t r = 0; r < m; ++r) {
                a_tmp[r] = c_vec[r] + neon_dot(T_mat + r * m, a, m);
            }
            memcpy(a, a_tmp, m * sizeof(double));

            /* 2-row x 4-col register-blocked NEON W = T_mat * P */
            uint64_t r = 0;
            for (; r + 2 <= m; r += 2) {
                const double *restrict T0 = T_mat + r * m;
                const double *restrict T1 = T_mat + (r + 1) * m;
                double *restrict W0 = W_mat + r * m;
                double *restrict W1 = W_mat + (r + 1) * m;
                uint64_t c = 0;
                for (; c + 4 <= m; c += 4) {
                    float64x2_t w00 = vdupq_n_f64(0.0);
                    float64x2_t w01 = vdupq_n_f64(0.0);
                    float64x2_t w10 = vdupq_n_f64(0.0);
                    float64x2_t w11 = vdupq_n_f64(0.0);
                    for (uint64_t k = 0; k < m; ++k) {
                        float64x2_t t0k = vdupq_n_f64(T0[k]);
                        float64x2_t t1k = vdupq_n_f64(T1[k]);
                        const double *restrict Pk = P + k * m + c;
                        float64x2_t p0 = vld1q_f64(Pk);
                        float64x2_t p1 = vld1q_f64(Pk + 2);
                        w00 = vfmaq_f64(w00, t0k, p0);
                        w01 = vfmaq_f64(w01, t0k, p1);
                        w10 = vfmaq_f64(w10, t1k, p0);
                        w11 = vfmaq_f64(w11, t1k, p1);
                    }
                    vst1q_f64(W0 + c, w00);
                    vst1q_f64(W0 + c + 2, w01);
                    vst1q_f64(W1 + c, w10);
                    vst1q_f64(W1 + c + 2, w11);
                }
                for (; c + 2 <= m; c += 2) {
                    float64x2_t w00 = vdupq_n_f64(0.0);
                    float64x2_t w10 = vdupq_n_f64(0.0);
                    for (uint64_t k = 0; k < m; ++k) {
                        float64x2_t t0k = vdupq_n_f64(T0[k]);
                        float64x2_t t1k = vdupq_n_f64(T1[k]);
                        float64x2_t p0 = vld1q_f64(P + k * m + c);
                        w00 = vfmaq_f64(w00, t0k, p0);
                        w10 = vfmaq_f64(w10, t1k, p0);
                    }
                    vst1q_f64(W0 + c, w00);
                    vst1q_f64(W1 + c, w10);
                }
                if (c < m) {
                    double s0 = 0.0, s1 = 0.0;
                    for (uint64_t k = 0; k < m; ++k) {
                        double pkc = P[k * m + c];
                        s0 = fma(T0[k], pkc, s0);
                        s1 = fma(T1[k], pkc, s1);
                    }
                    W0[c] = s0;
                    W1[c] = s1;
                }
            }
            if (r < m) {
                const double *restrict T0 = T_mat + r * m;
                double *restrict W0 = W_mat + r * m;
                uint64_t c = 0;
                for (; c + 2 <= m; c += 2) {
                    float64x2_t w00 = vdupq_n_f64(0.0);
                    for (uint64_t k = 0; k < m; ++k) {
                        w00 = vfmaq_f64(w00, vdupq_n_f64(T0[k]), vld1q_f64(P + k * m + c));
                    }
                    vst1q_f64(W0 + c, w00);
                }
                if (c < m) {
                    double s0 = 0.0;
                    for (uint64_t k = 0; k < m; ++k) {
                        s0 = fma(T0[k], P[k * m + c], s0);
                    }
                    W0[c] = s0;
                }
            }

            /* Dual-j shared-W symmetric NEON P_next = W * T^T + Q_star */
            for (uint64_t ri = 0; ri < m; ++ri) {
                const double *restrict Wr = W_mat + ri * m;
                const double *restrict Qr = Q_star + ri * m;
                double *restrict Pr = P + ri * m;
                uint64_t j = ri;
                for (; j + 2 <= m; j += 2) {
                    const double *restrict Tj0 = T_mat + j * m;
                    const double *restrict Tj1 = T_mat + (j + 1) * m;
                    float64x2_t acc0 = vdupq_n_f64(0.0);
                    float64x2_t acc1 = vdupq_n_f64(0.0);
                    uint64_t k = 0;
                    for (; k + 4 <= m; k += 4) {
                        float64x2_t w0 = vld1q_f64(Wr + k);
                        float64x2_t w1 = vld1q_f64(Wr + k + 2);
                        acc0 = vfmaq_f64(acc0, w0, vld1q_f64(Tj0 + k));
                        acc1 = vfmaq_f64(acc1, w0, vld1q_f64(Tj1 + k));
                        acc0 = vfmaq_f64(acc0, w1, vld1q_f64(Tj0 + k + 2));
                        acc1 = vfmaq_f64(acc1, w1, vld1q_f64(Tj1 + k + 2));
                    }
                    for (; k + 2 <= m; k += 2) {
                        float64x2_t w0 = vld1q_f64(Wr + k);
                        acc0 = vfmaq_f64(acc0, w0, vld1q_f64(Tj0 + k));
                        acc1 = vfmaq_f64(acc1, w0, vld1q_f64(Tj1 + k));
                    }
                    double s0 = vpaddd_f64(acc0);
                    double s1 = vpaddd_f64(acc1);
                    if (k < m) {
                        s0 = fma(Wr[k], Tj0[k], s0);
                        s1 = fma(Wr[k], Tj1[k], s1);
                    }
                    s0 += Qr[j];
                    s1 += Qr[j + 1];
                    Pr[j] = s0;
                    Pr[j + 1] = s1;
                    P[j * m + ri] = s0;
                    P[(j + 1) * m + ri] = s1;
                }
                if (j < m) {
                    double s0 = neon_dot(Wr, T_mat + j * m, m) + Qr[j];
                    Pr[j] = s0;
                    P[j * m + ri] = s0;
                }
            }
        }
    }

    if (n_obs_out) *n_obs_out = n_obs;
    return loglik;
}

static void kalman_smoother_univariate_simd(
    uint64_t T,
    uint64_t p,
    uint64_t m,
    const ParamView *pv,
    const double *restrict a_pred_hist,
    const double *restrict P_pred_hist,
    const double *restrict v_out,
    const double *restrict Finv_hist,
    const double *restrict K_hist,
    double *restrict a_smooth_out,
    double *restrict r_vec,
    double *restrict r_tmp
) {
    const uint64_t mm = m * m;
    const double *restrict Z = pv->Z;
    const double *restrict T_mat = pv->T_mat;
    memset(r_vec, 0, m * sizeof(double));

    for (uint64_t step = 0; step < T; ++step) {
        uint64_t t = T - 1 - step;

        if (step > 0) {
            memset(r_tmp, 0, m * sizeof(double));
            for (uint64_t k = 0; k < m; ++k) {
                float64x2_t rk = vdupq_n_f64(r_vec[k]);
                const double *restrict Tk = T_mat + k * m;
                uint64_t c = 0;
                for (; c + 2 <= m; c += 2) {
                    vst1q_f64(r_tmp + c, vfmaq_f64(vld1q_f64(r_tmp + c), vld1q_f64(Tk + c), rk));
                }
                if (c < m) {
                    r_tmp[c] = fma(r_vec[k], Tk[c], r_tmp[c]);
                }
            }
            memcpy(r_vec, r_tmp, m * sizeof(double));
        }

        for (uint64_t rev = 0; rev < p; ++rev) {
            uint64_t i = p - 1 - rev;
            double Finv = Finv_hist[t * p + i];
            if (Finv == 0.0) continue;

            const double *restrict Ki = K_hist + (t * p + i) * m;
            const double *restrict zi = Z + i * m;
            double e = v_out[t * p + i] * Finv - neon_dot(Ki, r_vec, m);
            float64x2_t ev = vdupq_n_f64(e);
            uint64_t j = 0;
            for (; j + 2 <= m; j += 2) {
                vst1q_f64(r_vec + j, vfmaq_f64(vld1q_f64(r_vec + j), vld1q_f64(zi + j), ev));
            }
            if (j < m) {
                r_vec[j] = fma(e, zi[j], r_vec[j]);
            }
        }

        const double *restrict a_t0 = a_pred_hist + t * m;
        const double *restrict P_t0 = P_pred_hist + t * mm;
        double *restrict a_sm = a_smooth_out + t * m;
        for (uint64_t r = 0; r < m; ++r) {
            a_sm[r] = a_t0[r] + neon_dot(P_t0 + r * m, r_vec, m);
        }
    }
}

static int write_all(const char *path, const void *buf, size_t len) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -1;
    const uint8_t *ptr = (const uint8_t *)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t n = write(fd, ptr, rem);
        if (n <= 0) {
            close(fd);
            return -1;
        }
        ptr += (size_t)n;
        rem -= (size_t)n;
    }
    close(fd);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input.bin> <output.bin>\n", argv[0]);
        return 1;
    }

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        perror("open input");
        return 2;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) {
        close(fd);
        return 2;
    }
    size_t fsize = (size_t)st.st_size;
    void *mapped = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return 3;

    const uint64_t *hdr = (const uint64_t *)mapped;
    if (hdr[0] != KALMAN_MAGIC) {
        fprintf(stderr, "Invalid magic\n");
        munmap(mapped, fsize);
        return 2;
    }
    uint64_t T = hdr[1];
    uint64_t p = hdr[2];
    uint64_t m = hdr[3];
    uint64_t mode = hdr[4];
    uint64_t n_evals = hdr[5];

    if (T == 0 || p == 0 || m == 0 || n_evals == 0 ||
        T > MAX_DIM_TN || n_evals > MAX_DIM_TN ||
        p > MAX_DIM_PM || m > MAX_DIM_PM ||
        mode > 1 || (mode == 0 && n_evals != 1)) {
        fprintf(stderr, "Invalid header dimensions or mode\n");
        munmap(mapped, fsize);
        return 2;
    }

    uint64_t param_doubles = p * m + 2 * p + 2 * m + 3 * m * m;
    uint64_t total_doubles = 0;
    uint64_t payload_bytes = 0;
    uint64_t expected = 0;
    if (__builtin_mul_overflow(T, p, &total_doubles) ||
        __builtin_mul_overflow(n_evals, param_doubles, &payload_bytes) ||
        __builtin_add_overflow(total_doubles, payload_bytes, &total_doubles) ||
        __builtin_mul_overflow(total_doubles, (uint64_t)sizeof(double), &payload_bytes) ||
        __builtin_add_overflow(payload_bytes, 64ULL, &expected) ||
        fsize < (size_t)expected) {
        fprintf(stderr, "Truncated or overflowing input file\n");
        munmap(mapped, fsize);
        return 2;
    }

    const double *Y = (const double *)((const uint8_t *)mapped + 64);
    const double *params_base = Y + T * p;

    double *a = (double *)calloc(m, sizeof(double));
    double *P = (double *)calloc(m * m, sizeof(double));
    double *g = (double *)calloc(m, sizeof(double));
    double *K_vec = (double *)calloc(m, sizeof(double));
    double *a_tmp = (double *)calloc(m, sizeof(double));
    double *W_mat = (double *)calloc(m * m, sizeof(double));
    if (!a || !P || !g || !K_vec || !a_tmp || !W_mat) {
        munmap(mapped, fsize);
        return 3;
    }

    uint64_t frq = read_cntfrq();

    if (mode == 0) {
        size_t out_doubles = 2 * (size_t)T * (size_t)m + 2 * (size_t)T * (size_t)p;
        size_t out_bytes = 48 + out_doubles * sizeof(double);
        uint8_t *out_buf = (uint8_t *)calloc(1, out_bytes);
        double *a_pred_hist = (double *)calloc((size_t)T * (size_t)m, sizeof(double));
        double *P_pred_hist = (double *)calloc((size_t)T * (size_t)m * (size_t)m, sizeof(double));
        double *Finv_hist = (double *)calloc((size_t)T * (size_t)p, sizeof(double));
        double *K_hist = (double *)calloc((size_t)T * (size_t)p * (size_t)m, sizeof(double));
        double *r_vec = (double *)calloc(m, sizeof(double));
        double *r_tmp = (double *)calloc(m, sizeof(double));
        if (!out_buf || !a_pred_hist || !P_pred_hist || !Finv_hist || !K_hist || !r_vec || !r_tmp) {
            munmap(mapped, fsize);
            return 3;
        }
        double *a_filt_out = (double *)(out_buf + 48);
        double *a_smooth_out = a_filt_out + T * m;
        double *v_out = a_smooth_out + T * m;
        double *F_out = v_out + T * p;

        ParamView pv = bind_params(params_base, p, m);
        uint64_t n_obs = 0;

        uint64_t t0 = read_cntvct();
        double ll = kalman_filter_univariate_simd(
            Y, T, p, m, &pv, 1,
            a, P, g, K_vec, a_tmp, W_mat,
            a_pred_hist, P_pred_hist, a_filt_out, v_out, F_out, Finv_hist, K_hist, &n_obs
        );
        if (isfinite(ll)) {
            kalman_smoother_univariate_simd(
                T, p, m, &pv, a_pred_hist, P_pred_hist, v_out, Finv_hist, K_hist,
                a_smooth_out, r_vec, r_tmp
            );
        }
        uint64_t t1 = read_cntvct();
        uint64_t ns = ticks_to_ns(t1 - t0, frq);

        memcpy(out_buf, &ll, sizeof(double));
        uint64_t *ohdr = (uint64_t *)out_buf;
        ohdr[1] = n_obs;
        ohdr[2] = T;
        ohdr[3] = p;
        ohdr[4] = m;
        ohdr[5] = ns;

        if (write_all(argv[2], out_buf, out_bytes) != 0) return 4;
        printf("loglik=%.9f\nn_obs=%llu\ncompute_ns=%llu\n",
               ll, (unsigned long long)n_obs, (unsigned long long)ns);

        free(out_buf);
        free(a_pred_hist);
        free(P_pred_hist);
        free(Finv_hist);
        free(K_hist);
        free(r_vec);
        free(r_tmp);
    } else {
        size_t out_bytes = 32 + (size_t)n_evals * sizeof(double);
        uint8_t *out_buf = (uint8_t *)calloc(1, out_bytes);
        if (!out_buf) {
            munmap(mapped, fsize);
            return 3;
        }
        double *ll_out = (double *)(out_buf + 32);

        uint64_t t0 = read_cntvct();
        for (uint64_t e = 0; e < n_evals; ++e) {
            ParamView pv = bind_params(params_base + e * param_doubles, p, m);
            ll_out[e] = kalman_filter_univariate_simd(
                Y, T, p, m, &pv, 0,
                a, P, g, K_vec, a_tmp, W_mat,
                NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
            );
        }
        uint64_t t1 = read_cntvct();
        uint64_t ns = ticks_to_ns(t1 - t0, frq);

        uint64_t *ohdr = (uint64_t *)out_buf;
        ohdr[0] = n_evals;
        ohdr[1] = T;
        ohdr[2] = p;
        ohdr[3] = ns;

        if (write_all(argv[2], out_buf, out_bytes) != 0) return 4;
        printf("evals=%llu\nloglik0=%.9f\ncompute_ns=%llu\n",
               (unsigned long long)n_evals, ll_out[0], (unsigned long long)ns);

        free(out_buf);
    }

    free(a);
    free(P);
    free(g);
    free(K_vec);
    free(a_tmp);
    free(W_mat);
    munmap(mapped, fsize);
    return 0;
}
