/* Matched-algorithm C baseline for Koopman & Durbin (2000) Univariate Sequential
 * Kalman Filter & Durbin-Koopman (2012) Univariate Smoother.
 *
 * Implements the EXACT same binary format ("KALMAN01"), EXACT same univariate
 * sequential update equations (zero matrix inversion), EXACT same symmetric
 * prediction GEMM (W = T*P, P_next = W*T^T + Q*), and EXACT same CNTVCT_EL0
 * hardware nanosecond compute timer as dist/kalman_arm64.
 *
 * Compile: clang -O3 -mcpu=native -Wall -Wextra -o baselines/c/kalman_c baselines/c/kalman_c.c -lm
 */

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

/* Forward filter only (mode 1) or forward filter storing history for smoother (mode 0). */
static double kalman_filter_univariate(
    const double *Y,
    uint64_t T,
    uint64_t p,
    uint64_t m,
    const ParamView *pv,
    int save_history,
    /* Scratch buffers (caller-allocated, reused across evals) */
    double *a,          /* m */
    double *P,          /* m * m */
    double *g,          /* m */
    double *K_vec,      /* m */
    double *a_tmp,      /* m */
    double *W_mat,      /* m * m */
    /* Optional history/output buffers (NULL when !save_history) */
    double *a_pred_hist,/* T * m */
    double *P_pred_hist,/* T * m * m */
    double *a_filt_out, /* T * m */
    double *v_out,      /* T * p */
    double *F_out,      /* T * p */
    double *Finv_hist,  /* T * p */
    double *K_hist,     /* T * p * m */
    uint64_t *n_obs_out
) {
    const uint64_t mm = m * m;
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

            const double *zi = pv->Z + i * m;

            /* v = y - d[i] - z_i^T a */
            double za = 0.0;
            for (uint64_t j = 0; j < m; ++j) {
                za += zi[j] * a[j];
            }
            double v = y_ti - pv->d[i] - za;

            /* g = P * z_i and F = z_i^T * g + H[i] */
            double F = pv->H[i];
            for (uint64_t r = 0; r < m; ++r) {
                const double *Pr = P + r * m;
                double s = 0.0;
                for (uint64_t c = 0; c < m; ++c) {
                    s += Pr[c] * zi[c];
                }
                g[r] = s;
                F += zi[r] * s;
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

            {
                double Finv = 1.0 / F;
                loglik += -0.5 * (LOG_2PI + log(F) + v * v * Finv);
                n_obs++;

                for (uint64_t r = 0; r < m; ++r) {
                    double kr = g[r] * Finv;
                    K_vec[r] = kr;
                    a[r] += kr * v;
                }

                /* Rank-1 covariance downdate: P = P - K * g^T */
                for (uint64_t r = 0; r < m; ++r) {
                    double kr = K_vec[r];
                    double *Pr = P + r * m;
                    for (uint64_t c = 0; c < m; ++c) {
                        Pr[c] -= kr * g[c];
                    }
                }

                if (save_history) {
                    v_out[t * p + i] = v;
                    F_out[t * p + i] = F;
                    Finv_hist[t * p + i] = Finv;
                    memcpy(K_hist + (t * p + i) * m, K_vec, m * sizeof(double));
                }
            }
        }

        if (save_history) {
            memcpy(a_filt_out + t * m, a, m * sizeof(double));
        }

        /* Skip final time transition after t == T - 1 */
        if (t + 1 < T) {
            /* a_next = T_mat * a + c */
            for (uint64_t r = 0; r < m; ++r) {
                const double *Tr = pv->T_mat + r * m;
                double s = pv->c[r];
                for (uint64_t k = 0; k < m; ++k) {
                    s += Tr[k] * a[k];
                }
                a_tmp[r] = s;
            }
            memcpy(a, a_tmp, m * sizeof(double));

            /* W = T_mat * P (row-wise AXPY, unit stride) */
            for (uint64_t r = 0; r < m; ++r) {
                double *Wr = W_mat + r * m;
                const double *Tr = pv->T_mat + r * m;
                memset(Wr, 0, m * sizeof(double));
                for (uint64_t k = 0; k < m; ++k) {
                    double trk = Tr[k];
                    const double *Pk = P + k * m;
                    for (uint64_t c = 0; c < m; ++c) {
                        Wr[c] += trk * Pk[c];
                    }
                }
            }

            /* P_next = W * T_mat^T + Q_star (upper triangle + mirror for exact symmetry) */
            for (uint64_t r = 0; r < m; ++r) {
                const double *Wr = W_mat + r * m;
                for (uint64_t j = r; j < m; ++j) {
                    const double *Tj = pv->T_mat + j * m;
                    double s = pv->Q_star[r * m + j];
                    for (uint64_t k = 0; k < m; ++k) {
                        s += Wr[k] * Tj[k];
                    }
                    P[r * m + j] = s;
                    P[j * m + r] = s;
                }
            }
        }
    }

    if (n_obs_out) *n_obs_out = n_obs;
    return loglik;
}

/* Durbin & Koopman (2012) Sec 6.4.2 exact univariate state smoother (zero matrix inversion). */
static void kalman_smoother_univariate(
    uint64_t T,
    uint64_t p,
    uint64_t m,
    const ParamView *pv,
    const double *a_pred_hist,
    const double *P_pred_hist,
    const double *v_out,
    const double *Finv_hist,
    const double *K_hist,
    double *a_smooth_out,
    double *r_vec,
    double *r_tmp
) {
    const uint64_t mm = m * m;
    memset(r_vec, 0, m * sizeof(double));

    for (uint64_t step = 0; step < T; ++step) {
        uint64_t t = T - 1 - step;

        /* Transition backward: r_{t, p} = T_mat^T * r_{t+1, 0} (zero when t == T - 1) */
        if (step > 0) {
            memset(r_tmp, 0, m * sizeof(double));
            for (uint64_t k = 0; k < m; ++k) {
                double rk = r_vec[k];
                const double *Tk = pv->T_mat + k * m;
                for (uint64_t c = 0; c < m; ++c) {
                    r_tmp[c] += rk * Tk[c];
                }
            }
            memcpy(r_vec, r_tmp, m * sizeof(double));
        }

        /* Univariate backward measurement pass: i = p-1 .. 0 */
        for (uint64_t rev = 0; rev < p; ++rev) {
            uint64_t i = p - 1 - rev;
            double Finv = Finv_hist[t * p + i];
            if (Finv == 0.0) continue;

            const double *Ki = K_hist + (t * p + i) * m;
            const double *zi = pv->Z + i * m;
            double kr = 0.0;
            for (uint64_t j = 0; j < m; ++j) {
                kr += Ki[j] * r_vec[j];
            }
            double e = v_out[t * p + i] * Finv - kr;
            for (uint64_t j = 0; j < m; ++j) {
                r_vec[j] += e * zi[j];
            }
        }

        /* Smoothed state: a_{t|T} = a_{t,0} + P_{t,0} * r_{t,0} */
        const double *a_t0 = a_pred_hist + t * m;
        const double *P_t0 = P_pred_hist + t * mm;
        double *a_sm = a_smooth_out + t * m;
        for (uint64_t r = 0; r < m; ++r) {
            const double *Pr = P_t0 + r * m;
            double s = a_t0[r];
            for (uint64_t c = 0; c < m; ++c) {
                s += Pr[c] * r_vec[c];
            }
            a_sm[r] = s;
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

    /* Scratch buffers */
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
        double ll = kalman_filter_univariate(
            Y, T, p, m, &pv, 1,
            a, P, g, K_vec, a_tmp, W_mat,
            a_pred_hist, P_pred_hist, a_filt_out, v_out, F_out, Finv_hist, K_hist, &n_obs
        );
        if (isfinite(ll)) {
            kalman_smoother_univariate(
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
            ll_out[e] = kalman_filter_univariate(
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
