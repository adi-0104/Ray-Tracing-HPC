#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#ifdef __APPLE__
#ifdef USE_FLOAT
#define sincos __sincosf
#else
#define sincos __sincos
#endif
#endif

#ifdef USE_FLOAT
typedef float sp_dp_t;
#else
typedef double sp_dp_t;
#endif

// constant Parameters
const sp_dp_t LX = 4.0;
const sp_dp_t LY = 4.0;
const sp_dp_t LZ = -1.0;

const sp_dp_t WY = 2.0;
const sp_dp_t WMAX = 2.0;

const sp_dp_t CX = 0.0;
const sp_dp_t CY = 12.0;
const sp_dp_t CZ = 0.0;
const sp_dp_t R = 6.0;

int N_GRID;
long N_RAYS;

#define G_IDX(i, j) ((i) * N_GRID + (j))

#include <stdint.h>

static uint64_t prng_state;
#pragma omp threadprivate(prng_state)
static inline void prng_seed(uint64_t seed)
{
    prng_state = seed;
}

static inline double prng_double(void)
{
    // Three xorshift64 operations using shifts: 13, 7, 17
    prng_state ^= (prng_state << 13);
    prng_state ^= (prng_state >> 7);
    prng_state ^= (prng_state << 17);

    return (double)prng_state / (double)UINT64_MAX;
}

static inline void sample_direction(sp_dp_t *vx, sp_dp_t *vy, sp_dp_t *vz)
{
    // 1. Sample phi uniformly in (0, pi)
    sp_dp_t phi = prng_double() * M_PI;
    // a + prng_double() * (b - a) -> [a,b) for -1 to 1
    sp_dp_t cos_theta = -1 + prng_double() * 2;
    sp_dp_t sin_theta = sqrt(1 - (cos_theta * cos_theta));
    *vx = sin_theta * cos(phi);
    *vy = sin_theta * sin(phi);
    *vz = cos_theta;
}

long raytrace(sp_dp_t *G_local)
{
    long local_rejected = 0;
    const sp_dp_t cdotc = CX * CX + CY * CY + CZ * CZ;
    // sp_dp_t n_mag;
    const sp_dp_t invR = 1.0 / R;
    const sp_dp_t grid_scale = (sp_dp_t)(N_GRID - 1) / (2.0 * WMAX);
#pragma omp for schedule(guided)
    for (long n = 0; n < N_RAYS; n++)
    {

        int gcoord_i, gcoord_j;
        sp_dp_t vdotc, disc;
        sp_dp_t vx, vy, vz;
        sp_dp_t wx, wz;
        sp_dp_t t, ix, iy, iz, nx, ny, nz, sx, sy, sz, s_mag, b;
        // Rejection loop: keep sampling until we get a valid ray
        do
        {
            // sample_direction(&vx, &vy, &vz);
            // sample a ray
            // 1. Sample phi uniformly in (0, pi)
            sp_dp_t phi = prng_double() * M_PI;
            // a + prng_double() * (b - a) -> [a,b) for -1 to 1
            sp_dp_t cos_theta = -1 + prng_double() * 2;
            sp_dp_t sin_theta = sqrt(1 - (cos_theta * cos_theta));
            sp_dp_t sin_phi, cos_phi;
            sincos(phi, &sin_phi, &cos_phi);
            vx = sin_theta * cos_phi;
            vy = sin_theta * sin_phi;
            vz = cos_theta;
            local_rejected++;

            // window intersection check
            wx = (WY / vy) * vx;
            wz = (WY / vy) * vz;
            if (fabs(wx) > WMAX || fabs(wz) > WMAX)
                continue;

            // sphere hit check
            vdotc = vx * CX + vy * CY + vz * CZ;
            disc = vdotc * vdotc + R * R - cdotc;
            if (disc < 0)
                continue;

            // success
            break;

        } while (1);

        local_rejected--;

        t = (vdotc)-sqrt(disc);
        ix = t * vx;
        iy = t * vy;
        iz = t * vz;

        nx = ix - CX;
        ny = iy - CY;
        nz = iz - CZ;
        // n_mag = sqrt(nx*nx + ny*ny + nz*nz);
        // C - I = R
        nx = nx * invR;
        ny = ny * invR;
        nz = nz * invR;

        sx = LX - ix;
        sy = LY - iy;
        sz = LZ - iz;
        sp_dp_t inv_s_mag = 1.0 / sqrt(sx * sx + sy * sy + sz * sz);
        sx = sx * inv_s_mag;
        sy = sy * inv_s_mag;
        sz = sz * inv_s_mag;

        // Brightness
        b = sx * nx + sy * ny + sz * nz;
        if (b < 0.0)
            b = 0.0;

        // interpolate w coordinates in G
        // sscale -2,2 to 0,999
        // gcoord_i = (int)((wx + WMAX) / (2.0 * WMAX) * (N_GRID -1));
        gcoord_i = (int)((wx + WMAX) * grid_scale);
        gcoord_j = (int)((wz + WMAX) * grid_scale);
        G_local[G_IDX(gcoord_i, gcoord_j)] += b;
    }
    return local_rejected;
}

void write_grid(const char *filename, sp_dp_t *G)
{
    FILE *fp = fopen(filename, "wb");
    if (!fp)
    {
        perror("fopen");
        return;
    }
    fwrite(G, sizeof(sp_dp_t), N_GRID * N_GRID, fp);
    fclose(fp);
    printf("Grid written to %s\n", filename);
}

int main(int argc, char *argv[])
{
    if (argc < 5)
    {
        fprintf(stderr, "Use: %s nrays ngrid nblocks ntpb\n", argv[0]);
        return 1;
    }
    N_RAYS = atol(argv[1]);
    N_GRID = atoi(argv[2]);
    int ntpb = atoi(argv[4]);
    omp_set_num_threads(ntpb);

    sp_dp_t *G = NULL;

    G = (sp_dp_t *)calloc(N_GRID * N_GRID, sizeof(sp_dp_t));
    if (G == NULL)
    {
        printf("malloc-failed;exit ");
        return -1;
    }

    printf("Ray Tracing: %ld rays, %dx%d grid\n", N_RAYS, N_GRID, N_GRID);
    int num_threads;
    long rejected = 0;
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
#pragma omp parallel
    {
        int id = omp_get_thread_num();
        num_threads = omp_get_num_threads();
        // seed cant be zero
        prng_seed((id + 1) * 123456789ULL);
        // local grid
        sp_dp_t *local_G = (sp_dp_t *)calloc(N_GRID * N_GRID, sizeof(sp_dp_t));
        long local_rejected = raytrace(local_G);

#pragma omp atomic
        rejected += local_rejected;

#pragma omp critical
        {
            for (int i = 0; i < N_GRID * N_GRID; i++)
            {
                G[i] += local_G[i];
            }
        }
        free(local_G);
    }
    clock_gettime(CLOCK_MONOTONIC, &end);

    double elapsed = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) * 1e-9;

    printf("OpenMP threads: %d\n", num_threads);

    printf("Time:        %.3f s\n", elapsed);
    printf("Kernel time: %.3f s\n", elapsed);

    printf("Rejected rays: %ld\n", rejected);
    printf("Samples: %ld\n", 2 * (rejected + N_RAYS));

    char filename[64];
#ifdef USE_FLOAT
    snprintf(filename, sizeof(filename), "grid-omp-float-%d.bin", N_GRID);
#else
    snprintf(filename, sizeof(filename), "grid-omp-double-%d.bin", N_GRID);
#endif
    write_grid(filename, G);

    free(G);

    return 0;
}
