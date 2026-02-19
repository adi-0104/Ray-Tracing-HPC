#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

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
void prng_seed(uint64_t seed)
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
    sp_dp_t sin_phi, cos_phi;
    sincos(phi, &sin_phi, &cos_phi);
    *vx = sin_theta * cos_phi;
    *vy = sin_theta * sin_phi;
    *vz = cos_theta;
}

long raytrace(sp_dp_t *G)
{
    long rejected = 0;
    const sp_dp_t cdotc = CX * CX + CY * CY + CZ * CZ;
    const sp_dp_t invR = 1.0 / R;
    const sp_dp_t grid_scale = (sp_dp_t)(N_GRID - 1) / (2.0 * WMAX);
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
            sample_direction(&vx, &vy, &vz);
            rejected++;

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

        rejected--;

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
        G[G_IDX(gcoord_i, gcoord_j)] += b;
    }

    return rejected;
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
    if (argc < 3)
    {
        fprintf(stderr, "Use: %s nrays ngrid [nblocks ntpb]\n", argv[0]);
        return 1;
    }
    N_RAYS = atol(argv[1]);
    N_GRID = atoi(argv[2]);

    // initialse
    sp_dp_t *G = NULL;

    G = (sp_dp_t *)calloc(N_GRID * N_GRID, sizeof(sp_dp_t));
    if (G == NULL)
    {
        printf("malloc-failed;exit ");
        return 1;
    }

    printf("Ray Tracing: %ld rays, %dx%d grid\n", N_RAYS, N_GRID, N_GRID);

    prng_seed(123456789ULL);

    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    long rejected = raytrace(G);

    clock_gettime(CLOCK_MONOTONIC, &end);

    double elapsed = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) * 1e-9;
    printf("Time:        %.3f s\n", elapsed);
    printf("Kernel time: %.3f s\n", elapsed);

    printf("Rejected rays: %ld\n", rejected);
    printf("Samples: %ld\n", 2 * (rejected + N_RAYS));

    // PRNG time
    long total_prng_calls = 2 * (N_RAYS + rejected);
    prng_seed(123456789ULL);
    struct timespec prng_start, prng_end;
    clock_gettime(CLOCK_MONOTONIC, &prng_start);
    for (long i = 0; i < total_prng_calls; i++)
    {
        prng_double();
    }
    clock_gettime(CLOCK_MONOTONIC, &prng_end);
    double prng_time = (prng_end.tv_sec - prng_start.tv_sec) + (prng_end.tv_nsec - prng_start.tv_nsec) * 1e-9;
    printf("PRNG time: %.3f seconds\n", prng_time);

    char filename[64];
#ifdef USE_FLOAT
    snprintf(filename, sizeof(filename), "grid-serial-float-%d.bin", N_GRID);
#else
    snprintf(filename, sizeof(filename), "grid-serial-double-%d.bin", N_GRID);
#endif
    write_grid(filename, G);
    free(G);

    return 0;
}