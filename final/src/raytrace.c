#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#ifdef __APPLE__
#define sincos __sincos
#endif

// constant Parameters
const double LX = 4.0;
const double LY = 4.0;
const double LZ = -1.0;

const double WY = 2.0;
const double WMAX = 2.0;

const double CX = 0.0;
const double CY = 12.0;
const double CZ = 0.0;
const double R = 6.0;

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

static inline void sample_direction(double *vx, double *vy, double *vz)
{
    // 1. Sample phi uniformly in (0, pi)
    double phi = prng_double() * M_PI;
    //a + prng_double() * (b - a) -> [a,b) for -1 to 1
    double cos_theta = -1 + prng_double()  * 2;
    double sin_theta = sqrt(1 - (cos_theta * cos_theta));
    *vx = sin_theta * cos(phi);
    *vy = sin_theta * sin(phi);
    *vz = cos_theta;
}

long raytrace(double *G_local) {
    long local_rejected = 0;
    const double cdotc = CX*CX + CY*CY + CZ*CZ;
    // double n_mag;
    const double invR = 1.0 / R;
    const double grid_scale = (double)(N_GRID - 1) / (2.0 * WMAX);
    #pragma omp for schedule(guided)
    for (long n = 0; n < N_RAYS; n++) {

        int gcoord_i, gcoord_j;
        double vdotc, disc;
        double vx, vy, vz;
        double wx, wz;
        double t, ix, iy, iz,nx, ny, nz, sx, sy, sz, s_mag, b;
        // Rejection loop: keep sampling until we get a valid ray
        do {
            // sample_direction(&vx, &vy, &vz);
            // sample a ray
            // 1. Sample phi uniformly in (0, pi)
            double phi = prng_double() * M_PI;
            //a + prng_double() * (b - a) -> [a,b) for -1 to 1
            double cos_theta = -1 + prng_double()  * 2;
            double sin_theta = sqrt(1 - (cos_theta * cos_theta));
            double sin_phi, cos_phi;
            __sincos(phi, &sin_phi, &cos_phi);
            vx = sin_theta * cos_phi;
            vy = sin_theta * sin_phi;
            vz = cos_theta;
            local_rejected++;

            //window intersection check
            wx = (WY / vy) * vx;
            wz = (WY / vy) * vz;
            if (fabs(wx) > WMAX || fabs(wz) > WMAX) continue;

            // sphere hit check
            vdotc = vx*CX + vy*CY + vz*CZ;
            disc = vdotc*vdotc + R*R - cdotc;
            if(disc < 0) continue;

            // success
            break;

        } while (1);

        local_rejected--;

        t = (vdotc) - sqrt(disc);
        ix = t*vx;
        iy = t*vy;
        iz = t*vz;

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
        double inv_s_mag = 1.0 / sqrt(sx*sx + sy*sy + sz*sz);
        sx = sx * inv_s_mag;
        sy = sy * inv_s_mag;
        sz = sz * inv_s_mag;

        // Brightness
        b = sx*nx + sy*ny + sz*nz;
        if (b < 0.0) b = 0.0;

        // interpolate w coordinates in G
        // sscale -2,2 to 0,999
        // gcoord_i = (int)((wx + WMAX) / (2.0 * WMAX) * (N_GRID -1));
        gcoord_i = (int)((wx + WMAX) * grid_scale);
        gcoord_j = (int)((wz + WMAX) * grid_scale);
        G_local[G_IDX(gcoord_i, gcoord_j)] += b;


    }
    return local_rejected;
}

void write_grid(const char *filename, double *G)
{
    FILE *fp = fopen(filename, "wb");
    if (!fp)
    {
        perror("fopen");
        return;
    }
    fwrite(G, sizeof(double), N_GRID * N_GRID, fp);
    fclose(fp);
    printf("Grid written to %s\n", filename);
}

int main(int argc, char *argv[])
{
    if (argc < 5) {
        fprintf(stderr, "Use: %s nrays ngrid nblocks ntpb\n", argv[0]);
        return 1;
    }
    N_RAYS = atol(argv[1]);
    N_GRID = atoi(argv[2]);
    int ntpb = atoi(argv[4]);
    omp_set_num_threads(ntpb);

    double *G = NULL;

    G = (double *)calloc(N_GRID * N_GRID, sizeof(double));
    if (G == NULL){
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
        double *local_G = (double *)calloc(N_GRID * N_GRID, sizeof(double));
        long local_rejected = raytrace(local_G);

        #pragma omp atomic
        rejected += local_rejected;
        
        #pragma omp critical
        {
            for(int i = 0; i < N_GRID * N_GRID; i++){
                G[i] += local_G[i];
            }
        }
        free(local_G);
        
    }
    clock_gettime(CLOCK_MONOTONIC, &end);

    double elapsed = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) * 1e-9;

    printf("OpenMP threads: %d\n", num_threads);

    printf("Time: %.3f seconds\n", elapsed);

    printf("Rejected rays: %ld\n", rejected);

    write_grid("grid.bin", G);

    free(G);

    return 0;
}
