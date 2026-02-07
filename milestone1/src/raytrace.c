#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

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

const int N_GRID = 1000;
const long N_RAYS = 1000000000L;

static double G[N_GRID][N_GRID];

#include <stdint.h>

static uint64_t prng_state;
void prng_seed(uint64_t seed)
{
    prng_state = seed;
}

double prng_double(void)
{
    // Three xorshift operations using shifts: 13, 7, 17/12,25,27
    prng_state ^= (prng_state << 13);
    prng_state ^= (prng_state >> 7);
    prng_state ^= (prng_state << 17);

    return (double)prng_state / (double)UINT64_MAX;
}

void sample_direction(double *vx, double *vy, double *vz)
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

long raytrace(void) {
    long rejected = 0;
    
    
    const double cdotc = CX*CX + CY*CY + CZ*CZ;
    double vdotc, disc;
    double vx, vy, vz;
    double wx, wz;
    double t, ix, iy, iz,nx, ny, nz, sx, sy, sz, s_mag, b;
    // double n_mag;
    int gcoord_i, gcoord_j;
    for (long n = 0; n < N_RAYS; n++) {
        
        // Rejection loop: keep sampling until we get a valid ray
        do {
            sample_direction(&vx, &vy, &vz);
            
            //window intersection
            wx = (WY / vy) * vx;
            wz = (WY / vy) * vz;

            rejected++;  // count this attempt
            
            vdotc = vx*CX + vy*CY + vz*CZ;
            disc = vdotc*vdotc + R*R - cdotc;

        } while (fabs(wx) > WMAX || fabs(wz) > WMAX || disc < 0);

        rejected--;

        t = (vdotc) - sqrt(disc);
        ix = t*vx;
        iy = t*vy;
        iz = t*vz;
        
        nx = ix - CX;
        ny = iy - CY;
        nz = iz - CZ;
        // n_mag = sqrt(nx*nx + ny*ny + nz*nz);
        // C - I = R
        nx = nx/R;
        ny = ny/R;
        nz = nz/R;

        sx = LX - ix;
        sy = LY - iy;
        sz = LZ - iz;
        s_mag = sqrt(sx*sx + sy*sy + sz*sz);
        sx = sx / s_mag;
        sy = sy / s_mag;
        sz = sz / s_mag;

        // Brightness
        b = sx*nx + sy*ny + sz*nz;
        if (b < 0.0) b = 0.0;

        // interpolate w coordinates in G
        // sscale -2,2 to 0,999
        gcoord_i = (int)((wx + WMAX) / (2.0 * WMAX) * (N_GRID -1));
        gcoord_j = (int)((wz + WMAX) / (2.0 * WMAX) * (N_GRID -1));
        G[gcoord_i][gcoord_j] += b;
        

    }

    return rejected;
}

void write_grid(const char *filename)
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

int main(void)
{
    // initialse
    for (int i = 0; i < N_GRID; i++)
        for (int j = 0; j < N_GRID; j++)
            G[i][j] = 0.0;

    printf("Ray Tracing: %ld rays, %dx%d grid\n", N_RAYS, N_GRID, N_GRID);

    prng_seed(123456789ULL);
    
    // for (int i = 0; i < 5; i++) {
    //     double vx, vy, vz;
    //     sample_direction(&vx, &vy, &vz);
    //     double norm = sqrt(vx*vx + vy*vy + vz*vz);
    //     printf("V = (%7.4f, %7.4f, %7.4f)  norm = %.10f  vy>0? %s\n",
    //             vx, vy, vz, norm);
    // }
    // return 0;

    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    long rejected = raytrace();

    clock_gettime(CLOCK_MONOTONIC, &end);

    double elapsed = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) * 1e-9;
    printf("Time: %.3f seconds\n", elapsed);

    printf("Rejected rays: %ld\n", rejected);

    write_grid("grid.bin");

    return 0;
}