#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <cuda.h>
#include <curand_kernel.h>

#ifdef USE_FLOAT
typedef float sp_dp_t;
#define curand_uniform_sp_dp curand_uniform
#define sincos sincosf
#else
typedef double sp_dp_t;
#define curand_uniform_sp_dp curand_uniform_double
#endif

// constant Parameters
#define LX 4.0
#define LY 4.0
#define LZ -1.0

#define WY 2.0
#define WMAX 2.0

#define CX 0.0
#define CY 12.0
#define CZ 0.0
#define R 6.0

__constant__ int N_GRID;
__constant__ long N_RAYS;
#define G_IDX(i, j) ((i) * N_GRID + (j))

void write_grid(const char *filename, sp_dp_t *G, int n_grid);

__global__ void raytrace(sp_dp_t *G, unsigned long long *rejected_rays_d)
{
    // parallel code for device/gpu
    // shared memory / per block
    // extern - runtime shared allocation
    extern __shared__ sp_dp_t shared_G[];
    // init with striddes for each thread
    for(int i = threadIdx.x; i < N_GRID * N_GRID; i += blockDim.x){
        shared_G[i] = 0;
    }
    __syncthreads(); 
    // get current threadid
    int global_thread_id = blockIdx.x * blockDim.x + threadIdx.x;

    curandState state;
    curand_init(123456789ULL, global_thread_id, 0, &state);

    unsigned long long local_rejected = 0;
    const sp_dp_t cdotc = CX * CX + CY * CY + CZ * CZ;
    // sp_dp_t n_mag;
    const sp_dp_t invR = 1.0 / R;
    const sp_dp_t grid_scale = (sp_dp_t)(N_GRID - 1) / (2.0 * WMAX);

    long total_threads = blockDim.x * gridDim.x;
    long local_n_rays = (N_RAYS + total_threads - 1) / total_threads;
    long start = global_thread_id * local_n_rays;
    long end = start + local_n_rays;

    if (end > N_RAYS)
        end = N_RAYS;

    for (long n = start; n < end; n++)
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
            sp_dp_t phi = curand_uniform_sp_dp(&state) * M_PI;
            // a + prng_double() * (b - a) -> [a,b) for -1 to 1
            sp_dp_t cos_theta = -1 + curand_uniform_sp_dp(&state) * 2;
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
        sp_dp_t inv_s_mag = rsqrt(sx * sx + sy * sy + sz * sz);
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
        atomicAdd(&shared_G[G_IDX(gcoord_i, gcoord_j)], b);
    }

    __syncthreads();

    // flush shared to global
    for(int i = threadIdx.x; i < N_GRID * N_GRID; i += blockDim.x){
        if (shared_G[i] != 0 ){
            atomicAdd(&G[i], shared_G[i]);
        }
    }

    // accumulate rejected rays
    atomicAdd(rejected_rays_d, local_rejected);
}

int main(int argc, char *argv[])
{
    // take blocks and theeads as input
    if (argc < 5)
    {
        fprintf(stderr, "Use: %s nrays ngrid nblocks ntpb\n", argv[0]);
        return 1;
    }
    long n_rays = atol(argv[1]);
    int n_grid = atoi(argv[2]);
    int num_blocks = atoi(argv[3]);
    int num_threads = atoi(argv[4]);
    unsigned long long samples;

    // cuda timers
    cudaEvent_t start_device, stop_device;
    float time_device;
    cudaEventCreate(&start_device);
    cudaEventCreate(&stop_device);

    // total time init
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    // copy nrays and ngrid to kernel constant
    cudaMemcpyToSymbol(N_GRID, &n_grid, sizeof(int), 0, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(N_RAYS, &n_rays, sizeof(long), 0, cudaMemcpyHostToDevice);

    // initialise grid 1000 * 1000
    sp_dp_t *G_h = (sp_dp_t *)calloc(n_grid * n_grid, sizeof(sp_dp_t));
    if (G_h == NULL)
    {
        printf("malloc-failed;exit ");
        return -1;
    }

    printf("Ray Tracing: %ld rays, %dx%d grid\n", n_rays, n_grid, n_grid);

    // create device copy
    sp_dp_t *G_d;
    size_t grid_size = n_grid * n_grid * sizeof(sp_dp_t);
    cudaMalloc((void **)&G_d, grid_size);
    cudaMemcpy(G_d, G_h, grid_size, cudaMemcpyHostToDevice);

    unsigned long long *rejected_rays_d;
    cudaMalloc(&rejected_rays_d, sizeof(unsigned long long));
    cudaMemset(rejected_rays_d, 0, sizeof(unsigned long long));

    // start kernel time and initiate device function
    printf("launching kernel with %d blocks and %d threads/block\n", num_blocks, num_threads);
    cudaEventRecord(start_device, 0);
    raytrace<<<num_blocks, num_threads, n_grid*n_grid*sizeof(sp_dp_t)>>>(G_d, rejected_rays_d);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("Kernel launch error: %s\n", cudaGetErrorString(err));
        return -1;
    }

    // stop kernel timer
    cudaEventRecord(stop_device, 0);
    cudaEventSynchronize(stop_device);
    cudaEventElapsedTime(&time_device, start_device, stop_device);
    printf("kernel time elapsed: %f(s)\n", time_device / 1000);

    // Copy results to host
    cudaMemcpy(G_h, G_d, grid_size, cudaMemcpyDeviceToHost);

    unsigned long long total_rejected;
    cudaMemcpy(&total_rejected, rejected_rays_d, sizeof(unsigned long long), cudaMemcpyDeviceToHost);

    clock_gettime(CLOCK_MONOTONIC, &end);
    double elapsed = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) * 1e-9;
    printf("Time: %.3f seconds\n", elapsed);

    samples = 2 * (n_rays + total_rejected);
    printf("Rejected rays: %llu\n", total_rejected);
    printf("Samples: %llu\n", samples);

    char filename[64];
#ifdef USE_FLOAT
    snprintf(filename, sizeof(filename), "grid-cuda-float-%d.bin", n_grid);
#else
    snprintf(filename, sizeof(filename), "grid-cuda-double-%d.bin", n_grid);
#endif
    write_grid(filename, G_h, n_grid);

    cudaEventDestroy(start_device);
    cudaEventDestroy(stop_device);
    cudaFree(rejected_rays_d);
    free(G_h);
    return 0;
}

void write_grid(const char *filename, sp_dp_t *G, int n_grid)
{
    FILE *fp = fopen(filename, "wb");
    if (!fp)
    {
        perror("fopen");
        return;
    }
    fwrite(G, sizeof(sp_dp_t), n_grid * n_grid, fp);
    fclose(fp);
    printf("Grid written to %s\n", filename);
}