#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <cuda.h>
#include <curand_kernel.h>
#include <mpi.h> 

#ifdef USE_FLOAT
typedef float sp_dp_t;
#define curand_uniform_sp_dp curand_uniform
#define sincos sincosf
#define MPI_SP_DP MPI_FLOAT
#else
typedef double sp_dp_t;
#define curand_uniform_sp_dp curand_uniform_double
#define MPI_SP_DP MPI_DOUBLE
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

__global__ void raytrace(sp_dp_t *G, unsigned long long *rejected_rays_d, int rank)
{
    // parallel code for device/gpu
    // get current threadid
    int global_thread_id = blockIdx.x * blockDim.x + threadIdx.x;

    unsigned long long local_rejected = 0;
    const sp_dp_t cdotc = CX * CX + CY * CY + CZ * CZ;
    // sp_dp_t n_mag;
    const sp_dp_t invR = 1.0 / R;
    const sp_dp_t grid_scale = (sp_dp_t)(N_GRID - 1) / (2.0 * WMAX);

    long total_threads = blockDim.x * gridDim.x;
    curandState state;
    curand_init(123456789ULL + rank * total_threads + global_thread_id, 0, 0, &state);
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
        atomicAdd(&G[G_IDX(gcoord_i, gcoord_j)], b);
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

    MPI_Init(&argc, &argv);
    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    // bind device to rank
    int num_devices;
    cudaGetDeviceCount(&num_devices);
    cudaSetDevice(rank % num_devices);

    // split n_rays between ranks; last ray gets remaining rays 
    long rays_per_rank = n_rays / nprocs;
    long rank_n_rays = (rank == nprocs - 1) ? rays_per_rank + (n_rays % nprocs) : rays_per_rank;



    // cuda timers
    cudaEvent_t start_device, stop_device;
    float time_device;
    cudaEventCreate(&start_device);
    cudaEventCreate(&stop_device);

    // total time init
    double start = MPI_Wtime();

    // copy nrays and ngrid to kernel constant
    cudaMemcpyToSymbol(N_GRID, &n_grid, sizeof(int), 0, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(N_RAYS, &rank_n_rays, sizeof(long), 0, cudaMemcpyHostToDevice);

    // initialise grid 1000 * 1000
    sp_dp_t *G_h = (sp_dp_t *)calloc(n_grid * n_grid, sizeof(sp_dp_t));
    if (G_h == NULL)
    {
        printf("malloc-failed;exit ");
        MPI_Finalize();
        return -1;
    }

    if (rank == 0) printf("Ray Tracing: %ld rays, %dx%d grid\n", n_rays, n_grid, n_grid);

    // create device copy
    sp_dp_t *G_d;
    size_t grid_size = n_grid * n_grid * sizeof(sp_dp_t);
    cudaMalloc((void **)&G_d, grid_size);
    cudaMemset(G_d, 0, grid_size);

    unsigned long long *rejected_rays_d;
    cudaMalloc(&rejected_rays_d, sizeof(unsigned long long));
    cudaMemset(rejected_rays_d, 0, sizeof(unsigned long long));

    // start kernel time and initiate device function
    if (rank == 0) printf("launching kernel with %d blocks and %d threads/block\n", num_blocks, num_threads);
    cudaEventRecord(start_device, 0);
    raytrace<<<num_blocks, num_threads>>>(G_d, rejected_rays_d, rank);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        fprintf(stderr, "rank %d kernel error: %s\n", rank, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, -1);
        return -1;
    }

    // stop kernel timer
    cudaEventRecord(stop_device, 0);
    cudaEventSynchronize(stop_device);
    cudaEventElapsedTime(&time_device, start_device, stop_device);
    if (rank == 0) printf("kernel time elapsed: %f(s)\n", time_device / 1000);

    // Copy results to host
    cudaMemcpy(G_h, G_d, grid_size, cudaMemcpyDeviceToHost);

    unsigned long long rank_rejected;
    cudaMemcpy(&rank_rejected, rejected_rays_d, sizeof(unsigned long long), cudaMemcpyDeviceToHost);

    // reduce ranks to a global grid
    sp_dp_t *G_global = NULL;
    unsigned long long total_rejected; 
    if (rank == 0) G_global = (sp_dp_t *)calloc(n_grid * n_grid, sizeof(sp_dp_t));

    MPI_Reduce(G_h, G_global, n_grid * n_grid, MPI_SP_DP, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&rank_rejected, &total_rejected,1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    double end = MPI_Wtime();
    double elapsed = end - start;

    if (rank == 0){

        printf("Time: %.3f seconds\n", elapsed);
    
        samples = 2 * (n_rays + total_rejected);
        printf("Rejected rays: %llu\n", total_rejected);
        printf("Samples: %llu\n", samples);
    
        char filename[64];
    #ifdef USE_FLOAT
        snprintf(filename, sizeof(filename), "grid-mpi-cuda-float-%d.bin", n_grid);
    #else
        snprintf(filename, sizeof(filename), "grid-mpi-cuda-double-%d.bin", n_grid);
    #endif
        write_grid(filename, G_global, n_grid);
    }

    cudaEventDestroy(start_device);
    cudaEventDestroy(stop_device);
    cudaFree(G_d);
    cudaFree(rejected_rays_d);
    free(G_h);
    if(rank == 0) free(G_global);
    MPI_Finalize();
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