#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <cuda.h>
#include <curand_kernel.h>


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

void write_grid(const char *filename, double *G, int n_grid);

__global__ void raytrace(double *G){
    // parallel code for device/gpu
    // get current threadid
    int global_thread_id = blockIdx.x * blockDim.x + threadIdx.x;

    curandState state;
    curand_init(123456789ULL,global_thread_id,0,&state);

    long local_rejected = 0;
    const double cdotc = CX*CX + CY*CY + CZ*CZ;
    // double n_mag;
    const double invR = 1.0 / R;
    const double grid_scale = (double)(N_GRID - 1) / (2.0 * WMAX);

    long total_threads = blockDim.x * gridDim.x;
    long local_n_rays = (N_RAYS + total_threads - 1)/ total_threads;
    long start = global_thread_id * local_n_rays;
    long end = start + local_n_rays;

    if (end > N_RAYS) end = N_RAYS;
 
    for (long n = start; n < end; n++) {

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
            double phi = curand_uniform_double(&state) * M_PI;
            //a + prng_double() * (b - a) -> [a,b) for -1 to 1
            double cos_theta = -1 + curand_uniform_double(&state)  * 2;
            double sin_theta = sqrt(1 - (cos_theta * cos_theta));
            double sin_phi, cos_phi;
            sincos(phi, &sin_phi, &cos_phi);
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
        double inv_s_mag = rsqrt(sx*sx + sy*sy + sz*sz);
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
        atomicAdd(&G[G_IDX(gcoord_i, gcoord_j)],b);


    }
    
}


int main(int argc, char *argv[]){
    // take blocks and theeads as input
    if (argc < 5) {
        fprintf(stderr, "Use: %s nrays ngrid nblocks ntpb\n", argv[0]);
        return 1;
    }
    long n_rays = atol(argv[1]);
    int n_grid = atoi(argv[2]);
    int num_blocks = atoi(argv[3]);
    int num_threads = atoi(argv[4]);

    // cuda timers
    cudaEvent_t start_device, stop_device;
    float time_device;
    cudaEventCreate(&start_device);
    cudaEventCreate(&stop_device);

    // total time init
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    
    
    // copy nrays and ngrid to kernel constant 
    cudaMemcpyToSymbol(N_GRID, &n_grid, sizeof(int),0, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(N_RAYS, &n_rays, sizeof(long), 0,cudaMemcpyHostToDevice);

    // initialise grid 1000 * 1000
    double *G_h = (double *)calloc(n_grid * n_grid, sizeof(double));
    if (G_h == NULL){
        printf("malloc-failed;exit ");
        return -1;
    }

    printf("Ray Tracing: %ld rays, %dx%d grid\n", n_rays, n_grid, n_grid);

    // create device copy
    double *G_d;
    size_t grid_size = n_grid * n_grid * sizeof(double);
    cudaMalloc((void **)&G_d,grid_size);
    cudaMemcpy(G_d, G_h, grid_size, cudaMemcpyHostToDevice);


    // start kernel time and initiate device function 
    printf("launching kernel with %d blocks and %d threads/block\n", num_blocks, num_threads);
    cudaEventRecord(start_device, 0);
    raytrace<<<num_blocks,num_threads>>>(G_d);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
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

    clock_gettime(CLOCK_MONOTONIC, &end);
    double elapsed = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) * 1e-9;
    printf("Time: %.3f seconds\n", elapsed);

    write_grid("grid.bin", G_h, n_grid);

    cudaEventDestroy(start_device);
    cudaEventDestroy(stop_device);
    free(G_h);
    return 0;
}


void write_grid(const char *filename, double *G, int n_grid)
{
    FILE *fp = fopen(filename, "wb");
    if (!fp)
    {
        perror("fopen");
        return;
    }
    fwrite(G, sizeof(double), n_grid * n_grid, fp);
    fclose(fp);
    printf("Grid written to %s\n", filename);
}