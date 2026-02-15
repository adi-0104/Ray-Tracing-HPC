#include<stdio.h>
#include<stdlib.h>
#include<cuda.h>

__global__ void add(int *, int *, int *); /* device function */

int main(int argc, char **argv){
  int a, b, c;
  int *dev_a, *dev_b, *dev_c;

  a = 10; b = 7; 

  cudaMalloc( (void **) &dev_a, sizeof(int));
  cudaMalloc( (void **) &dev_b, sizeof(int));
  cudaMalloc( (void **) &dev_c, sizeof(int));

  cudaMemcpy(dev_a, &a, sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(dev_b, &b, sizeof(int), cudaMemcpyHostToDevice);

  add<<<1,1>>>(dev_a, dev_b, dev_c);
  cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("Kernel launch error: %s\n", cudaGetErrorString(err));
        return -1;
    }
  
  cudaMemcpy(&c, dev_c, sizeof(int), cudaMemcpyDeviceToHost);

  printf("c:%d\n", c);

  exit(0);
}

__global__ void add(int *a, int *b, int *c){
  *c = *a + *b;
  printf("c: %d\n", *c);
  return;
}