CC = clang
CFLAGS = -std=c99 -O3 -march=native -ffast-math -Wall -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include
LDFLAGS = -L/opt/homebrew/opt/libomp/lib -lomp -lm

SRC_DIR = src

all: raytrace

raytrace: $(SRC_DIR)/raytrace.c
	$(CC) $(CFLAGS) -o raytrace $(SRC_DIR)/raytrace.c $(LDFLAGS)

clean:
	rm -f raytrace
	rm -f *.bin

run: raytrace
	./raytrace
