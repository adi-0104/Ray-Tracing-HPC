CC = gcc
CFLAGS = -O3 -march=native -ffast-math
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
