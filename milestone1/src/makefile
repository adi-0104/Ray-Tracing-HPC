CC = gcc
CFLAGS = -O3 -march=native -ffast-math
LDFLAGS = -lm

TARGET = raytrace
SRC = raytrace.c

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

clean:
	rm -f $(TARGET) *.bin *.png

run: $(TARGET)
	./$(TARGET)