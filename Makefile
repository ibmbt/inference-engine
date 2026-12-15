CC = gcc
CFLAGS = -O3 -march=native -ffast-math -fPIC -fvisibility=default
LDFLAGS = -shared
INCLUDES = -Iinc -I/usr/local/include
LIBS = -L/usr/local/lib -lblis -lm -lvulkan

SRC_DIR = src/kernals
BUILD_DIR = build
TEST_DIR = tests/unit

SOURCES = $(wildcard $(SRC_DIR)/*.c)
TARGET = $(BUILD_DIR)/libkernels.so
TEST_RUNNER = tests/run_tests.py

.PHONY: all build test clean

all: build

build: $(TARGET)

$(TARGET): $(SOURCES)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) $(INCLUDES) $(LDFLAGS) -o $@ $^ $(wildcard src/backend/vulkan/*.c) $(LIBS)

test: build
	@python $(TEST_RUNNER)

clean:
	rm -rf $(BUILD_DIR)
	rm -f engine
	rm -f inference
	rm -f partition

clean-engine:
	rm -f engine

clean-inference:
	rm -f inference
	
# --- VULKAN ADDITIONS ---:
	rm -f engine

SHADERS = $(wildcard src/shaders/*.comp)
SPVS = $(SHADERS:.comp=.spv)

shaders: $(SPVS)

%.spv: %.comp
	glslc $< -o $@

VK_SOURCES = $(wildcard src/backend/vulkan/*.c)

engine: vulkantest.c $(SOURCES) $(VK_SOURCES) shaders
	$(CC) -O3 -march=native -ffast-math $(INCLUDES) -o $@ vulkantest.c $(SOURCES) $(VK_SOURCES) $(LIBS)

inference: inference.c $(SOURCES) $(VK_SOURCES) shaders
	$(CC) -O3 -march=native -ffast-math $(INCLUDES) -o $@ inference.c $(SOURCES) $(VK_SOURCES) $(LIBS)

partition: partitiontest.c $(SOURCES) $(VK_SOURCES) shaders
	$(CC) -O3 -march=native -ffast-math $(INCLUDES) -o $@ partitiontest.c $(SOURCES) $(VK_SOURCES) $(LIBS)
