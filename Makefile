# ======================
# Compiler and flags
# ======================

CXX := g++

CXXFLAGS := -std=c++17 -O3 -march=native -Wall -Wextra -fopenmp

# ======================
# OpenCV
# ======================

OPENCV_CFLAGS := $(shell pkg-config --cflags opencv4)
OPENCV_LIBS   := $(shell pkg-config --libs opencv4)


INCLUDES := -Iinclude $(OPENCV_CFLAGS)

LIBS := -lgmp -lmpfr $(OPENCV_LIBS)

# ======================
# Directories
# ======================
SRC_DIR := src	
TEST_DIR := tests
BUILD_DIR := build
JSON_DIR := json

# ======================
# Executables
# ======================

APP_TARGET  := main
TEST_TARGET := test

# ======================
# Source files
# ======================
SRC_FILES := $(shell find $(SRC_DIR) -name "*.cpp")

TEST_FILES := $(shell find $(TEST_DIR) -name "*.cpp")

JSON_FILES := $(shell find $(JSON_DIR) -name "*.json")

# ======================
# Object files
# ======================

# OBJ_FILES := $(SRC_FILES:$(SRC_DIR)/%.cpp=$(BUILD_DIR)/%.o)
OBJ_FILES := $(SRC_FILES:$(SRC_DIR)/%.cpp=$(BUILD_DIR)/%.o)

APP_OBJ := $(OBJ_FILES)
APP_OBJ += $(BUILD_DIR)/main.o

TEST_OBJ := $(OBJ_FILES)
TEST_OBJ += $(TEST_FILES:$(TEST_DIR)/%.cpp=$(BUILD_DIR)/tests/%.o)

# ======================
# Phony targets
# ======================
.PHONY: all app test run run-test clean

all: app

# ======================
# Application
# ======================

app: $(APP_TARGET)

$(APP_TARGET): $(APP_OBJ)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $^ -o $@ $(LIBS)

$(BUILD_DIR)/main.o: main.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

# ======================
# Test executable
# ======================

test: $(TEST_TARGET)

$(TEST_TARGET): $(TEST_OBJ)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $^ -o $@ $(LIBS)

$(BUILD_DIR)/tests/%.o: $(TEST_DIR)/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

# ======================
# Compile src
# ======================
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

# ======================
# Create build dir
# ======================
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# ======================
# Run
# ======================
run: app
	./$(APP_TARGET)

run-test: test
	./$(TEST_TARGET)

# ======================
# Clean
# ======================
clean:
	rm -rf $(BUILD_DIR)
	rm -f $(APP_TARGET)
	rm -f $(TEST_TARGET)
	rm -f $(JSON_FILES)