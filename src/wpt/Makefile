CXX ?= c++
CXXFLAGS ?= -O3 -ffast-math -march=native
# Apple Clang ships without OpenMP. Override OPENMP for other toolchains.
ifeq ($(shell uname -s),Darwin)
OPENMP ?=
else
OPENMP ?= -fopenmp
endif
COMMON = $(CXXFLAGS) $(OPENMP) -std=c++17 -shared -fPIC
ifeq ($(shell uname -m),x86_64)
VECTOR_FLAGS ?= -mprefer-vector-width=512
endif

.PHONY: all
all: kernel.so assignment.so

kernel.so: kernel.cpp Makefile
	$(CXX) $(COMMON) $(VECTOR_FLAGS) $< -o $@

assignment.so: assignment.cpp Makefile
	$(CXX) $(COMMON) -D_GLIBCXX_ASSERTIONS $< -o $@
