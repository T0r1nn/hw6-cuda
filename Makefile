# Makefile -- CS 4373/6373  HW6 CUDA Exercises
#
# Targets
#   make          build all exercise binaries
#   make ex6_6    build Exercise 6.6 only
#   make ex6_7    build Exercise 6.7 only
#   make ex6_9    build all four Exercise 6.9 variants
#   make refs     build the read-only reference implementations
#   make clean    remove all binaries
#
# GPU arch is auto-detected via nvidia-smi; override with:
#   make ARCH=sm_80

NVCC      := nvcc
# (falls back to sm_70 when nvidia-smi is missing or reports nothing)
ARCH      ?= $(shell cc=$$(nvidia-smi --query-gpu=compute_cap \
               --format=csv,noheader 2>/dev/null | head -1 | tr -d '. '); \
               if [ -n "$$cc" ]; then echo sm_$$cc; else echo sm_70; fi)
NVCCFLAGS := -arch=$(ARCH) -O2 -lineinfo -g

.PHONY: all ex6_7 ex6_9 refs clean check_arch

all: check_arch ex6_6 ex6_7 ex6_9

check_arch:
	@echo "==> Building with GPU arch: $(ARCH)"

# -------------------------------------------------------------------
# Exercise 6.6
# -------------------------------------------------------------------
ex6_6: src/ex6_6.cu
	$(NVCC) $(NVCCFLAGS) -I src -o ex6_6 src/ex6_6.cu

# -------------------------------------------------------------------
# Exercise 6.7
# -------------------------------------------------------------------
ex6_7: src/ex6_7.cu src/timer.h
	$(NVCC) $(NVCCFLAGS) -I src -o ex6_7 src/ex6_7.cu

# -------------------------------------------------------------------
# Exercise 6.9 -- four variants, one source file
# -------------------------------------------------------------------
ex6_9: ex6_9_base ex6_9_a ex6_9_b ex6_9_ab

ex6_9_base: src/ex6_9.cu src/timer.h
	$(NVCC) $(NVCCFLAGS) -I src -DVERSION=0 -o ex6_9_base src/ex6_9.cu

ex6_9_a: src/ex6_9.cu src/timer.h
	$(NVCC) $(NVCCFLAGS) -I src -DVERSION=1 -o ex6_9_a src/ex6_9.cu

ex6_9_b: src/ex6_9.cu src/timer.h
	$(NVCC) $(NVCCFLAGS) -I src -DVERSION=2 -o ex6_9_b src/ex6_9.cu

ex6_9_ab: src/ex6_9.cu src/timer.h
	$(NVCC) $(NVCCFLAGS) -I src -DVERSION=3 -o ex6_9_ab src/ex6_9.cu

# -------------------------------------------------------------------
# Reference implementations (read-only, for study)
# -------------------------------------------------------------------
refs: cuda_trap1 cuda_trap2a cuda_trap2b cuda_trap3a cuda_trap3b

cuda_trap1: src/cuda_trap1.cu src/timer.h
	$(NVCC) $(NVCCFLAGS) -I src -o cuda_trap1 src/cuda_trap1.cu

cuda_trap2a: src/cuda_trap2a.cu src/timer.h
	$(NVCC) $(NVCCFLAGS) -I src -o cuda_trap2a src/cuda_trap2a.cu

cuda_trap2b: src/cuda_trap2b.cu src/timer.h
	$(NVCC) $(NVCCFLAGS) -I src -o cuda_trap2b src/cuda_trap2b.cu

cuda_trap3a: src/cuda_trap3a.cu src/timer.h
	$(NVCC) $(NVCCFLAGS) -I src -o cuda_trap3a src/cuda_trap3a.cu

cuda_trap3b: src/cuda_trap3b.cu src/timer.h
	$(NVCC) $(NVCCFLAGS) -I src -o cuda_trap3b src/cuda_trap3b.cu

# -------------------------------------------------------------------
clean:
	rm -f ex6_6 ex6_7 ex6_9_base ex6_9_a ex6_9_b ex6_9_ab \
	      cuda_trap1 cuda_trap2a cuda_trap2b cuda_trap3a cuda_trap3b
