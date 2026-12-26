CXX ?= c++
NVCC ?= nvcc
ARCH ?= sm_89

.PHONY: all cpu cuda clean

all: cpu cuda

cpu: libbacktest_cpu.so

cuda: libbacktest_cuda.so

libbacktest_cpu.so: backtest_cpu.cpp
	$(CXX) -O3 -std=c++17 -shared -fPIC $< -o $@

libbacktest_cuda.so: backtest_kernel.cu
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC -shared $< -o $@

clean:
	rm -f libbacktest_cpu.so libbacktest_cuda.so
