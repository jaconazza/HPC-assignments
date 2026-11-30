ifndef CUDA_HOME
CUDA_HOME:=/usr/local/cuda
endif

INCPATHS = -I$(UTIL_DIR)

BENCHMARK = $(shell basename `pwd`)
EXERCISE ?= $(BENCHMARK).cu
EXE = $(BENCHMARK)_acc
SRC = $(EXERCISE)
HEADERS = $(BENCHMARK).h

SRC += $(UTIL_DIR)/polybench.c

DEPS        := Makefile.dep
DEP_FLAG    := -MM

NVCC=$(CUDA_HOME)/bin/nvcc
LD=ld
OBJDUMP=objdump

OPT=-O2 -g -lineinfo -Xcompiler -fopenmp -arch=sm_53
CFLAGS=$(OPT) -I. $(EXT_CFLAGS)
LDFLAGS=-lm -lgomp $(EXT_LDFLAGS)

.PHONY: all exe clean veryclean

all : exe

exe : $(EXE)

$(EXE) : $(SRC)
	$(NVCC) $(CFLAGS) $(INCPATHS) -x cu $^ -o $@ $(LDFLAGS)

clean :
	-rm -vf $(EXE) *~

veryclean : clean
	-rm -vf $(DEPS)

run: $(EXE)
	./$(EXE)

$(DEPS): $(SRC) $(HEADERS)
	$(NVCC) $(INCPATHS) -I. -x cu $(DEP_FLAG) $(SRC) > $(DEPS)

-include $(DEPS)