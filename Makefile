NVCC     := nvcc
CFLAGS   := -O2 -arch=sm_70   # change sm_70 to match your GPU
TARGET   := xml_dfa_cuda
SRC      := xml_dfa_cuda.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(CFLAGS) -o $@ $<

test: all
	./$(TARGET) test.xml

clean:
	rm -f $(TARGET)
