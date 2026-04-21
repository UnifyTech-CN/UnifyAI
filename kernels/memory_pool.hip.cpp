#include <hip/hip_runtime.h>

#include <cstddef>
#include <vector>

namespace compression_pipeline {

class HipMemoryPool {
public:
    HipMemoryPool() = default;

    ~HipMemoryPool() {
        release();
    }

    void* allocate(std::size_t bytes) {
        void* ptr = nullptr;
        if (hipMalloc(&ptr, bytes) != hipSuccess) {
            return nullptr;
        }
        allocations_.push_back(ptr);
        return ptr;
    }

    void release() {
        for (void* ptr : allocations_) {
            if (ptr != nullptr) {
                hipFree(ptr);
            }
        }
        allocations_.clear();
    }

private:
    std::vector<void*> allocations_;
};

}  // namespace compression_pipeline
