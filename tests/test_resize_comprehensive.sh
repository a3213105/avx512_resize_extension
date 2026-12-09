#!/bin/bash
# Comprehensive Test Suite for AVX-512 Resize Extension
# Tests both accuracy and performance across various use cases

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# Test configuration
PYTHON_CMD=${PYTHON_CMD:-python}
ACCURACY_TOLERANCE=${ACCURACY_TOLERANCE:-1}
BENCH_ITERS=${BENCH_ITERS:-100}
export PYTHONDONTWRITEBYTECODE=1   # keep __pycache__ out of the tree

# Scratch/intermediate files live here (fixed dir, easy to delete later)
TMP_LOG_DIR="$PROJECT_ROOT/test_tmp"
mkdir -p "$TMP_LOG_DIR"

# Results tracking
TOTAL_TESTS=0
PASSED_TESTS=0
FAILED_TESTS=0

# Helper functions
print_header() {
    echo -e "\n${BLUE}========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}========================================${NC}\n"
}

print_section() {
    echo -e "\n${YELLOW}>>> $1${NC}\n"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ $1${NC}"
}

# Check prerequisites
check_prerequisites() {
    print_header "Checking Prerequisites"

    # Check Python
    if ! command -v $PYTHON_CMD &> /dev/null; then
        print_error "Python not found. Please set PYTHON_CMD environment variable."
        exit 1
    fi
    print_success "Python: $($PYTHON_CMD --version)"

    # Check PyTorch
    if ! $PYTHON_CMD -c "import torch" 2>/dev/null; then
        print_error "PyTorch not installed"
        exit 1
    fi
    print_success "PyTorch: $($PYTHON_CMD -c 'import torch; print(torch.__version__)')"

    # Check extension
    if ! $PYTHON_CMD -c "import avx512_resize_extension" 2>/dev/null; then
        print_error "AVX-512 resize extension not installed or not built"
        print_info "Run: python setup.py build_ext --inplace"
        exit 1
    fi
    print_success "Extension: $($PYTHON_CMD -c 'import avx512_resize_extension; print(avx512_resize_extension.get_version())')"

    # Check AVX-512 support
    if ! $PYTHON_CMD -c "import avx512_resize_extension; assert avx512_resize_extension.is_available()" 2>/dev/null; then
        print_error "AVX-512BW not available on this CPU"
        exit 1
    fi
    print_success "AVX-512BW: Available"

    # Check test scripts
    if [ ! -f "scripts/check_accuracy.py" ]; then
        print_error "scripts/check_accuracy.py not found"
        exit 1
    fi
    if [ ! -f "tests/bench_latency.py" ]; then
        print_error "tests/bench_latency.py not found"
        exit 1
    fi
    print_success "Test scripts: Found"
}

# Run accuracy test
run_accuracy_test() {
    local name="$1"
    local args="$2"
    local expected_result="${3:-0}"

    TOTAL_TESTS=$((TOTAL_TESTS + 1))
    print_info "Running: $name"

    if $PYTHON_CMD scripts/check_accuracy.py $args --tolerance $ACCURACY_TOLERANCE > "$TMP_LOG_DIR/accuracy_test_$$.log" 2>&1; then
        PASSED_TESTS=$((PASSED_TESTS + 1))
        print_success "$name - PASS"
        return 0
    else
        FAILED_TESTS=$((FAILED_TESTS + 1))
        print_error "$name - FAIL"
        cat "$TMP_LOG_DIR/accuracy_test_$$.log" | tail -20
        return 1
    fi
}

# Run benchmark test
run_benchmark_test() {
    local name="$1"
    local args="$2"

    TOTAL_TESTS=$((TOTAL_TESTS + 1))
    print_info "Running: $name"

    if $PYTHON_CMD tests/bench_latency.py $args --iters $BENCH_ITERS > "$TMP_LOG_DIR/benchmark_test_$$.log" 2>&1; then
        PASSED_TESTS=$((PASSED_TESTS + 1))
        print_success "$name - PASS"
        cat "$TMP_LOG_DIR/benchmark_test_$$.log"
        return 0
    else
        FAILED_TESTS=$((FAILED_TESTS + 1))
        print_error "$name - FAIL"
        cat "$TMP_LOG_DIR/benchmark_test_$$.log" | tail -20
        return 1
    fi
}

# ============================================================================
# ACCURACY TESTS
# ============================================================================
run_accuracy_tests() {
    print_header "Accuracy Tests"

    # Test 1: Single channel (grayscale)
    print_section "Test 1: Single Channel (C=1) - NCHW"
    run_accuracy_test "Single Channel NCHW" \
        "--shape 1 1 256 256 --out 512 512 --layout nchw"

    # Test 2: Two channels
    print_section "Test 2: Two Channels (C=2) - NCHW"
    run_accuracy_test "Two Channels NCHW" \
        "--shape 1 2 256 256 --out 512 512 --layout nchw"

    # Test 3: Three channels (RGB) - NCHW
    print_section "Test 3: Three Channels (C=3) - NCHW"
    run_accuracy_test "Three Channels NCHW" \
        "--shape 1 3 256 256 --out 512 512 --layout nchw"

    # Test 4: Four channels (RGBA) - NCHW
    print_section "Test 4: Four Channels (C=4) - NCHW"
    run_accuracy_test "Four Channels NCHW" \
        "--shape 1 4 256 256 --out 512 512 --layout nchw"

    # Test 5: NHWC layout - RGB
    print_section "Test 5: Three Channels (C=3) - NHWC"
    run_accuracy_test "Three Channels NHWC" \
        "--shape 1 3 256 256 --out 512 512 --layout nhwc"

    # Test 6: Batch processing
    print_section "Test 6: Batch Processing (N=4)"
    run_accuracy_test "Batch Processing" \
        "--shape 4 3 256 256 --out 512 512 --layout nchw"

    # Test 7: Downsample
    print_section "Test 7: Downsample (720p -> 360p)"
    run_accuracy_test "Downsample" \
        "--shape 1 3 720 1280 --out 360 640 --layout nchw"

    # Test 8: Upsample
    print_section "Test 8: Upsample (360p -> 720p)"
    run_accuracy_test "Upsample" \
        "--shape 1 3 360 640 --out 720 1280 --layout nchw"

    # Test 9: Large image
    print_section "Test 9: Large Image (1080p -> 4K)"
    run_accuracy_test "Large Image" \
        "--shape 1 3 1080 1920 --out 2160 3840 --layout nchw"

    # Test 10: Small image
    print_section "Test 10: Small Image (32x32 -> 64x64)"
    run_accuracy_test "Small Image" \
        "--shape 1 3 32 32 --out 64 64 --layout nchw"

    # Test 11: Non-square resize
    print_section "Test 11: Non-square Resize"
    run_accuracy_test "Non-square Resize" \
        "--shape 1 3 480 640 --out 720 1280 --layout nchw"

    # Test 12: Align corners
    print_section "Test 12: Align Corners"
    run_accuracy_test "Align Corners" \
        "--shape 1 3 256 256 --out 512 512 --layout nchw --align-corners"

    # Test 13: NHWC with batch
    print_section "Test 13: NHWC with Batch"
    run_accuracy_test "NHWC Batch" \
        "--shape 2 3 256 256 --out 512 512 --layout nhwc"

    # Test 14: Extreme aspect ratio
    print_section "Test 14: Extreme Aspect Ratio"
    run_accuracy_test "Extreme Aspect Ratio" \
        "--shape 1 3 128 1024 --out 256 2048 --layout nchw"

    # Test 15: Two channels NHWC
    print_section "Test 15: Two Channels NHWC"
    run_accuracy_test "Two Channels NHWC" \
        "--shape 1 2 256 256 --out 512 512 --layout nhwc"
}

# ============================================================================
# PERFORMANCE TESTS
# ============================================================================
run_performance_tests() {
    print_header "Performance Tests"

    # Test 1: Small image - single channel
    print_section "Test 1: Small Image (C=1)"
    run_benchmark_test "Small C=1" \
        "--case 1,1,256,256,512,512,nchw --modes bilinear bicubic"

    # Test 2: Small image - RGB
    print_section "Test 2: Small Image (C=3)"
    run_benchmark_test "Small C=3" \
        "--case 1,3,256,256,512,512,nchw --modes bilinear bicubic"

    # Test 3: Medium image - RGB
    print_section "Test 3: Medium Image (720p)"
    run_benchmark_test "Medium 720p" \
        "--case 1,3,720,1280,1080,1920,nchw --modes bilinear bicubic"

    # Test 4: Medium image - NHWC
    print_section "Test 4: Medium Image NHWC"
    run_benchmark_test "Medium NHWC" \
        "--case 1,3,720,1280,1080,1920,nhwc --modes bilinear bicubic"

    # Test 5: Large image - RGB
    print_section "Test 5: Large Image (1080p)"
    run_benchmark_test "Large 1080p" \
        "--case 1,3,1080,1920,2160,3840,nchw --modes bilinear bicubic"

    # Test 6: Batch processing
    print_section "Test 6: Batch Processing (N=4)"
    run_benchmark_test "Batch N=4" \
        "--case 4,3,720,1280,1080,1920,nchw --modes bilinear bicubic"

    # Test 7: Large batch
    print_section "Test 7: Large Batch (N=16)"
    run_benchmark_test "Large Batch N=16" \
        "--case 16,3,720,1280,1080,1920,nchw --modes bilinear bicubic"

    # Test 8: Downsample
    print_section "Test 8: Downsample"
    run_benchmark_test "Downsample" \
        "--case 1,3,1080,1920,540,960,nchw --modes bilinear bicubic"

    # Test 9: Upsample
    print_section "Test 9: Upsample"
    run_benchmark_test "Upsample" \
        "--case 1,3,540,960,1080,1920,nchw --modes bilinear bicubic"

    # Test 10: Four channels
    print_section "Test 10: Four Channels (RGBA)"
    run_benchmark_test "Four Channels" \
        "--case 1,4,720,1280,1080,1920,nchw --modes bilinear bicubic"

    # Test 11: Two channels
    print_section "Test 11: Two Channels"
    run_benchmark_test "Two Channels" \
        "--case 1,2,720,1280,1080,1920,nchw --modes bilinear bicubic"

    # Test 12: NHWC batch
    print_section "Test 12: NHWC Batch"
    run_benchmark_test "NHWC Batch" \
        "--case 4,3,720,1280,1080,1920,nhwc --modes bilinear bicubic"

    # Test 13: Very large image
    print_section "Test 13: Very Large Image (4K)"
    run_benchmark_test "Very Large 4K" \
        "--case 1,3,2160,3840,1080,1920,nchw --modes bilinear bicubic"

    # Test 14: Small batch with large image
    print_section "Test 14: Small Batch Large Image"
    run_benchmark_test "Small Batch Large" \
        "--case 2,3,1080,1920,2160,3840,nchw --modes bilinear bicubic"

    # Test 15: Mixed sizes comparison
    print_section "Test 15: Mixed Sizes Comparison"
    run_benchmark_test "Mixed Sizes" \
        "--case 1,3,256,256,512,512,nchw --case 1,3,720,1280,1080,1920,nchw --case 1,3,1080,1920,2160,3840,nchw --modes bilinear bicubic"
}

# ============================================================================
# SPECIALIZED TESTS
# ============================================================================
run_specialized_tests() {
    print_header "Specialized Tests"

    # Test 1: Bilinear only
    print_section "Test 1: Bilinear Only - Multiple Sizes"
    run_benchmark_test "Bilinear Multiple" \
        "--case 1,3,256,256,512,512,nchw --case 1,3,720,1280,1080,1920,nchw --case 1,3,1080,1920,540,960,nchw --modes bilinear"

    # Test 2: Bicubic only
    print_section "Test 2: Bicubic Only - Multiple Sizes"
    run_benchmark_test "Bicubic Multiple" \
        "--case 1,3,256,256,512,512,nchw --case 1,3,720,1280,1080,1920,nchw --case 1,3,1080,1920,540,960,nchw --modes bicubic"

    # Test 3: All channels comparison
    print_section "Test 3: All Channels Comparison"
    run_benchmark_test "All Channels" \
        "--case 1,1,720,1280,1080,1920,nchw --case 1,2,720,1280,1080,1920,nchw --case 1,3,720,1280,1080,1920,nchw --case 1,4,720,1280,1080,1920,nchw --modes bilinear bicubic"

    # Test 4: Layout comparison
    print_section "Test 4: Layout Comparison (NCHW vs NHWC)"
    run_benchmark_test "Layout Comparison" \
        "--case 1,3,720,1280,1080,1920,nchw --case 1,3,720,1280,1080,1920,nhwc --modes bilinear bicubic"

    # Test 5: Batch size scaling
    print_section "Test 5: Batch Size Scaling"
    run_benchmark_test "Batch Scaling" \
        "--case 1,3,720,1280,1080,1920,nchw --case 2,3,720,1280,1080,1920,nchw --case 4,3,720,1280,1080,1920,nchw --case 8,3,720,1280,1080,1920,nchw --case 16,3,720,1280,1080,1920,nchw --modes bilinear bicubic"
}

# ============================================================================
# QUICK TESTS (for fast validation)
# ============================================================================
run_quick_tests() {
    print_header "Quick Tests (Fast Validation)"

    # Quick accuracy tests
    print_section "Quick Accuracy Tests"
    run_accuracy_test "Quick RGB NCHW" \
        "--shape 1 3 256 256 --out 512 512 --layout nchw"
    run_accuracy_test "Quick RGB NHWC" \
        "--shape 1 3 256 256 --out 512 512 --layout nhwc"

    # Quick performance tests
    print_section "Quick Performance Tests"
    run_benchmark_test "Quick Perf" \
        "--case 1,3,720,1280,1080,1920,nchw --modes bilinear bicubic"
}

# ============================================================================
# SUMMARY
# ============================================================================
print_summary() {
    print_header "Test Summary"

    echo -e "Total Tests:  $TOTAL_TESTS"
    echo -e "${GREEN}Passed:       $PASSED_TESTS${NC}"
    if [ $FAILED_TESTS -gt 0 ]; then
        echo -e "${RED}Failed:       $FAILED_TESTS${NC}"
    else
        echo -e "Failed:       $FAILED_TESTS"
    fi

    local success_rate=0
    if [ $TOTAL_TESTS -gt 0 ]; then
        success_rate=$((PASSED_TESTS * 100 / TOTAL_TESTS))
    fi
    echo -e "Success Rate: ${success_rate}%"

    if [ $FAILED_TESTS -eq 0 ]; then
        echo -e "\n${GREEN}All tests passed!${NC}"
        return 0
    else
        echo -e "\n${RED}Some tests failed!${NC}"
        return 1
    fi
}

# ============================================================================
# MAIN
# ============================================================================
main() {
    print_header "AVX-512 Resize Extension Comprehensive Test Suite"

    # Parse arguments
    TEST_TYPE="${1:-all}"
    case "$TEST_TYPE" in
        accuracy)
            check_prerequisites
            run_accuracy_tests
            ;;
        performance)
            check_prerequisites
            run_performance_tests
            ;;
        specialized)
            check_prerequisites
            run_specialized_tests
            ;;
        quick)
            check_prerequisites
            run_quick_tests
            ;;
        all)
            check_prerequisites
            run_accuracy_tests
            run_performance_tests
            run_specialized_tests
            ;;
        *)
            echo "Usage: $0 [accuracy|performance|specialized|quick|all]"
            echo ""
            echo "Test types:"
            echo "  accuracy     - Run accuracy tests only"
            echo "  performance  - Run performance benchmarks only"
            echo "  specialized  - Run specialized comparison tests"
            echo "  quick        - Run quick validation tests"
            echo "  all          - Run all tests (default)"
            exit 1
            ;;
    esac

    print_summary
}

# Run main function
main "$@"