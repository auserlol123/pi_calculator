import os
import time
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import gmpy2
import numpy as np

try:
    import pyopencl as cl
except ImportError:
    cl = None


# ==========================================
# PI TURBO - RYZEN CPU + GPU
# ==========================================

C = 640320**3 // 24
DIGITS_PER_TERM = 14.181647462725477

CPU_WORKERS = 6
MAX_DIGITS = 1_000_000_000_000_000_000_000_000_000_000_000_000_000_000_000_000_000_000

GPU_BATCH = 70_513_667_000
UPDATE_EVERY = 100_000
OUTPUT_FILE = "pi.txt"


# ==========================================
# GPU KERNEL
# ==========================================

GPU_KERNEL = """
__kernel void factors(
    __global const ulong *indices,
    __global ulong *p_out,
    __global ulong *cube_out
) {
    size_t i = get_global_id(0);
    ulong a = indices[i];

    if (a == 0) {
        p_out[i] = 1;
        cube_out[i] = 0;
        return;
    }

    p_out[i] =
        (6*a-5)*(2*a-1)*(6*a-1);

    cube_out[i] = a*a*a;
}
"""


def initialize_gpu():
    if cl is None:
        print("OpenCL unavailable. CPU mode.")
        return None

    try:
        for platform in cl.get_platforms():
            devices = platform.get_devices(
                device_type=cl.device_type.GPU
            )

            for device in devices:
                ctx = cl.Context([device])
                queue = cl.CommandQueue(ctx)

                program = cl.Program(
                    ctx, GPU_KERNEL
                ).build()

                print("GPU detected:", device.name)
                print("GPU factor offloading enabled")

                return ctx, queue, program

    except Exception as e:
        print("GPU initialization failed:", e)

    return None


# ==========================================
# GPU FACTORS
# ==========================================

def gpu_factors(gpu, start, end):
    ctx, queue, program = gpu

    indices = np.arange(
        start, end, dtype=np.uint64
    )

    p = np.empty(len(indices), dtype=np.uint64)
    cubes = np.empty(len(indices), dtype=np.uint64)

    flags = cl.mem_flags

    a_buf = cl.Buffer(
        ctx,
        flags.READ_ONLY | flags.COPY_HOST_PTR,
        hostbuf=indices
    )

    p_buf = cl.Buffer(
        ctx, flags.WRITE_ONLY, p.nbytes
    )

    cube_buf = cl.Buffer(
        ctx, flags.WRITE_ONLY, cubes.nbytes
    )

    program.factors(
        queue,
        (len(indices),),
        None,
        a_buf,
        p_buf,
        cube_buf
    )

    cl.enqueue_copy(queue, p, p_buf)
    cl.enqueue_copy(queue, cubes, cube_buf).wait()

    return p, cubes


# ==========================================
# BINARY SPLITTING
# ==========================================

def combine(left, right):
    p1, q1, t1 = left
    p2, q2, t2 = right

    return (
        p1 * p2,
        q1 * q2,
        t1 * q2 + p1 * t2
    )


def bs(a, b):
    if b - a == 1:
        if a == 0:
            return (
                gmpy2.mpz(1),
                gmpy2.mpz(1),
                gmpy2.mpz(13591409)
            )

        p = gmpy2.mpz(6*a-5)
        p *= 2*a-1
        p *= 6*a-1

        q = gmpy2.mpz(a)**3 * C
        t = p * (13591409 + 545140134*a)

        if a & 1:
            t = -t

        return p, q, t

    m = (a+b)//2

    left = bs(a, m)
    right = bs(m, b)

    return combine(left, right)


def bs_gpu(a, b, p_values, cubes):
    if b-a == 1:
        if a == 0:
            return (
                gmpy2.mpz(1),
                gmpy2.mpz(1),
                gmpy2.mpz(13591409)
            )

        p = gmpy2.mpz(int(p_values[a]))
        q = gmpy2.mpz(int(cubes[a])) * C
        t = p * (13591409 + 545140134*a)

        if a & 1:
            t = -t

        return p, q, t

    m = (a+b)//2

    left = bs_gpu(a, m, p_values, cubes)
    right = bs_gpu(m, b, p_values, cubes)

    return combine(left, right)


def worker(bounds):
    return bs(*bounds)


# ==========================================
# INPUT PARSER
# ==========================================

def parse_digits(value):
    value = value.strip().lower().replace(",", "")

    units = {
        "k": 1_000,
        "m": 1_000_000,
        "b": 1_000_000_000,
        "t": 1_000_000_000_000,
        "q": 1_000_000_000_000_000
    }

    if value[-1:] in units:
        return int(value[:-1]) * units[value[-1]]

    return int(value)


# ==========================================
# FILE OPERATIONS
# ==========================================

def clear_pi_file():
    with open(OUTPUT_FILE, "w", encoding="ascii"):
        pass

    print("pi.txt cleared")


def make_pi_digits(result, digits, rounding=False):
    p, q, t = result

    guard = 30
    scale = gmpy2.mpz(10) ** (digits + guard)

    root = gmpy2.isqrt(10005 * scale * scale)

    pi_scaled = 426880 * root * q // t

    divisor = gmpy2.mpz(10)**guard

    if rounding:
        number = (pi_scaled + divisor//2) // divisor
    else:
        number = pi_scaled // divisor

    s = number.digits(10).zfill(digits+1)

    return s[0] + "." + s[1:]


def update_pi_file(result, completed_terms, target, final=False):
    if final:
        digits = target
    else:
        # Conservative margin for intermediate digits
        digits = min(
            target,
            max(
                0,
                int(completed_terms * DIGITS_PER_TERM) - 100
            )
        )

    if digits < 1:
        return 0

    text = make_pi_digits(
        result,
        digits,
        rounding=final
    )

    # Write a temporary file, then replace the old one.
    # This avoids exposing partially written updates.
    temporary = OUTPUT_FILE + ".tmp"

    with open(
        temporary,
        "w",
        encoding="ascii",
        buffering=1024*1024
    ) as file:
        file.write(text)

    os.replace(temporary, OUTPUT_FILE)

    print(f"\npi.txt updated: {digits:,} decimal digits")

    return digits


# ==========================================
# MAIN CALCULATION
# ==========================================

def calculate_pi(digits, workers, gpu):
    terms = math.ceil(
        (digits + 50) / DIGITS_PER_TERM
    ) + 2

    print(f"Chudnovsky terms: {terms:,}")

    gpu_terms = min(terms, GPU_BATCH) if gpu else 0

    cpu_start = gpu_terms
    cpu_terms = terms - cpu_start

    # More chunks = more opportunities to update pi.txt
    chunk_count = min(
        cpu_terms,
        max(workers * 4, 1)
    )

    ranges = []

    if chunk_count:
        for i in range(chunk_count):
            a = cpu_start + i*cpu_terms//chunk_count
            b = cpu_start + (i+1)*cpu_terms//chunk_count
            ranges.append((a, b))

    print("CPU workers:", workers)
    print("GPU terms:", gpu_terms)
    print("CPU chunks:", len(ranges))

    prefix = None
    completed_terms = 0
    last_saved = 0

    start = time.perf_counter()

    # Start CPU workers before GPU calculations.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn")
    ) as pool:

        futures = [
            pool.submit(worker, bounds)
            for bounds in ranges
        ]

        # GPU calculates the initial prefix.
        if gpu_terms:
            print("GPU calculating factors...")

            try:
                p_values, cubes = gpu_factors(
                    gpu, 0, gpu_terms
                )

                prefix = bs_gpu(
                    0, gpu_terms, p_values, cubes
                )

                completed_terms = gpu_terms

                del p_values, cubes

            except Exception as e:
                # print("GPU calculation failed:", e)
                # print("Recalculating GPU range on CPU.")

                # prefix = bs(0, gpu_terms)
                # completed_terms = gpu_terms
                pass

        # Save first available prefix.
        if prefix is not None:
            last_saved = update_pi_file(
                prefix, completed_terms, digits
            )

        # Collect results in mathematical order.
        for index, (bounds, future) in enumerate(
            zip(ranges, futures), 1
        ):
            part = future.result()

            if prefix is None:
                prefix = part
            else:
                prefix = combine(prefix, part)

            completed_terms = bounds[1]

            estimated_digits = min(
                digits,
                max(
                    0,
                    int(completed_terms * DIGITS_PER_TERM) - 100
                )
            )

            print(
                f"\rCompleted chunks: {index}/{len(ranges)} "
                f"| Estimated digits: {estimated_digits:,}",
                end="",
                flush=True
            )

            if estimated_digits - last_saved >= UPDATE_EVERY:
                last_saved = update_pi_file(
                    prefix,
                    completed_terms,
                    digits
                )

    print()
    print("Finalizing π...")

    update_pi_file(
        prefix,
        terms,
        digits,
        final=True
    )

    elapsed = time.perf_counter() - start

    return elapsed


def get_decimal_range():
    start = parse_digits(input("Start decimal (0 / 1m / 1b): "))
    end = parse_digits(input("End decimal (100k / 2m / 1b): "))

    if start < 1:
        raise ValueError("Start must be at least 1")

    if end < start:
        raise ValueError("End must be greater than or equal to start")

    print(f"Calculating decimal positions {start:,} to {end:,}")

    return start, end

# ==========================================
# MAIN
# ==========================================


def main():
    mp.freeze_support()

    print("=" * 50)
    print("       PI TURBO - CPU + GPU EDITION")
    print("=" * 50)

    available = os.cpu_count() or 1
    workers = min(CPU_WORKERS, available)

    print("Logical processors:", available)
    print("CPU workers:", workers)

    gpu = initialize_gpu()

    print(
        "GPU factor offloading:",
        "ON" if gpu else "OFF"
    )

    try:
        print("\nSELECT MODE")
        print("[1] Normal calculation")
        print("[2] Decimal range calculation")

        mode = input("\nMode (1/2): ").strip()

        if mode == "1":
            digits = parse_digits(
                input("\nDigits (100k / 1m / 10m): ")
            )

            if digits < 1:
                raise ValueError("Digits must be positive")

            start_decimal = 1
            end_decimal = digits
            range_mode = False

        elif mode == "2":
            start_decimal = parse_digits(
                input("\nStart decimal (1 / 100k / 1m): ")
            )

            end_decimal = parse_digits(
                input("End decimal (100k / 1m / 10m): ")
            )

            if start_decimal < 1:
                raise ValueError(
                    "Start decimal must be at least 1"
                )

            if end_decimal < start_decimal:
                raise ValueError(
                    "End decimal must be >= start decimal"
                )

            digits = end_decimal
            range_mode = True

        else:
            raise ValueError("Invalid mode. Choose 1 or 2.")

        selected_digits = end_decimal - start_decimal + 1

        print()
        print("TURBO MODE ACTIVATED")
        print("Mode:", "DECIMAL RANGE" if range_mode else "NORMAL")
        print("Target:", f"{digits:,}")
        print("Workers:", workers)

        if range_mode:
            print("Start decimal:", f"{start_decimal:,}")
            print("End decimal:", f"{end_decimal:,}")
            print("Selected digits:", f"{selected_digits:,}")

        print()

        clear_pi_file()

        elapsed = calculate_pi(
            digits, workers, gpu
        )

        # Range mode: keep only the requested decimal positions.
        if range_mode:
            with open(
                OUTPUT_FILE, "r", encoding="ascii"
            ) as file:
                pi_text = file.read()

            if "." not in pi_text:
                raise ValueError(
                    "Invalid pi output: decimal point missing"
                )

            decimal_part = pi_text.split(".", 1)[1]

            if len(decimal_part) < end_decimal:
                raise ValueError(
                    "Not enough decimal digits calculated"
                )

            selected_text = decimal_part[
                start_decimal - 1:end_decimal
            ]

            with open(
                OUTPUT_FILE, "w", encoding="ascii"
            ) as file:
                file.write(selected_text)

        print()
        print("=" * 50)
        print("CALCULATION COMPLETE")
        print(f"Time: {elapsed:.3f} seconds")

        print(
            f"Speed: {digits / max(elapsed, 1e-9):,.0f} "
            "digits/s"
        )

        if range_mode:
            print(
                "Saved decimal range:",
                f"{start_decimal:,} - {end_decimal:,}"
            )

        print("Output:", os.path.abspath(OUTPUT_FILE))
        print("=" * 50)

    except KeyboardInterrupt:
        print("\nCalculation stopped by user.")

    except BrokenProcessPool:
        print("\nCPU worker process crashed.")
        print("Try fewer workers or a smaller digit count.")

    except (ValueError, MemoryError) as e:
        print("\nError:", e)

    except Exception as e:
        print("\nUnexpected error:", repr(e))
        raise


if __name__ == "__main__":
    main()
